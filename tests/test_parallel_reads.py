"""Adjacent read groups through Agent events and native model requests."""

import asyncio
from collections.abc import Callable
import json
from pathlib import Path
import threading

import pytest

from replux.events import AgentEvent, ToolFinished, ToolStarted, TurnFinished, UserMessageAccepted
from replux.tools import Tool, ToolRegistry, ToolResult, create_default_registry, run_file_operation
from replux.tools.commit import CommitHold
from replux.tools.read_file import ReadFileParams, ReadFileTool
from replux.tools.run_command import RunCommandTool
from replux.tools.session import SessionDirectory
from replux.tools.write_file import WriteFileTool
from tests.support import ControlledSSE, RecordingTransport, reply_events
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs
from tests.test_run_command import command_call


class ControlledRead(ReadFileTool):
    """Read real files after independently controlled execution barriers."""

    parallel_safe = True

    def __init__(self, root: Path, paths: tuple[str, ...]) -> None:
        super().__init__(root)
        self.entered = {path: asyncio.Event() for path in paths}
        self.release = {path: asyncio.Event() for path in paths}
        self.stopped = {path: asyncio.Event() for path in paths}
        self.active = 0
        self.peak = 0

    async def execute(self, params: ReadFileParams) -> ToolResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.entered[params.path].set()
        try:
            await self.release[params.path].wait()
            return await super().execute(params)
        finally:
            self.active -= 1
            self.stopped[params.path].set()

    def release_all(self) -> None:
        for release in self.release.values():
            release.set()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_five_reads_overlap_with_four_active_and_replay_in_call_order(tmp_path: Path, protocol: str) -> None:
    paths = ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt")
    for path in paths:
        (tmp_path / path).write_text(path, encoding="utf-8")
    reader = ControlledRead(tmp_path, paths)
    registry = ToolRegistry()
    registry.register(reader)
    calls = tuple(read_call(path, path) for path in paths)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    received: list[AgentEvent] = []
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read five")
        try:
            for path in paths[:4]:
                await asyncio.wait_for(reader.entered[path].wait(), timeout=2)
            assert reader.active == reader.peak == 4
            assert not reader.entered["e.txt"].is_set()
            reader.release["b.txt"].set()
            while not any(isinstance(event, ToolFinished) for event in received):
                received.append(await asyncio.wait_for(anext(events), timeout=2))
            assert isinstance(received[-1], ToolFinished) and received[-1].call_id == "b.txt"
            await asyncio.wait_for(reader.entered["e.txt"].wait(), timeout=2)
            for path in ("e.txt", "d.txt", "c.txt", "a.txt"):
                reader.release[path].set()
                while not any(isinstance(event, ToolFinished) and event.call_id == path for event in received):
                    received.append(await asyncio.wait_for(anext(events), timeout=2))
            received.extend([event async for event in events])
        finally:
            reader.release_all()
            await events.aclose()
    finished = [event for event in received if isinstance(event, ToolFinished)]
    assert [event.call_id for event in finished] == ["b.txt", "e.txt", "d.txt", "c.txt", "a.txt"]
    assert all(event.result.status == "success" and event.duration_seconds is not None for event in finished)
    assert len([event for event in received if isinstance(event, ToolStarted)]) == 5
    assert reader.active == 0 and reader.peak == 4
    assert [(call_id, payload["output"]) for call_id, payload in result_pairs(protocol, transport.requests[1])] == [
        ("a.txt", "1\ta.txt"), ("b.txt", "1\tb.txt"), ("c.txt", "1\tc.txt"),
        ("d.txt", "1\td.txt"), ("e.txt", "1\te.txt"),
    ]
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_write_command_read_barriers_preserve_real_file_state(tmp_path: Path, protocol: str) -> None:
    for path in ("a.txt", "b.txt"):
        (tmp_path / path).write_text("before", encoding="utf-8")
    reader = ControlledRead(tmp_path, ("a.txt", "b.txt", "saved.txt"))
    hold = CommitHold("before")
    session = SessionDirectory()
    registry = ToolRegistry(session)
    registry.register(reader)
    registry.register(WriteFileTool(tmp_path, hold=hold))
    command = RunCommandTool(tmp_path, session)
    command.parallel_safe = True  # Commands remain exclusive regardless of this flag.
    registry.register(command)
    calls = (
        read_call("a", "a.txt"), read_call("b", "b.txt"),
        ("write", "write_file", ('{"path":"saved.txt","content":"written"}',)),
        command_call("command", "printf '\\ncommand' >> saved.txt"),
        read_call("after", "saved.txt"),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    received: list[AgentEvent] = []
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read, write, run, read")
        try:
            await asyncio.wait_for(reader.entered["b.txt"].wait(), timeout=2)
            reader.release["a.txt"].set()
            while not any(isinstance(event, ToolFinished) and event.call_id == "a" for event in received):
                received.append(await asyncio.wait_for(anext(events), timeout=2))
            assert not hold.entered.is_set() and not reader.entered["saved.txt"].is_set()
            reader.release["b.txt"].set()
            assert await asyncio.to_thread(hold.entered.wait, 2)
            assert not (tmp_path / "saved.txt").exists() and not reader.entered["saved.txt"].is_set()
            hold.release.set()
            await asyncio.wait_for(reader.entered["saved.txt"].wait(), timeout=2)
            assert (tmp_path / "saved.txt").read_text(encoding="utf-8") == "written\ncommand"
            reader.release["saved.txt"].set()
            received.extend([event async for event in events])
        finally:
            hold.release.set()
            reader.release_all()
            await events.aclose()
    positions = {
        (type(event), event.call_id): index for index, event in enumerate(received)
        if isinstance(event, (ToolStarted, ToolFinished))
    }
    assert positions[ToolFinished, "a"] < positions[ToolStarted, "write"]
    assert positions[ToolFinished, "b"] < positions[ToolStarted, "write"]
    assert positions[ToolFinished, "write"] < positions[ToolStarted, "command"]
    assert positions[ToolFinished, "command"] < positions[ToolStarted, "after"]
    pairs = result_pairs(protocol, transport.requests[1])
    assert [call_id for call_id, _ in pairs] == ["a", "b", "write", "command", "after"]
    assert all(payload["status"] == "success" for _, payload in pairs)
    assert pairs[-1][1]["output"] == "1\twritten\n2\tcommand"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_failure_finishes_queued_siblings_and_skips_every_later_group(tmp_path: Path, protocol: str) -> None:
    paths = ("missing.txt", "b.txt", "c.txt", "d.txt", "e.txt", "after.txt")
    for path in paths[1:]:
        (tmp_path / path).write_text(path, encoding="utf-8")
    reader = ControlledRead(tmp_path, paths)
    registry = create_default_registry(tmp_path)
    reader.name = "controlled_read"
    registry.register(reader)
    calls = (
        *((path, reader.name, (f'{{"path":"{path}"}}',)) for path in paths[:5]),
        ("write", "write_file", ('{"path":"written.txt","content":"no"}',)),
        command_call("command", "printf no > commanded.txt"),
        read_call("after", "after.txt"),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    received: list[AgentEvent] = []
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read before making changes")
        try:
            await asyncio.wait_for(reader.entered["d.txt"].wait(), timeout=2)
            reader.release["missing.txt"].set()
            while not any(isinstance(event, ToolFinished) for event in received):
                received.append(await asyncio.wait_for(anext(events), timeout=2))
            assert isinstance(received[-1], ToolFinished) and received[-1].result.error_code == "file_not_found"
            await asyncio.wait_for(reader.entered["e.txt"].wait(), timeout=2)
            reader.release_all()
            received.extend([event async for event in events])
        finally:
            reader.release_all()
            await events.aclose()
    finished = [event for event in received if isinstance(event, ToolFinished)]
    assert [event.result.status for event in finished] == ["error", "success", "success", "success", "success", "skipped", "skipped", "skipped"]
    assert len([event for event in received if isinstance(event, ToolStarted)]) == 5
    assert all(event.duration_seconds is None for event in finished[-3:])
    assert not (tmp_path / "written.txt").exists() and not (tmp_path / "commanded.txt").exists()
    assert [(call_id, payload["status"]) for call_id, payload in result_pairs(protocol, transport.requests[1])] == [
        ("missing.txt", "error"), ("b.txt", "success"), ("c.txt", "success"), ("d.txt", "success"),
        ("e.txt", "success"), ("write", "skipped"), ("command", "skipped"), ("after", "skipped"),
    ]


class ThreadRead(Tool[ReadFileParams]):
    """Hold actual file workers so cancellation must join all started threads."""

    name = "held_read"
    description = "Read at a controlled file checkpoint."
    params_model = ReadFileParams
    category = "read"
    parallel_safe = True

    def __init__(self, root: Path, paths: tuple[str, ...]) -> None:
        self.root = root
        self.entered = {path: threading.Event() for path in paths}
        self.release = {path: threading.Event() for path in paths}
        self.stopped = {path: asyncio.Event() for path in paths}
        self.completed: set[str] = set()

    async def execute(self, params: ReadFileParams) -> ToolResult:
        def work(checkpoint: Callable[[], None]) -> ToolResult:
            checkpoint()
            output = (self.root / params.path).read_text(encoding="utf-8")
            self.entered[params.path].set()
            self.release[params.path].wait()
            if params.path != "a.txt":
                checkpoint()
            self.completed.add(params.path)
            return ToolResult("success", output)

        try:
            return await run_file_operation(work, timeout_seconds=10)
        finally:
            self.stopped[params.path].set()

    def release_all(self) -> None:
        for release in self.release.values():
            release.set()


class ExclusiveRead(Tool[ReadFileParams]):
    """A read tool with no explicit concurrency declaration."""

    name = "exclusive_read"
    description = "Read exclusively."
    params_model = ReadFileParams
    category = "read"

    def __init__(self, reader: ReadFileTool) -> None:
        self.reader = reader

    async def execute(self, params: ReadFileParams) -> ToolResult:
        return await self.reader.execute(params)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_full_queue_cancellation_joins_four_reads_and_preserves_each_start_and_result(
    tmp_path: Path, protocol: str,
) -> None:
    paths = ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt")
    for path in paths:
        (tmp_path / path).write_text(path, encoding="utf-8")
    reader = ThreadRead(tmp_path, paths)
    registry = create_default_registry(tmp_path)
    registry.register(reader)
    registry.register(ExclusiveRead(ReadFileTool(tmp_path)))
    calls = (
        *((f"read_{index}", "exclusive_read", ('{"path":"a.txt"}',)) for index in range(127)),
        *((path, reader.name, (f'{{"path":"{path}"}}',)) for path in paths),
        ("write", "write_file", ('{"path":"later.txt","content":"no"}',)),
        read_call("after", "a.txt"),
    )
    batch = batch_events(protocol, calls)
    if protocol == "anthropic":
        batch = [event for event in batch if event.get("delta", {}).get("type") != "thinking_delta"]
    transport = RecordingTransport([ControlledSSE(batch), ControlledSSE(reply_events(protocol))])
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read then cancel")
        try:
            assert isinstance(await anext(events), UserMessageAccepted)
            for path in paths[:4]:
                assert await asyncio.to_thread(reader.entered[path].wait, 2)
            agent.cancel()
            waiting_entered = asyncio.Event()

            async def wait_idle() -> None:
                waiting_entered.set()
                await agent.wait_idle()

            waiting = asyncio.create_task(wait_idle())
            await waiting_entered.wait()
            agent.cancel()
            assert not agent.is_idle and not waiting.done()
            assert not any(stopped.is_set() for stopped in reader.stopped.values())
            with pytest.raises(RuntimeError, match="in progress"):
                agent.stream_reply("too soon")
            reader.release_all()
            await asyncio.wait_for(waiting, timeout=3)
            assert not reader.entered["e.txt"].is_set()
            assert all(reader.stopped[path].is_set() for path in paths[:4])
            assert agent.is_idle and len(transport.requests) == 1
            _ = [event async for event in agent.stream_reply("follow-up")]
            received = [event async for event in events]
        finally:
            reader.release_all()
            await events.aclose()
    finished = [event for event in received if isinstance(event, ToolFinished)]
    started = [event.call_id for event in received if isinstance(event, ToolStarted)]
    assert len(started) == len(set(started)) == 131
    assert started[-4:] == ["a.txt", "b.txt", "c.txt", "d.txt"]
    assert len(finished) == len({event.call_id for event in finished}) == len(calls)
    assert not (tmp_path / "later.txt").exists()
    assert [payload["status"] for _, payload in result_pairs(protocol, transport.requests[1])] == (
        ["success"] * 127 + ["success", "cancelled", "cancelled", "cancelled", "skipped", "skipped", "skipped"]
    )
    assert sum(isinstance(event, TurnFinished) for event in received) == 1
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_an_unmarked_read_is_an_exclusive_barrier(tmp_path: Path, protocol: str) -> None:
    paths = ("a.txt", "b.txt", "c.txt")
    for path in paths:
        (tmp_path / path).write_text(path, encoding="utf-8")
    reader = ControlledRead(tmp_path, paths)
    registry = ToolRegistry()
    registry.register(reader)
    registry.register(ExclusiveRead(reader))
    calls = (read_call("a", "a.txt"), ("b", "exclusive_read", ('{"path":"b.txt"}',)), read_call("c", "c.txt"))
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read in order")
        try:
            for index, path in enumerate(paths):
                await asyncio.wait_for(reader.entered[path].wait(), timeout=2)
                assert reader.active == 1
                assert not any(reader.entered[later].is_set() for later in paths[index + 1:])
                reader.release[path].set()
            received = [event async for event in events]
        finally:
            reader.release_all()
            await events.aclose()
    assert reader.peak == 1
    assert [type(event) for event in received if isinstance(event, (ToolStarted, ToolFinished))] == [
        ToolStarted, ToolFinished, ToolStarted, ToolFinished, ToolStarted, ToolFinished,
    ]
    assert [payload["output"] for _, payload in result_pairs(protocol, transport.requests[1])] == [
        "1\ta.txt", "1\tb.txt", "1\tc.txt",
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["close_stream", "cancel_consumer", "close_agent"])
async def test_closing_a_consumer_joins_all_active_read_threads(tmp_path: Path, protocol: str, ending: str) -> None:
    paths = ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt")
    for path in paths:
        (tmp_path / path).write_text(path, encoding="utf-8")
    reader = ThreadRead(tmp_path, paths)
    registry = ToolRegistry()
    registry.register(reader)
    calls = tuple((path, reader.name, (f'{{"path":"{path}"}}',)) for path in paths)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read then close")
        try:
            for path in paths[:4]:
                assert await asyncio.to_thread(reader.entered[path].wait, 2)
            stopping_entered = asyncio.Event()

            async def stop() -> None:
                stopping_entered.set()
                if ending == "close_stream":
                    await events.aclose()
                elif ending == "close_agent":
                    await agent.aclose()
                else:
                    async for _ in events:
                        pass

            stopping = asyncio.create_task(stop())
            await stopping_entered.wait()
            if ending == "cancel_consumer":
                stopping.cancel()
            agent.cancel()
            agent.cancel()
            assert not stopping.done() and not agent.is_idle
            reader.release_all()
            if ending == "cancel_consumer":
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(stopping, timeout=3)
            else:
                await asyncio.wait_for(stopping, timeout=3)
            assert all(reader.stopped[path].is_set() for path in paths[:4])
            assert not reader.entered["e.txt"].is_set()
            assert len(transport.requests) == 1
            assert [event async for event in events] == []
            if ending != "close_agent":
                _ = [event async for event in agent.stream_reply("follow-up")]
                assert [payload["status"] for _, payload in result_pairs(protocol, transport.requests[1])] == [
                    *("success" if path in reader.completed else "cancelled" for path in paths[:4]), "skipped",
                ]
        finally:
            reader.release_all()
            await events.aclose()
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,error_code", [("exit 7", "command_failed"), ("sleep 30", "timeout")])
async def test_command_failure_skips_later_reads_and_allows_the_next_model_step(
    tmp_path: Path, protocol: str, command: str, error_code: str,
) -> None:
    (tmp_path / "a.txt").write_text("recovered", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    calls = (
        ("command", "run_command", (json.dumps({"command": command, "timeout_seconds": 1}),)),
        read_call("skipped", "a.txt"),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(batch_events(protocol, (read_call("repair", "a.txt"),))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with open_client(protocol, transport, registry) as agent:
        received = [event async for event in agent.stream_reply("run then recover")]
    finished = [event for event in received if isinstance(event, ToolFinished)]
    assert [(event.call_id, event.result.status) for event in finished] == [
        ("command", "error"), ("skipped", "skipped"), ("repair", "success"),
    ]
    assert finished[0].result.error_code == error_code
    assert finished[0].duration_seconds is not None and finished[1].duration_seconds is None
    assert [event.call_id for event in received if isinstance(event, ToolStarted)] == ["command", "repair"]
    assert [payload["status"] for _, payload in result_pairs(protocol, transport.requests[1])] == ["error", "skipped"]
    assert result_pairs(protocol, transport.requests[2])[-1][1]["output"] == "1\trecovered"
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"


class DefectiveRead(Tool[ReadFileParams]):
    name = "defective_read"
    description = "Raise a controlled programming defect."
    params_model = ReadFileParams
    category = "read"
    parallel_safe = True

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.failed = asyncio.Event()

    async def execute(self, params: ReadFileParams) -> ToolResult:
        self.entered.set()
        await self.release.wait()
        self.failed.set()
        raise TypeError("injected concurrent defect")


class CancellingRead(Tool[ReadFileParams]):
    """Cancel at the boundary where a started read returns its real result."""

    name = "read_file"
    description = "Cancel when the first result is ready."
    params_model = ReadFileParams
    category = "read"
    parallel_safe = True
    cancel: Callable[[], None]

    def __init__(self) -> None:
        self.paths: list[str] = []

    async def execute(self, params: ReadFileParams) -> ToolResult:
        self.paths.append(params.path)
        self.cancel()
        return ToolResult("success", params.path)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancellation_at_read_completion_stops_scheduled_reads_before_they_enter(protocol: str) -> None:
    reader = CancellingRead()
    registry = ToolRegistry()
    registry.register(reader)
    calls = tuple(read_call(path, path) for path in ("a", "b", "c", "d", "e"))
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    async with open_client(protocol, transport, registry) as agent:
        reader.cancel = agent.cancel
        received = [event async for event in agent.stream_reply("read and cancel")]
        assert len(transport.requests) == 1
        _ = [event async for event in agent.stream_reply("follow-up")]
    assert reader.paths == ["a"]
    assert [event.call_id for event in received if isinstance(event, ToolStarted)] == ["a"]
    finished = [event for event in received if isinstance(event, ToolFinished)]
    assert len(finished) == len({event.call_id for event in finished}) == 5
    assert [event.result.status for event in finished] == ["success", "skipped", "skipped", "skipped", "skipped"]
    assert finished[0].duration_seconds is not None
    assert all(event.duration_seconds is None for event in finished[1:])
    assert [payload["status"] for _, payload in result_pairs(protocol, transport.requests[1])] == [
        "success", "skipped", "skipped", "skipped", "skipped",
    ]
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_read_defect_joins_siblings_before_reaching_the_caller(tmp_path: Path, protocol: str) -> None:
    paths = ("b.txt", "c.txt", "d.txt", "e.txt")
    for path in paths:
        (tmp_path / path).write_text(path, encoding="utf-8")
    reader, broken = ThreadRead(tmp_path, paths), DefectiveRead()
    registry = ToolRegistry()
    registry.register(reader)
    registry.register(broken)
    calls = (
        ("boom", broken.name, ('{"path":"boom"}',)),
        *((path, reader.name, (f'{{"path":"{path}"}}',)) for path in paths),
    )
    transport = RecordingTransport(ControlledSSE(batch_events(protocol, calls)))
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read with a defect")
        received: list[AgentEvent] = []

        async def consume() -> None:
            async for event in events:
                received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(broken.entered.wait(), timeout=2)
            for path in paths[:3]:
                assert await asyncio.to_thread(reader.entered[path].wait, 2)
            broken.release.set()
            await asyncio.wait_for(broken.failed.wait(), timeout=2)
            assert not consuming.done() and not agent.is_idle
            reader.release_all()
            with pytest.raises(TypeError, match="injected concurrent defect"):
                await asyncio.wait_for(consuming, timeout=3)
            assert all(reader.stopped[path].is_set() for path in paths[:3])
            assert not reader.entered["e.txt"].is_set()
            assert not any(isinstance(event, TurnFinished) for event in received)
            assert len(transport.requests) == 1
        finally:
            broken.release.set()
            reader.release_all()
            await events.aclose()
