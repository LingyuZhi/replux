"""Bounded event delivery and cancellation through the public Agent boundary."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing
import json
import os
from pathlib import Path
import shlex
import signal
from typing import Any

import pytest

from replux.agent import Agent, create_agent
from replux.events import (
    AgentFailed, ReplyCompleted, StepCacheUsage, TextDelta, ToolFinished, ToolStarted, TurnFinished, UserMessageAccepted,
)
from replux.llm import AnthropicAdapter, IncompleteReplyError, LLMError, OpenAIAdapter, ProtocolAdapter, ResponseEvent
from replux.tools import ToolDefinition, ToolRegistry, create_default_registry
from replux.tools.commit import CommitHold
from replux.tools.write_file import WriteFileTool
from tests.support import (
    SESSION_ENVIRONMENT, ControlledSSE, RecordingTransport, provider_config, reply_events, turn_input,
)
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs
from tests.test_run_command import command_call, process_state, wait_for_text


class BurstSSE(ControlledSSE):
    """Expose the transport's progress without inspecting the Agent's queue."""

    def __init__(self, protocol: str, count: int = 300) -> None:
        events = reply_events(protocol)
        template = next(event for event in events if event["type"] in {"content_block_delta", "response.output_text.delta"})
        self.chunks = [f"{index}," for index in range(count)]
        deltas: list[dict[str, Any]] = []
        for chunk in self.chunks:
            delta = dict(template)
            delta["delta"] = {"type": "text_delta", "text": chunk} if protocol == "anthropic" else chunk
            deltas.append(delta)
        first = events.index(template)
        events = events[:first] + deltas + [
            event for event in events[first:] if event["type"] != template["type"]
        ]
        if protocol == "openai":
            for number, event in enumerate(events):
                event["sequence_number"] = number
            events[-1]["response"]["output"][0]["content"][0]["text"] = "".join(self.chunks)
        super().__init__(events)
        self.overflow = asyncio.Event()
        self.after_overflow = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        count = 0
        async for chunk in super().__aiter__():
            if b'"type": "text_delta"' in chunk or b'"type": "response.output_text.delta"' in chunk:
                count += 1
                if count == 257:
                    self.overflow.set()
                if count == 258:
                    self.after_overflow.set()
            yield chunk


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_turn_keeps_running_while_its_consumer_pauses(protocol: str) -> None:
    pending = ControlledSSE(reply_events(protocol), gate_after=0)
    transport = RecordingTransport(pending)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("hello")
        try:
            assert isinstance(await anext(events), UserMessageAccepted)
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            pending.release.set()
            received = [event async for event in events]
        finally:
            pending.release.set()
            await events.aclose()
    assert pending.closed and transport.closed
    assert len(transport.requests) == 1
    assert len([event for event in received if isinstance(event, ReplyCompleted)]) == 1
    assert len([event for event in received if isinstance(event, TurnFinished)]) == 1
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("already_finished", [False, True])
async def test_cancellation_during_process_creation_keeps_its_real_result_and_joins_the_group(
    tmp_path: Path, protocol: str, already_finished: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn_entered, release_spawn = asyncio.Event(), asyncio.Event()
    processes: list[asyncio.subprocess.Process] = []
    create_subprocess = asyncio.create_subprocess_exec

    async def hold_created_process(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
        process = await create_subprocess(*argv, **kwargs)
        processes.append(process)
        if already_finished:
            await process.wait()
        spawn_entered.set()
        await release_spawn.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", hold_created_process)
    target, later = tmp_path / "kept.txt", tmp_path / "later.txt"
    command = f"printf 'started\\n'; printf kept > {shlex.quote(str(target))}"
    if not already_finished:
        command += "; sleep 30"
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (
            command_call("run", command), command_call("later", f"printf no > {shlex.quote(str(later))}"),
        ))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode="bypassPermissions",
    ) as agent:
        events = agent.stream_reply("run then cancel")
        try:
            await asyncio.wait_for(spawn_entered.wait(), timeout=2)
            await wait_for_text(target)
            agent.cancel()
            waiting_started = asyncio.Event()

            async def wait_idle() -> None:
                waiting_started.set()
                await agent.wait_idle()

            waiting = asyncio.create_task(wait_idle())
            await waiting_started.wait()
            agent.cancel()
            assert not waiting.done()
            release_spawn.set()
            await asyncio.wait_for(waiting, timeout=3)
            received = [event async for event in events]
            results = [event.result for event in received if isinstance(event, ToolFinished)]
            expected_code = 0 if already_finished else -signal.SIGTERM
            assert [result.status for result in results] == ["success" if already_finished else "cancelled", "skipped"]
            assert results[0].details["exit_code"] == expected_code
            assert "started\n" in results[0].output
            if not already_finished:
                assert "process group was stopped" in results[0].output
                assert results[0].details["side_effects"] == "kept"
            assert process_state(processes[0].pid) == "dead"
            assert target.read_text(encoding="utf-8") == "kept" and not later.exists()
            _ = [event async for event in agent.stream_reply("follow-up")]
            replayed = result_pairs(protocol, transport.requests[1])
            assert replayed[0][1]["details"]["exit_code"] == expected_code
        finally:
            release_spawn.set()
            await events.aclose()
            # Keep the regression safe even when startup cancellation loses
            # the process handle in the implementation under test.
            for process in processes:
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await process.wait()
    assert len([event for event in received if isinstance(event, TurnFinished)]) == 1
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("delta_count", [254, 255], ids=["failure_queued", "failure_waits"])
async def test_cancelling_full_queue_delivery_preserves_an_already_determined_request_failure(
    protocol: str, delta_count: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pending = BurstSSE(protocol, count=delta_count)
    if protocol == "anthropic":
        pending.events[0]["message"]["usage"]["cache_read_input_tokens"] = 5
    pending.events.pop()
    transport = RecordingTransport(pending)
    adapter: ProtocolAdapter[Any] = (
        AnthropicAdapter(provider_config(protocol), transport=transport) if protocol == "anthropic"
        else OpenAIAdapter(provider_config(protocol), transport=transport)
    )
    request_failed = asyncio.Event()
    stream_response = adapter.stream_response

    async def observe_failure(
        context: list[Any], tools: Sequence[ToolDefinition], *, tools_allowed: bool,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[ResponseEvent[Any], None]:
        try:
            async with aclosing(stream_response(
                context, tools, tools_allowed=tools_allowed, system_prompt=system_prompt,
            )) as response:
                async for event in response:
                    yield event
        except LLMError:
            request_failed.set()
            raise

    # Observe the real protocol adapter's error at its public request boundary.
    monkeypatch.setattr(adapter, "stream_response", observe_failure)
    async with Agent(adapter, ToolRegistry()) as agent:
        events = agent.stream_reply("hello")
        try:
            await asyncio.wait_for(request_failed.wait(), timeout=2)
            assert pending.closed and agent.is_idle == (delta_count == 254)
            agent.cancel()
            await asyncio.wait_for(agent.wait_idle(), timeout=2)
            received = [event async for event in events]
        finally:
            await events.aclose()
    [failure] = [event for event in received if isinstance(event, AgentFailed)]
    assert isinstance(failure.error, IncompleteReplyError)
    assert [event for event in received if isinstance(event, StepCacheUsage)] == [
        StepCacheUsage(5 if protocol == "anthropic" else None, turn_id=1, step=1),
    ]
    [terminal] = [event for event in received if isinstance(event, TurnFinished)]
    assert terminal is received[-1] and terminal.reason == "failed"


async def test_cancelling_after_the_last_tool_result_keeps_usage_and_the_step_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("replux.agent.MAX_STEPS", 1)
    monkeypatch.setattr("replux.event_stream.EVENT_QUEUE_CAPACITY", 1)
    stream = ControlledSSE(batch_events("anthropic", (("missing", "unknown", ("{}",)),)))
    async with create_agent(provider_config(), transport=RecordingTransport(stream)) as agent:
        events = agent.stream_reply("try the tool")
        received = []
        async for event in events:
            received.append(event)
            if isinstance(event, ToolFinished):
                agent.cancel()
    assert [event for event in received if isinstance(event, StepCacheUsage)] == [StepCacheUsage(None, turn_id=1, step=1)]
    assert received[-1] == TurnFinished("step_limit", turn_id=1, step=1)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_agent_close_stops_delivery_from_each_of_its_unclosed_streams(protocol: str) -> None:
    transport = RecordingTransport([ControlledSSE(reply_events(protocol)), ControlledSSE(reply_events(protocol))])
    agent = create_agent(provider_config(protocol), transport=transport)
    first = agent.stream_reply("first")
    await asyncio.wait_for(agent.wait_idle(), timeout=2)
    second = agent.stream_reply("second")
    await asyncio.wait_for(agent.wait_idle(), timeout=2)
    await agent.aclose()
    assert [event async for event in first] == []
    assert [event async for event in second] == []
    assert transport.closed and len(transport.requests) == 2


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_queue_holds_256_events_then_resumes_without_losing_events(protocol: str) -> None:
    burst = BurstSSE(protocol)
    transport = RecordingTransport(burst)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("hello")
        try:
            assert isinstance(await anext(events), UserMessageAccepted)
            await asyncio.wait_for(burst.overflow.wait(), timeout=2)
            assert not burst.after_overflow.is_set()
            first = await anext(events)
            assert isinstance(first, TextDelta) and first.text == "0,"
            await asyncio.wait_for(burst.after_overflow.wait(), timeout=2)
            received = [first, *[event async for event in events]]
        finally:
            await events.aclose()
    assert [event.text for event in received if isinstance(event, TextDelta)] == burst.chunks
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"
    assert burst.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelling_a_full_queue_cleans_the_model_before_consumption_resumes(protocol: str) -> None:
    burst = BurstSSE(protocol)
    burst.release_close.clear()
    transport = RecordingTransport([burst, ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("discard this partial reply")
        try:
            assert isinstance(await anext(events), UserMessageAccepted)
            await asyncio.wait_for(burst.overflow.wait(), timeout=2)
            agent.cancel()
            await asyncio.wait_for(burst.closing.wait(), timeout=2)
            agent.cancel()
            assert not agent.is_idle and not burst.closed
            with pytest.raises(RuntimeError, match="in progress"):
                agent.stream_reply("too soon")
            burst.release_close.set()
            await asyncio.wait_for(agent.wait_idle(), timeout=2)
            assert agent.is_idle and burst.closed
            assert len(transport.requests) == 1
            received = [event async for event in events]
            assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"
            assert len([event for event in received if isinstance(event, TurnFinished)]) == 1
            assert not any(isinstance(event, (AgentFailed, ReplyCompleted)) for event in received)
            _ = [event async for event in agent.stream_reply("follow-up")]
        finally:
            burst.release_close.set()
            await events.aclose()
    assert "discard this partial reply" not in transport.requests[1].content.decode()
    assert "0,1,2," not in transport.requests[1].content.decode()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["close_stream", "cancel_consumer", "close_agent"])
async def test_closing_a_consumer_waits_for_the_model_and_stops_event_delivery(protocol: str, ending: str) -> None:
    pending = ControlledSSE(reply_events(protocol), gate_after=0)
    pending.release_close.clear()
    transport = RecordingTransport([pending, ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("interrupted")
        assert isinstance(await anext(events), UserMessageAccepted)
        await asyncio.wait_for(pending.blocked.wait(), timeout=2)
        if ending == "cancel_consumer":
            entered = asyncio.Event()

            async def receive() -> None:
                entered.set()
                await anext(events)

            closing = asyncio.create_task(receive())
            await entered.wait()
            closing.cancel()
        else:
            closing = asyncio.create_task(events.aclose() if ending == "close_stream" else agent.aclose())
        try:
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            assert not closing.done() and not pending.closed and not transport.closed
            agent.cancel()
            closing.cancel()
            with pytest.raises(RuntimeError, match="in progress|closed"):
                agent.stream_reply("too soon")
        finally:
            pending.release_close.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, timeout=2)
        assert pending.closed
        assert [event async for event in events] == []
        if ending != "close_agent":
            assert agent.is_idle
            _ = [event async for event in agent.stream_reply("follow-up")]
            field = "messages" if protocol == "anthropic" else "input"
            assert json.loads(transport.requests[1].content)[field] == [SESSION_ENVIRONMENT, *turn_input("follow-up")]
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_repeated_cancellation_of_agent_close_waits_for_network_shutdown(protocol: str) -> None:
    class ClosingTransport(RecordingTransport):
        def __init__(self) -> None:
            super().__init__(ControlledSSE(reply_events(protocol)))
            self.closing = asyncio.Event()
            self.release_close = asyncio.Event()

        async def aclose(self) -> None:
            self.closing.set()
            await self.release_close.wait()
            await super().aclose()

    transport = ClosingTransport()
    agent = create_agent(provider_config(protocol), transport=transport)
    closing = asyncio.create_task(agent.aclose())
    try:
        await asyncio.wait_for(transport.closing.wait(), timeout=2)
        closing.cancel()
        cancelled = asyncio.Event()

        def repeat_cancel() -> None:
            closing.cancel()
            cancelled.set()

        asyncio.get_running_loop().call_soon(repeat_cancel)
        await cancelled.wait()
        assert not closing.done() and not transport.closed
    finally:
        transport.release_close.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, timeout=2)
        await agent.aclose()
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("stage", ["before", "during"])
async def test_full_queue_cancellation_joins_real_file_work_and_replays_its_actual_result(
    tmp_path: Path, protocol: str, stage: str,
) -> None:
    hold = CommitHold("before" if stage == "before" else "during")
    (tmp_path / "notes.txt").write_text("fact\n", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    writer = WriteFileTool(tmp_path, hold=hold)
    writer.name = "held_write"
    registry.register(writer)
    calls = (
        *(read_call(f"read_{index}", "notes.txt") for index in range(127)),
        ("write", "held_write", ('{"path":"saved.txt","content":"saved"}',)),
        ("later", "write_file", ('{"path":"later.txt","content":"no"}',)),
    )
    batch = batch_events(protocol, calls)
    if protocol == "anthropic":
        batch = [event for event in batch if event.get("delta", {}).get("type") != "thinking_delta"]
    transport = RecordingTransport([ControlledSSE(batch), ControlledSSE(reply_events(protocol))])
    async with open_client(protocol, transport, registry) as agent:
        events = agent.stream_reply("read and save")
        try:
            assert isinstance(await anext(events), UserMessageAccepted)
            assert await asyncio.to_thread(hold.entered.wait, 3)
            agent.cancel()
            waiting_started = asyncio.Event()

            async def wait_idle() -> None:
                waiting_started.set()
                await agent.wait_idle()

            waiting = asyncio.create_task(wait_idle())
            await waiting_started.wait()
            agent.cancel()
            assert not agent.is_idle and not waiting.done()
            assert not (tmp_path / "saved.txt").exists()
            with pytest.raises(RuntimeError, match="in progress"):
                agent.stream_reply("too soon")
            hold.release.set()
            await asyncio.wait_for(waiting, timeout=3)
            assert agent.is_idle and len(transport.requests) == 1
            # Context submission and cleanup do not require draining the old stream.
            _ = [event async for event in agent.stream_reply("follow-up")]
            received = [event async for event in events]
        finally:
            hold.release.set()
            await events.aclose()
    results = [event for event in received if isinstance(event, ToolFinished)]
    status = "cancelled" if stage == "before" else "success"
    assert [event.result.status for event in results] == ["success"] * 127 + [status, "skipped"]
    assert [result["status"] for _, result in result_pairs(protocol, transport.requests[1])] == ["success"] * 127 + [status, "skipped"]
    assert len([event for event in received if isinstance(event, ToolStarted)]) == 128
    assert len([event for event in received if isinstance(event, TurnFinished)]) == 1
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"
    assert not (tmp_path / "later.txt").exists() and not list(tmp_path.glob(".replux-*"))
    if stage == "during":
        assert (tmp_path / "saved.txt").read_text(encoding="utf-8") == "saved"
    else:
        assert not (tmp_path / "saved.txt").exists()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["consume", "close_stream", "cancel_consumer"])
async def test_a_background_cleanup_defect_reaches_the_caller_even_with_a_full_queue(protocol: str, ending: str) -> None:
    burst = BurstSSE(protocol)
    burst.close_error = RuntimeError("cleanup defect")
    burst.release_close.clear()
    transport = RecordingTransport(burst)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("hello")
        assert isinstance(await anext(events), UserMessageAccepted)
        await asyncio.wait_for(burst.overflow.wait(), timeout=2)

        async def finish() -> None:
            if ending == "close_stream":
                await events.aclose()
            else:
                async for _ in events:
                    pass

        if ending == "consume":
            agent.cancel()
        finishing = asyncio.create_task(finish())
        if ending == "cancel_consumer":
            # The first receive frees a slot and reaches the transport's next
            # progress barrier before the consumer can wait on another event.
            await asyncio.wait_for(burst.after_overflow.wait(), timeout=2)
            finishing.cancel()
        try:
            await asyncio.wait_for(burst.closing.wait(), timeout=2)
            assert not finishing.done() and not burst.closed
        finally:
            burst.release_close.set()
            with pytest.raises(RuntimeError, match="cleanup defect"):
                await asyncio.wait_for(finishing, timeout=2)
            await events.aclose()
    assert burst.closed and transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_one_turn_rejects_competing_consumers(protocol: str) -> None:
    response = reply_events(protocol)
    if protocol == "anthropic":
        response[0]["message"]["usage"]["cache_read_input_tokens"] = 6
    else:
        response[0]["response"]["usage"] = {"input_tokens_details": {"cached_tokens": 6}}
    pending = ControlledSSE(response, gate_after=0)
    transport = RecordingTransport(pending)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("hello")
        assert isinstance(await anext(events), UserMessageAccepted)
        await asyncio.wait_for(pending.blocked.wait(), timeout=2)
        entered = asyncio.Event()

        async def receive() -> object:
            entered.set()
            return await anext(events)

        receiving = asyncio.create_task(receive())
        await entered.wait()
        try:
            with pytest.raises(RuntimeError, match="one consumer"):
                await anext(events)
            agent.cancel()
            assert await asyncio.wait_for(receiving, timeout=2) == StepCacheUsage(
                6 if protocol == "anthropic" else None, turn_id=1, step=1,
            )
            ended = await anext(events)
            assert isinstance(ended, TurnFinished) and ended.reason == "cancelled"
            assert [event async for event in events] == []
        finally:
            await events.aclose()
    assert pending.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancellation_before_the_turn_task_enters_starts_no_model_request(protocol: str) -> None:
    transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("cancel immediately")
        with pytest.raises(RuntimeError, match="in progress"):
            agent.stream_reply("second submission")
        agent.cancel()
        received = [event async for event in events]
        assert agent.is_idle
        assert len(received) == 2
        assert isinstance(received[0], UserMessageAccepted)
        assert isinstance(received[1], TurnFinished) and received[1].reason == "cancelled"
        assert not transport.requests


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_an_active_receiver_waits_for_cleanup_when_another_task_closes_its_stream(protocol: str) -> None:
    pending = ControlledSSE(reply_events(protocol), gate_after=0)
    pending.release_close.clear()
    transport = RecordingTransport(pending)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("hello")
        assert isinstance(await anext(events), UserMessageAccepted)
        await asyncio.wait_for(pending.blocked.wait(), timeout=2)
        entered = asyncio.Event()

        async def receive() -> object:
            entered.set()
            return await anext(events)

        receiving = asyncio.create_task(receive())
        await entered.wait()
        closing = asyncio.create_task(events.aclose())
        try:
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            assert not receiving.done() and not closing.done()
        finally:
            pending.release_close.set()
            await asyncio.wait_for(closing, timeout=2)
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(receiving, timeout=2)
        assert pending.closed and agent.is_idle


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_closing_the_agent_before_its_turn_enters_starts_no_model_request(protocol: str) -> None:
    transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
    agent = create_agent(provider_config(protocol), transport=transport)
    events = agent.stream_reply("close immediately")
    await agent.aclose()
    assert not transport.requests and transport.closed
    assert [event async for event in events] == []


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_new_submission_cannot_hide_an_unconsumed_background_defect(protocol: str) -> None:
    pending = ControlledSSE(reply_events(protocol), close_error=RuntimeError("unconsumed defect"))
    transport = RecordingTransport([pending, ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = agent.stream_reply("first")
        assert isinstance(await anext(events), UserMessageAccepted)

        async def until_idle() -> None:
            while not agent.is_idle:
                tick = asyncio.Event()
                asyncio.get_running_loop().call_soon(tick.set)
                await tick.wait()

        await asyncio.wait_for(until_idle(), timeout=2)
        try:
            with pytest.raises(RuntimeError, match="unconsumed defect"):
                agent.stream_reply("must not start")
        finally:
            try:
                await events.aclose()
            except RuntimeError as error:
                assert str(error) == "unconsumed defect"
    assert pending.closed and transport.closed
    assert len(transport.requests) == 1
