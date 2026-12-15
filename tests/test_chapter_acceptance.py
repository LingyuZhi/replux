"""Chapter handoff through public Agent events, native requests, and real files."""

import asyncio
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import AgentEvent, PlanCompleted, ReplyCompleted, ToolFinished, ToolStarted, TurnFinished
from replux.tools import ToolRegistry, ToolResult
from replux.tools.commit import CommitHold
from replux.tools.request_plan_approval import RequestPlanApprovalTool
from replux.tools.run_command import RunCommandParams, RunCommandTool
from replux.tools.session import SessionDirectory
from replux.tools.write_file import WriteFileTool
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_parallel_reads import ControlledRead
from tests.test_mcp_tool_calls import native_calls
from tests.test_plan_delivery import PLAN, plan_response
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs


class HeldCommand(RunCommandTool):
    """Hold a real checked Bash command between two read groups."""

    parallel_safe = True

    def __init__(self, root: Path, session: SessionDirectory) -> None:
        super().__init__(root, session)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def execute(
        self, params: RunCommandParams, *, plan_mode: bool = False, env: dict[str, str] | None = None,
    ) -> ToolResult:
        self.entered.set()
        await self.release.wait()
        return await super().execute(params, plan_mode=plan_mode, env=env)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_keeps_checked_bash_between_parallel_read_groups_and_replays_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    paths = ("notes with spaces.txt", "reference.txt", "after.txt")
    for path, content in zip(paths, ("TODO\n", "Reference\n", "After command\n")):
        (tmp_path / path).write_text(content, encoding="utf-8")
    monkeypatch.setenv("PLAN_FIXTURE", paths[0])
    monkeypatch.setenv("PLAN_PATTERN", "TODO")
    reader = ControlledRead(tmp_path, paths)
    session = SessionDirectory()
    command = HeldCommand(tmp_path, session)
    registry = ToolRegistry(session)
    for tool in (reader, command, WriteFileTool(tmp_path), RequestPlanApprovalTool()):
        registry.register(tool)
    calls = (
        read_call("reused", paths[0]), read_call("reference", paths[1]),
        command_call("bash", 'cat <"$PLAN_FIXTURE" | grep -nF "${PLAN_PATTERN}" && wc -l <"$PLAN_FIXTURE" 2>&1'),
        read_call("after", paths[2]),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(batch_events(protocol, (read_call("reused", paths[1]),))),
        plan_response(protocol),
        ControlledSSE(reply_events(protocol, text="Continue reviewing.")),
    ])
    received: list[AgentEvent] = []
    async with open_client(protocol, transport, registry) as agent:
        agent.switch_mode("plan")
        events = agent.stream_reply("explore and prepare a plan")
        try:
            await asyncio.wait_for(reader.entered[paths[1]].wait(), timeout=2)
            assert reader.active == reader.peak == 2
            assert not command.entered.is_set() and not reader.entered[paths[2]].is_set()
            reader.release[paths[1]].set()
            while not any(isinstance(event, ToolFinished) for event in received):
                received.append(await asyncio.wait_for(anext(events), timeout=2))
            assert isinstance(received[-1], ToolFinished) and received[-1].call_id == "reference"
            assert not command.entered.is_set()
            reader.release[paths[0]].set()
            await asyncio.wait_for(command.entered.wait(), timeout=2)
            assert reader.active == 0 and not reader.entered[paths[2]].is_set()
            command.release.set()
            await asyncio.wait_for(reader.entered[paths[2]].wait(), timeout=2)
            reader.release[paths[2]].set()
            received.extend([event async for event in events])
            assert agent.mode == "plan" and len(transport.requests) == 3
            _ = [event async for event in agent.stream_reply("review before implementation")]
        finally:
            reader.release_all()
            command.release.set()
            await events.aclose()
        logs = list(session.path.glob("*.log"))
        assert len(logs) == 1 and "1:TODO" in logs[0].read_text(encoding="utf-8")
    finished = [event for event in received if isinstance(event, ToolFinished)]
    assert [(event.step, event.call_id) for event in finished] == [
        (1, "reference"), (1, "reused"), (1, "bash"), (1, "after"), (2, "reused"), (3, "proposal"),
    ]
    assert all(event.result.status == "success" for event in finished)
    positions = {
        (type(event), event.step, event.call_id): index for index, event in enumerate(received)
        if isinstance(event, (ToolStarted, ToolFinished))
    }
    assert positions[ToolFinished, 1, "reused"] < positions[ToolStarted, 1, "bash"]
    assert positions[ToolFinished, 1, "bash"] < positions[ToolStarted, 1, "after"]
    assert [call_id for call_id, _ in result_pairs(protocol, transport.requests[1])] == [
        "reused", "reference", "bash", "after",
    ]
    assert result_pairs(protocol, transport.requests[2])[-1][1]["output"] == "1\tReference"
    [plan] = [event for event in received if isinstance(event, PlanCompleted)]
    assert plan.text == PLAN and plan.response_text == "Review this proposal." and plan.step == 3
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"
    assert sum(isinstance(event, TurnFinished) for event in received) == 1
    proposal = native_calls(json.loads(transport.requests[3].content))[-1]
    assert proposal == ("proposal", "request_plan_approval", {"plan": PLAN})
    assert ("tool-signature+/=" if protocol == "anthropic" else "opaque-offline-data") in transport.requests[3].content.decode()
    assert logs[0].is_file() and transport.closed
    assert (tmp_path / paths[0]).read_text(encoding="utf-8") == "TODO\n"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["cancel", "consumer_close"])
@pytest.mark.parametrize("boundary", ["commit", "reply"])
async def test_reviewed_plan_retains_real_writes_and_discards_partial_reply_when_implementation_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, ending: str, boundary: str,
) -> None:
    monkeypatch.setenv("PLAN_FIXTURE", "notes.txt")
    (tmp_path / "notes.txt").write_text("TODO\n", encoding="utf-8")
    reader = ControlledRead(tmp_path, ("notes.txt", "missing.txt"))
    reader.release_all()
    hold = CommitHold("during")
    session = SessionDirectory()
    registry = ToolRegistry(session)
    for tool in (reader, RunCommandTool(tmp_path, session), WriteFileTool(tmp_path, hold=hold), RequestPlanApprovalTool()):
        registry.register(tool)
    denied = command_call("reused", 'cat <"$PLAN_FIXTURE" > forbidden.txt')
    corrected = command_call("reused", 'cat <"$PLAN_FIXTURE" | grep TODO')
    write = ("reused", "write_file", ('{"path":"saved.txt","content":"implemented"}',))
    later = ("later", "write_file", ('{"path":"later.txt","content":"must not run"}',))
    partial_text = "Unfinished implementation summary."
    partial_events = reply_events(protocol, text=partial_text)
    kind = "content_block_delta" if protocol == "anthropic" else "response.output_text.delta"
    gate = next(index for index, event in enumerate(partial_events) if event["type"] == kind)
    partial = ControlledSSE(partial_events, gate_after=gate)
    partial.release_close.clear()
    streams = [
        ControlledSSE(batch_events(protocol, (denied, read_call("skipped", "notes.txt")))),
        ControlledSSE(batch_events(protocol, (read_call("reused", "missing.txt"),))),
        ControlledSSE(batch_events(protocol, (corrected,))),
        plan_response(protocol),
        ControlledSSE(batch_events(protocol, (write, later) if boundary == "commit" else (write,))),
        *([partial] if boundary == "reply" else []),
        ControlledSSE(reply_events(protocol, text="The completed write is retained.")),
    ]
    transport = RecordingTransport(streams)
    async with open_client(protocol, transport, registry) as agent:
        agent.switch_mode("plan")
        planned = [event async for event in agent.stream_reply("explore before planning")]
        assert [event.result.error_code for event in planned if isinstance(event, ToolFinished)] == [
            "plan_mode_denied", None, "file_not_found", None, None,
        ]
        assert [(event.step, event.call_id) for event in planned if isinstance(event, ToolStarted)] == [
            (2, "reused"), (3, "reused"), (4, "proposal"),
        ]
        denied_results = [event for event in planned if isinstance(event, ToolFinished) and event.step == 1]
        assert [event.result.status for event in denied_results] == ["error", "skipped"]
        assert all(event.duration_seconds is None for event in denied_results)
        assert [payload["status"] for _, payload in result_pairs(protocol, transport.requests[1])] == ["error", "skipped"]
        assert result_pairs(protocol, transport.requests[1])[0][1]["error_code"] == "plan_mode_denied"
        assert result_pairs(protocol, transport.requests[2])[-1][1]["error_code"] == "file_not_found"
        assert result_pairs(protocol, transport.requests[3])[-1][1]["output"] == "Command finished with exit code 0.\n\nTODO\n"
        assert [event.text for event in planned if isinstance(event, PlanCompleted)] == [PLAN]
        assert not (tmp_path / "forbidden.txt").exists() and len(transport.requests) == 4
        session_path = session.path
        agent.switch_mode("work")
        assert len(transport.requests) == 4 and not (tmp_path / "saved.txt").exists()
        events = agent.stream_reply("implement the reviewed plan")
        stopped = asyncio.Event()

        async def stop() -> None:
            if ending == "cancel":
                agent.cancel()
                stopped.set()
                await agent.wait_idle()
            else:
                stopped.set()
                await events.aclose()

        stopping: asyncio.Task[None] | None = None
        received: list[AgentEvent] = []
        try:
            assert await asyncio.to_thread(hold.entered.wait, 3)
            if boundary == "reply":
                hold.release.set()
                await asyncio.wait_for(partial.blocked.wait(), timeout=2)
                assert (tmp_path / "saved.txt").read_text(encoding="utf-8") == "implemented"
                while not any(isinstance(event, ToolFinished) for event in received):
                    received.append(await asyncio.wait_for(anext(events), timeout=2))
                while not any(getattr(event, "text", None) == partial_text for event in received):
                    received.append(await asyncio.wait_for(anext(events), timeout=2))
            stopping = asyncio.create_task(stop())
            await asyncio.wait_for(stopped.wait(), timeout=2)
            if boundary == "reply":
                await asyncio.wait_for(partial.closing.wait(), timeout=2)
            assert not agent.is_idle and not stopping.done()
            agent.cancel()
            with pytest.raises(RuntimeError, match="in progress"):
                agent.stream_reply("too early")
            with pytest.raises(RuntimeError, match="Cancel.*cleanup"):
                agent.switch_mode("plan")
            hold.release.set()
            partial.release_close.set()
            await asyncio.wait_for(stopping, timeout=3)
            assert agent.is_idle and len(transport.requests) == (5 if boundary == "commit" else 6)
            assert (tmp_path / "saved.txt").read_text(encoding="utf-8") == "implemented"
            assert not (tmp_path / "later.txt").exists()
            if ending == "cancel":
                received.extend([event async for event in events])
                assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"
                assert sum(isinstance(event, TurnFinished) for event in received) == 1
            else:
                assert [event async for event in events] == []
            assert not any(isinstance(event, (ReplyCompleted, PlanCompleted)) for event in received)
            _ = [event async for event in agent.stream_reply("inspect the completed changes")]
            request = transport.requests[-1]
            context = json.loads(request.content)["messages" if protocol == "anthropic" else "input"]
            assert context.count({"role": "user", "content": "implement the reviewed plan"}) == 1
            assert partial_text not in request.content.decode()
            assert ("proposal", "request_plan_approval", {"plan": PLAN}) in native_calls(json.loads(request.content))
            pairs = result_pairs(protocol, request)
            assert [payload["status"] for _, payload in pairs[-(2 if boundary == "commit" else 1):]] == (
                ["success", "skipped"] if boundary == "commit" else ["success"]
            )
            assert "saved.txt" in pairs[-2 if boundary == "commit" else -1][1]["output"]
            assert not (tmp_path / "later.txt").exists()
        finally:
            hold.release.set()
            partial.release.set()
            partial.release_close.set()
            if stopping is not None:
                await stopping
            await events.aclose()
    assert transport.closed and all(stream.closed for stream in streams)
    assert len(list(session_path.glob("*.log"))) == 1
    resumed = RecordingTransport(ControlledSSE(reply_events(protocol)))
    async with create_agent(provider_config(protocol), transport=resumed) as other:
        other.switch_session(agent.session.meta.id)
        _ = [event async for event in other.stream_reply("Check the implementation")]
    [after_restart] = resumed.requests
    assert result_pairs(protocol, after_restart) == pairs
    assert partial_text not in after_restart.content.decode() and not (tmp_path / "later.txt").exists()
