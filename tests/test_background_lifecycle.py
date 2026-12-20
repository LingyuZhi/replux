"""Turn cancellation and Conversation cleanup across the public stream boundary."""

import asyncio
from pathlib import Path

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import TaskNotification, ToolFinished
from replux.tools import create_default_registry
from replux.tools.commit import CommitHold
from replux.tools.write_file import WriteFileTool
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_agent_events import BurstSSE
from tests.test_background_tasks import background
from tests.test_mcp_discovery import config_file, records, server, wait_blocked
from tests.test_mcp_results import LOOKUP
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import open_client, result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_closing_a_full_stream_stops_workers_before_parent_cleanup_and_keeps_the_write(protocol: str) -> None:
    hold = CommitHold("during")
    tools = create_default_registry(Path.cwd())
    tools.replace(WriteFileTool(Path.cwd(), hold=hold))
    worker = ControlledSSE(reply_events(protocol), gate_after=0)
    parent = BurstSSE(protocol)

    def respond(request: httpx.Request) -> ControlledSSE:
        if b"general-purpose subagent" in request.content:
            return tool_response(protocol, write_call("save", "source", "saved"), write_call("later", "later", "wrong"))
        if b"Explore subagent" in request.content:
            return worker
        return parent

    transport = RecordingTransport([
        tool_response(protocol, background("edit", "general-purpose"), background("research")),
        respond, respond, respond,
    ])
    async with open_client(protocol, transport, tools) as agent, asyncio.timeout(8):
        stream = agent.stream_reply("Change the source and investigate.")
        ids = []
        async for event in stream:
            if isinstance(event, ToolFinished):
                ids.append(event.result.details["task_id"])
                if len(ids) == 2:
                    break
        try:
            assert await asyncio.to_thread(hold.entered.wait, 2)
            await worker.blocked.wait()
            await parent.overflow.wait()
            assert not parent.after_overflow.is_set()
            parent.release_close.clear()
            closing = asyncio.create_task(stream.aclose())
            await parent.closing.wait()
            await asyncio.wait_for(worker.closing.wait(), 2)
            assert not closing.done() and not agent.is_idle
            parent.release_close.set()
            while not parent.closed:
                await asyncio.sleep(0)
            assert not closing.done() and not Path("source").exists()
        finally:
            parent.release_close.set()
            hold.release.set()
        await closing
        assert parent.closed and worker.closed and agent.is_idle
        assert Path("source").read_text() == "saved" and not Path("later").exists()
        transport.enqueue(tool_response(protocol, call("join", "agent", action="wait", task_ids=ids)),
                          text_response(protocol, "The write finished."))
        await complete_turn(agent, "What happened?")
    report = dict(result_pairs(protocol, transport.requests[-1]))["join"]
    assert [task["status"] for task in report["details"]["tasks"]] == ["cancelled", "cancelled"]
    assert "Wrote 5 bytes" in report["output"] and "skipped" in report["output"]


@pytest.mark.parametrize("leave", ["exit", "switch"])
async def test_leaving_saves_the_write_and_uncertain_external_outcome_without_replaying_the_task(
    tmp_path: Path, leave: str,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "outcomes")}))
    change = tool_response("anthropic", write_call("save", "feature.py", "ready"))
    change.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", background("feature", "general-purpose")), change,
        text_response("anthropic", "Started."), tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("lookup", LOOKUP, query="pending")),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        original = agent.session.meta.id
        events = await complete_turn(agent, "Implement the feature.")
        [task_id] = [str(e.result.details["task_id"]) for e in events if isinstance(e, ToolFinished)]
        change.release.set()
        await wait_blocked(log)
        if leave == "switch":
            await agent.tasks.cancel()
            agent.switch_session()
            assert not agent.tasks.all
    assert Path("feature.py").read_text() == "ready"
    resumed = RecordingTransport(text_response("anthropic", "Verify the lookup before retrying."))
    async with create_agent(config, transport=resumed) as agent:
        [saved] = agent.switch_session(original)
        assert not saved.damaged and not agent.tasks.all
        events = await complete_turn(agent, "What happened?")
        assert not any(isinstance(e, TaskNotification) for e in events)
    [request] = resumed.requests
    assert task_id.encode() in request.content
    assert b"Wrote 5 bytes" in request.content and b"feature.py" in request.content
    assert b"cancelled" in request.content and b"Outcome unknown" in request.content
    assert [key for key, _ in result_pairs("anthropic", request)] == ["feature"]
    assert sum(r.get("method") == "tools/call" for r in records(log)) == 1


async def test_stale_window_can_leave_without_losing_background_results_or_disrupting_the_other_writer() -> None:
    writing = tool_response("anthropic", write_call("save", "source", "saved"))
    writing.gate_after = 0
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("edit", "general-purpose")), writing,
        text_response("anthropic", "Started."), worker,
        text_response("anthropic", "Elsewhere."), text_response("anthropic", "All done."),
        text_response("anthropic", "Found the change."),
    ])
    config = provider_config()
    async with create_agent(config, transport=transport, permission_mode="acceptEdits") as agent, asyncio.timeout(6):
        original = agent.session.meta.id
        await complete_turn(agent, "Implement.")
        writing.release.set()
        await worker.blocked.wait()
        async with create_agent(config, transport=transport) as other:
            other.switch_session(original)
            await complete_turn(other, "Continue here.")
            await agent.tasks.cancel()
            agent.switch_session()
            await complete_turn(other, "Finish.")
        turns = agent.switch_session(original)
        assert [turn.user_input for turn in turns] == ["Implement.", "Continue here.", "Finish."]
        await complete_turn(agent, "Recover work.")
    assert transport.requests[-1].content.count(b"Wrote 5 bytes") == 1
