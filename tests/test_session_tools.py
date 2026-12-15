"""Tool execution evidence across Agent lifetimes."""

import asyncio
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import CompactionFinished, PermissionRequested, ToolFinished
from replux.tools import ToolRegistry
from tests.support import RecordingTransport, provider_config
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import native_calls
from tests.test_parallel_reads import ControlledRead
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN, plan_response
from tests.test_sessions import records
from tests.test_tool_batch import open_client, read_call, result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_each_result_is_durable_on_completion_and_replays_in_its_batch(protocol: str) -> None:
    Path("slow").write_text("first")
    Path("fast").write_text("second")
    reader = ControlledRead(Path.cwd(), ("slow", "fast", "missing"))
    registry = ToolRegistry()
    registry.register(reader)
    transport = RecordingTransport([
        tool_response(protocol, read_call("same", "slow"), read_call("other", "fast")),
        tool_response(protocol, read_call("same", "missing"), write_call("later", "out", "unused")),
        text_response(protocol, "Review complete."),
    ])
    async with open_client(protocol, transport, registry) as agent, asyncio.timeout(5):
        directory = agent.session.path
        stream = agent.stream_reply("Inspect the files")
        try:
            await reader.entered["fast"].wait()
            user, assistant = records(directory)
            assert user["role"] == "user" and assistant["role"] == "assistant"
            assert assistant["content"] == "我先读文件。"
            native = json.dumps(assistant["native"])
            assert ("tool-signature+/=" if protocol == "anthropic" else "opaque-offline-data") in native
            assert all(value in native for value in ("read_file", "slow", "fast", "same", "other"))
            reader.release["fast"].set()
            async for event in stream:
                if isinstance(event, ToolFinished):
                    assert event.call_id == "other"
                    break
            first = records(directory)[-1]
            assert first["role"] == "tool_result" and first["tool_use_id"] == "other"
            assert first["status"] == "success" and "second" in first["content"]
            reader.release_all()
            _ = [event async for event in stream]
        finally:
            reader.release_all()
            await stream.aclose()
    saved = records(directory)
    assert [r["seq"] for r in saved] == list(range(1, 10))
    assert [r["step"] for r in saved if r.get("role") == "assistant"] == [1, 2, 3]
    assert [(r["step"], r["tool_use_id"]) for r in saved if r.get("role") == "tool_result"] == [
        (1, "other"), (1, "same"), (2, "same"), (2, "later"),
    ]
    expected = result_pairs(protocol, transport.requests[-1])
    assert [(key, result["status"]) for key, result in expected] == [
        ("same", "success"), ("other", "success"), ("same", "error"), ("later", "skipped"),
    ]
    Path("slow").write_text("replacement data")
    resumed = RecordingTransport(text_response(protocol, "Done."))
    async with create_agent(provider_config(protocol), transport=resumed) as agent:
        agent.switch_session(directory.name)
        await complete_turn(agent, "Continue")
    [request] = resumed.requests
    assert native_calls(json.loads(request.content)) == [
        ("same", "read_file", {"path": "slow"}), ("other", "read_file", {"path": "fast"}),
        ("same", "read_file", {"path": "missing"}), ("later", "write_file", {"path": "out", "content": "unused"}),
    ]
    assert result_pairs(protocol, request) == expected
    body = request.content.decode()
    assert body.count("Inspect the files") == body.count("Review complete.") == 1
    assert body.count("我先读文件。") == 2 and "replacement data" not in body
    assert "tool-signature" not in body and "opaque-offline-data" not in body
    assert not Path("out").exists()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("release", ["never", "before_resume", "another_window"])
async def test_compacting_after_resume_preserves_only_a_still_pinned_plan(protocol: str, release: str) -> None:
    config = provider_config(protocol)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), tool_response(protocol, read_call("guide", "notes")),
        plan_response(protocol), text_response(protocol, "Which change?"),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review the history.")
        agent.switch_mode("plan")
        await complete_turn(agent, "Prepare a plan.")
        await complete_turn(agent, "Clarify the last step.")
        if release == "before_resume":
            agent.switch_mode("work")
            agent.switch_mode("plan")
        session_id = agent.session.meta.id

    resumed = RecordingTransport([text_response(protocol, RESPONSE), text_response(protocol, "OK.")])
    async with create_agent(config, transport=resumed) as agent:
        turns = agent.switch_session(session_id)
        assert turns[1].plan.text == PLAN and agent.mode == "work" and not resumed.requests
        if release == "another_window":
            async with create_agent(config, transport=RecordingTransport([])) as second:
                second.switch_session(session_id)
                second.switch_mode("plan")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        await complete_turn(agent, "Review only.")
    summary, follow_up = resumed.requests
    proposal = ("proposal", "request_plan_approval", {"plan": PLAN})
    assert native_calls(json.loads(summary.content))[-1] == proposal
    assert native_calls(json.loads(follow_up.content)) == ([proposal] if release == "never" else [])
    assert [key for key, _ in result_pairs(protocol, follow_up)] == (["proposal"] if release == "never" else [])
    assert follow_up.content.count(b"Which change?") == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_resume_uses_current_rules_and_drops_pending_and_temporary_permissions(protocol: str) -> None:
    rules = Path("policy.yaml")
    transport = RecordingTransport([
        tool_response(
            protocol, write_call("one", "one", "v1"), write_call("temp", "temp", "v1"), write_call("saved", "saved", "v1"),
        ),
        text_response(protocol, "Saved."),
        tool_response(protocol, write_call("waiting", "waiting", "never")),
        tool_response(protocol, write_call("update", "saved", "v2"), write_call("new", "new", "v2")),
        tool_response(protocol, write_call("again", "temp", "v2")),
        tool_response(protocol, write_call("retry", "one", "v2")),
        text_response(protocol, "Checked."),
    ])
    config = provider_config(protocol)
    async with create_agent(config, transport=transport, permission_mode="default", project_path=rules) as agent:
        await complete_turn(agent, "Save three files", one="allow_once", temp="allow_session", saved="allow_always")
        agent.switch_permission_mode("strict")
        stream = agent.stream_reply("Await approval")
        async for event in stream:
            if isinstance(event, PermissionRequested):
                pending_id = event.request_id
                break
        await stream.aclose()
        rules.write_text("mode: bypassPermissions\nallow: [write_file(new)]\n")
        session_id = agent.session.meta.id
        turns = agent.switch_session(session_id)
        assert turns[-1].reason == "cancelled" and agent.permission_mode == "default"
        with pytest.raises(ValueError, match="Unknown"):
            agent.resolve_permission(pending_id, "allow_once")
        await complete_turn(agent, "Update files", again="deny", retry="deny")
    assert b"Await approval" not in transport.requests[-1].content
    assert not Path("waiting").exists() and Path("temp").read_text() == Path("one").read_text() == "v1"
    assert Path("new").read_text() == Path("saved").read_text() == "v2"

    async with create_agent(config, transport=RecordingTransport([]), project_path=rules) as other:
        rules.write_text("mode: strict\n")
        other.switch_session(session_id)
        assert other.permission_mode == "strict"
