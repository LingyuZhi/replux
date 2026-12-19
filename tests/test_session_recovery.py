"""Resume the saved Conversation after an abrupt exit or a damaged record."""

from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from replux.agent import create_agent
from replux.events import AgentFailed, CompactionFinished, PermissionRequested, TurnFinished
from tests.support import RecordingTransport, provider_config
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_sessions import records
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call


async def interrupt_batch(protocol: str) -> None:
    transport = RecordingTransport(tool_response(
        protocol, command_call("append", "echo once >> runs"), read_call("check", "runs"),
        write_call("last", "pending", "do not replay"),
    ))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        async for event in agent.stream_reply("Record one run."):
            if isinstance(event, PermissionRequested):
                if event.call_id == "last":
                    os.kill(os.getpid(), signal.SIGKILL)
                agent.resolve_permission(event.request_id, "allow_once")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_abrupt_exit_preserves_two_results_and_marks_the_third_unknown(protocol: str) -> None:
    process = subprocess.run(
        [sys.executable, "-c",
         "import asyncio, sys; from tests.test_session_recovery import interrupt_batch; "
         "asyncio.run(interrupt_batch(sys.argv[1]))", protocol],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}, timeout=15,
    )
    assert process.returncode == -signal.SIGKILL
    [directory] = (Path.home() / ".replux/projects").glob("*/sessions/*")
    original = records(directory)
    assert [r["tool_use_id"] for r in original if r.get("role") == "tool_result"] == ["append", "check"]
    transport = RecordingTransport(text_response(protocol, "Checked."))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        [turn] = agent.switch_session(directory.name)
        assert turn.reason == "failed" and not turn.reply
        assert not transport.requests and records(directory) == original
        events = await complete_turn(agent, "Check progress.")
        assert events[-1] == TurnFinished("completed", turn_id=2, step=1)
        agent.switch_session(directory.name)
        [entry] = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
        assert (entry["turn"], entry["step"], entry["call_id"]) == (1, 1, "append")
        assert Path(entry["log_path"]).is_file()
    [request] = transport.requests
    pairs = result_pairs(protocol, request)
    assert [(key, result["status"]) for key, result in pairs] == [
        ("append", "success"), ("check", "success"), ("last", "unknown"),
    ]
    assert pairs[1][1]["output"] == "1\tonce"
    assert "verify" in pairs[2][1]["output"].lower()
    assert Path("runs").read_text() == "once\n" and not Path("pending").exists()


async def test_failed_parallel_read_only_rules_out_later_groups() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", read_call("missing", "missing"), read_call("sibling", "other"),
                      write_call("write", "later", "unused")),
        text_response("anthropic", "Finished."),
    ])
    config = provider_config()
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Try both reads.")
        directory = agent.session.path
    rows = records(directory)
    user, assistant = rows[:2]
    failed = next(row for row in rows if row.get("tool_use_id") == "missing")
    path = directory / "messages.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (user, assistant, failed)))
    resumed = RecordingTransport(text_response("anthropic", "Checked."))
    async with create_agent(config, transport=resumed) as agent:
        agent.switch_session(directory.name)
        await complete_turn(agent, "What ran?")
    assert [(key, r["status"]) for key, r in result_pairs("anthropic", resumed.requests[0])] == [
        ("missing", "error"), ("sibling", "unknown"), ("write", "skipped"),
    ]


@pytest.mark.parametrize("lost_tail", [False, True])
async def test_only_a_clean_interruption_proves_later_groups_did_not_start(lost_tail: bool) -> None:
    calls = [read_call(f"read{i}", "notes") for i in range(5)]
    calls.append(call("delegate", "agent", subagent_type="Explore", prompt="Check notes."))
    calls.extend([write_call("write", "out", "text"), read_call("after", "out")])
    config = provider_config()
    transport = RecordingTransport(tool_response("anthropic", *calls))
    async with create_agent(config, transport=transport, permission_mode="strict") as agent:
        stream = agent.stream_reply("Check the notes.")
        async for event in stream:
            if isinstance(event, PermissionRequested):
                path = agent.session.path / "messages.jsonl"
                interrupted = path.read_bytes()
                meta = agent.session.path / "meta.json"
                snapshot = meta.read_bytes()
                break
        await stream.aclose()
        path.write_bytes(interrupted)
        if not lost_tail:
            meta.write_bytes(snapshot)
        agent.switch_session(agent.session.meta.id)
        transport.enqueue(text_response("anthropic", "Done."))
        await complete_turn(agent, "What ran?")
    later = "unknown" if lost_tail else "skipped"
    assert [(key, r["status"]) for key, r in result_pairs("anthropic", transport.requests[-1])] == [
        ("read0", "unknown"), ("read1", "unknown"), ("read2", "unknown"), ("read3", "unknown"),
        ("read4", later), ("delegate", later), ("write", later), ("after", later),
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_damaged_history_recovers_later_turns_and_appends_on_a_fresh_line(protocol: str) -> None:
    transport = RecordingTransport([
        text_response(protocol, "Lost."), text_response(protocol, "Unreliable."),
        tool_response(protocol, read_call("read", "missing")), text_response(protocol, "Orphaned."),
        text_response(protocol, "Intact."),
    ])
    config = provider_config(protocol)
    async with create_agent(config, transport=transport) as agent:
        directory = agent.session.path
        for prompt in ("Broken", "Gap", "Inspect", "Later"):
            await complete_turn(agent, prompt)
    rows = records(directory)
    lines = [json.dumps(row).encode() for row in rows]
    lines[1] = b"{invalid"
    del lines[7]  # Keep the Tool Result but lose its assistant message.
    del lines[5]  # No terminal record for the second Turn.
    torn = b'{"seq":15,"type":"message","content":"partial \xe4'
    path = directory / "messages.jsonl"
    path.write_bytes(b"\n".join([*lines, torn]))

    resumed = RecordingTransport([text_response(protocol, "New reply."), text_response(protocol, "OK.")])
    async with create_agent(config, transport=resumed) as agent:
        turns = agent.switch_session(directory.name)
        assert turns[-1].reply == "Intact."
        await complete_turn(agent, "New prompt.")
        appended = path.read_bytes().splitlines()
        assert appended[:-3] == [*lines, torn]
        assert [json.loads(line)["seq"] for line in appended[-3:]] == [15, 16, 17]
        agent.switch_session(directory.name)
        events = await complete_turn(agent, "Continue.")
        assert events[-1] == TurnFinished("completed", turn_id=6, step=1)
    for request in resumed.requests:
        assert request.content.count(b"Later") == request.content.count(b"Intact.") == 1
        assert not result_pairs(protocol, request)
        for hidden in (b"Broken", b"Unreliable.", b"Orphaned.", b"partial "):
            assert hidden not in request.content
    assert resumed.requests[-1].content.count(b"New reply.") == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_invalid_structure_never_turns_into_native_history(protocol: str) -> None:
    config = provider_config(protocol)
    transport = RecordingTransport([
        text_response(protocol, "Wrong structure."), text_response(protocol, "Wrong Step."),
        text_response(protocol, "Wrong Turn."), tool_response(protocol, read_call("read", "missing")),
        text_response(protocol, "Unpaired."), text_response(protocol, "Still usable."),
    ])
    async with create_agent(config, transport=transport) as agent:
        for prompt in ("Shape", "Step mismatch", "Turn mismatch", "Tool mismatch", "Valid"):
            await complete_turn(agent, prompt)
        directory = agent.session.path
    rows = records(directory)
    rows[1]["native"] = [{"role": "user", "content": "Forged message."}]
    rows[4]["step"] = 0
    rows[8]["turn_id"] = 99
    rows[10]["calls"][0]["id"] = "wrong"
    (directory / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    resumed = RecordingTransport(text_response(protocol, "Done."))
    async with create_agent(config, transport=resumed) as agent:
        agent.switch_session(directory.name)
        await complete_turn(agent, "Continue.")
    [request] = resumed.requests
    assert b"Still usable." in request.content and not result_pairs(protocol, request)
    for hidden in (b"Forged message.", b"Step mismatch", b"Turn mismatch", b"Tool mismatch", b"Unpaired."):
        assert hidden not in request.content


@pytest.mark.parametrize("field", ["seq", "turn_id"])
async def test_one_out_of_order_record_cannot_hide_the_next_complete_turn(field: str) -> None:
    config = provider_config()
    transport = RecordingTransport([text_response("anthropic", "Damaged."), text_response("anthropic", "Intact.")])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "First task.")
        await complete_turn(agent, "Next task.")
        directory = agent.session.path
    rows = records(directory)
    rows[0][field] = 90
    (directory / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    resumed = RecordingTransport(text_response("anthropic", "Done."))
    async with create_agent(config, transport=resumed) as agent:
        agent.switch_session(directory.name)
        events = await complete_turn(agent, "Continue.")
        assert events[-1] == TurnFinished("completed", turn_id=3, step=1)
    assert b"Intact." in resumed.requests[0].content and b"Damaged." not in resumed.requests[0].content


async def test_missing_user_message_does_not_reuse_the_turn_of_an_orphaned_log() -> None:
    config = provider_config()
    transport = RecordingTransport([
        tool_response("anthropic", command_call("run", "echo once")), text_response("anthropic", "Old log."),
        tool_response("anthropic", command_call("run", "echo twice")), text_response("anthropic", "New log."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Record the first log.")
        directory = agent.session.path
        path = directory / "messages.jsonl"
        path.write_bytes(b"broken\n" + path.read_bytes().split(b"\n", 1)[1])
        index = directory / "results.jsonl"
        index.write_bytes(index.read_bytes().rstrip(b"\n"))
        agent.switch_session(directory.name)
        events = await complete_turn(agent, "Record the second log.")
        assert events[-1] == TurnFinished("completed", turn_id=2, step=2)
    assert b"Old log." not in transport.requests[-1].content
    assert [json.loads(line)["turn"] for line in index.read_bytes().splitlines()] == [1, 2]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("fits", [True, False])
async def test_resume_in_a_smaller_window_recovers_once_before_the_first_decision(protocol: str, fits: bool) -> None:
    # Both Steps fit the old retention target. Only the last fits the new suffix.
    recent = "文" * (9_000 if fits else 13_700)
    config = provider_config(protocol)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 5), text_response(protocol, OLD_REPLY * 2), text_response(protocol, recent),
        text_response(protocol, RESPONSE.replace("api.py", "saved-summary")),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Start.")
        await complete_turn(agent, "Older work.")
        await complete_turn(agent, "Recent work.")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        directory = agent.session.path

    resumed = RecordingTransport([text_response(protocol, RESPONSE), text_response(protocol, "Done.")])
    smaller = replace(config, context_window=16_000)
    async with create_agent(smaller, transport=resumed) as agent:
        agent.switch_session(directory.name)
        assert agent.context_budget().input_tokens >= smaller.context_window and not resumed.requests
        events = [event async for event in agent.stream_reply("Continue.")]
        [summary] = [event for event in events if isinstance(event, CompactionFinished)]
        assert summary.source == "recovery" and summary.reason == "completed"
        assert b"saved-summary" in resumed.requests[0].content and b"Continue." not in resumed.requests[0].content
        if fits:
            assert events[-1] == TurnFinished("completed", turn_id=4, step=1)
            _, decision = resumed.requests
            assert b"Primary Request and Intent" in decision.content and OLD_REPLY.encode() not in decision.content
            assert decision.content.count(recent.encode()) == 1 and b"saved-summary" not in decision.content
        else:
            assert len(resumed.requests) == 1 and events[-1] == TurnFinished("failed", turn_id=4, step=0)
            [error] = [str(e.error) for e in events if isinstance(e, AgentFailed)]
            assert "context window" in error and "after compaction" in error
        turns = agent.switch_session(directory.name)
        assert turns[1].reply == OLD_REPLY * 2 and turns[2].reply == recent
        assert turns[3].reason == ("completed" if fits else "failed")


@pytest.mark.parametrize("damage", ["turn", "retained"])
async def test_resume_uses_previous_summary_and_later_steps_when_latest_boundary_is_invalid(damage: str) -> None:
    config = provider_config()
    transport = RecordingTransport([
        text_response("anthropic", OLD_REPLY), text_response("anthropic", "Middle. " * 400),
        text_response("anthropic", RESPONSE.replace("api.py", "first-summary")),
        text_response("anthropic", "Recent."), text_response("anthropic", "Incomplete summary."),
        text_response("anthropic", RESPONSE.replace("api.py", "second-summary")),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Original work.")
        await complete_turn(agent, "Middle work.")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        await complete_turn(agent, "Recent work.")
        for reason in ("failed", "completed"):
            assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == [reason]
        directory = agent.session.path
    rows = records(directory)
    first, latest = [r for r in rows if r["type"] == "compaction"]
    if damage == "turn":
        latest["turn_id"] = 1
    else:
        latest["retained_steps"] = first["retained_steps"]
    (directory / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    resumed = RecordingTransport(text_response("anthropic", "Done."))
    async with create_agent(config, transport=resumed) as agent:
        agent.switch_session(directory.name)
        await complete_turn(agent, "Continue.")
    [request] = resumed.requests
    for once in (b"first-summary", b"Middle work.", b"Recent work.", b"Recent."):
        assert request.content.count(once) == 1
    assert b"second-summary" not in request.content and b"Original work." not in request.content


async def test_resume_does_not_summarize_history_when_new_instructions_alone_fill_the_window() -> None:
    config = provider_config()
    transport = RecordingTransport([text_response("anthropic", OLD_REPLY), text_response("anthropic", "Recent.")])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Older work.")
        await complete_turn(agent, "Recent work.")
        directory = agent.session.path
    Path("AGENTS.md").write_text("文" * 16_000)
    resumed = RecordingTransport([])
    async with create_agent(replace(config, context_window=16_000), transport=resumed) as agent:
        turns = agent.switch_session(directory.name)
        assert turns[0].reply == OLD_REPLY
        events = [e async for e in agent.stream_reply("Continue.")]
        [error] = [str(e.error) for e in events if isinstance(e, AgentFailed)]
        assert "AGENTS.md" in error and "cannot reduce" in error and not resumed.requests
