"""Foreground delegation and explicit waits through the terminal and native model requests."""

import asyncio
import json
from pathlib import Path

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.events import PermissionRequested, ToolFinished, ToolStarted, TurnFinished
from replux.tools import create_default_registry
from replux.tools.commit import CommitHold
from replux.tools.write_file import WriteFileTool
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_background_tasks import start_pair
from tests.test_investigations import FACT
from tests.test_load_skill_ui import assert_tool_pairs, skill_call
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install
from tests.test_tool_batch import open_client, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


HANDOFF_HINT = "Esc to background · Ctrl+C to cancel"


async def test_escape_hands_off_all_foreground_reads_only_after_closing_questions_menus_and_tasks() -> None:
    first = ControlledSSE(reply_events(text="CSV is supported."), gate_after=0)
    second = ControlledSSE(reply_events(text="Allow TSV too."), gate_after=0)
    plan = call("options", "agent", subagent_type="Plan", prompt="Review options.")
    transport = RecordingTransport([
        tool_response("anthropic", FACT, plan), first, second,
        tool_response("anthropic", call("format", "request_user_input", questions=[FORMAT])),
        text_response("anthropic", "Both started."), text_response("anthropic", "Reports received."),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(112, 36)) as pilot, asyncio.timeout(8):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Check export formats."
        await pilot.press("enter")
        while "Which format?" not in screen_text(app):
            await pilot.pause()
        assert HANDOFF_HINT not in screen_text(app)
        await pilot.press("escape", "/", "s", "escape")
        assert prompt.text == "/s"
        await pilot.press("ctrl+t")
        before = screen_text(app)
        assert before.count("foreground") == 2
        await pilot.press("enter", "escape", "escape")
        await pilot.pause(0.15)
        assert HANDOFF_HINT in screen_text(app) and len(transport.requests) == 4
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        assert "Both started." in screen_text(app) and prompt.text == "/s"
        assert not first.closed and not second.closed
        await pilot.press("ctrl+t")
        after = screen_text(app)
        assert after.count("background") == 2
        pairs = result_pairs("anthropic", transport.requests[-1])
        assert [key for key, _ in pairs] == ["inspect", "options", "format"]
        for _, launch in pairs[:2]:
            task_id = launch["details"]["task_id"]
            assert task_id in before and task_id in after and launch["details"]["status"] == "running"
        assert pairs[-1][1]["status"] == "skipped"
        await pilot.press("escape")
        first.release.set()
        second.release.set()
        while "Reports received." not in screen_text(app):
            await pilot.pause()
        assert prompt.text == "/s"
        final = transport.requests[-1]
        assert final.content.count(b"CSV is supported.") == final.content.count(b"Allow TSV too.") == 1
        assert final.content.count(b"<task-notification>") == 2
        assert result_pairs("anthropic", final) == pairs


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_handoff_finishes_the_inflight_write_once_and_blocks_new_approval_in_the_same_batch(protocol: str) -> None:
    install(Path(".replux/agents/editor.md"),
            "name: editor\ndescription: Update files.\ntools: [write_file, run_command]\nmaxSteps: 3")
    hold = CommitHold("during")
    tools = create_default_registry(Path.cwd())
    tools.replace(WriteFileTool(Path.cwd(), hold=hold))
    transport = RecordingTransport([
        tool_response(protocol, call("job", "agent", subagent_type="editor", prompt="Update the export.")),
        tool_response(protocol, command_call("record", "printf x >> log")),
        tool_response(protocol, write_call("save", "source", "saved"), command_call("check", "touch blocked")),
        text_response(protocol, "Started."),
    ])
    agent = open_client(protocol, transport, tools, permission_mode="acceptEdits")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(112, 40)) as pilot, asyncio.timeout(8):
        app.query_one("#prompt", TextArea).text = "Delegate the update."
        await pilot.press("enter")
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        assert HANDOFF_HINT not in screen_text(app)
        try:
            await pilot.press("1")
            assert await asyncio.to_thread(hold.entered.wait, 2)
            [temp] = Path.cwd().glob(".replux-*.tmp")
            written_inode = temp.stat().st_ino
            await pilot.press("ctrl+t", "enter")
            before = screen_text(app)
            assert "foreground" in before and "2/3 Steps" in before and "save · write_file" in before
            await pilot.press("escape", "escape", "escape")
            await app.workers.wait_for_complete()
            assert not Path("source").exists() and Path("log").read_text() == "x"
            [(_, launch)] = result_pairs(protocol, transport.requests[-1])
            task_id = launch["details"]["task_id"]
            assert task_id in before and launch["details"]["status"] == "running"
            await submit(app, pilot, f"/taskinfo {task_id}")
            after = screen_text(app)
            assert "background" in after and "2/3 Steps" in after and "save · write_file" in after
            await pilot.press("escape")
            transport.enqueue(
                tool_response(protocol, call("join", "agent", action="wait", task_ids=[task_id])),
                text_response(protocol, "Saved, check blocked."), text_response(protocol, "Check pending."),
            )
            app.query_one("#prompt", TextArea).text = "Wait for the edit."
            await pilot.press("enter")
        finally:
            hold.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        child, parent = transport.requests[-2:]
        assert {tool["name"] for tool in json.loads(child.content)["tools"]} == {"write_file", "run_command"}
        results = dict(result_pairs(protocol, child))
        assert results["record"]["status"] == results["save"]["status"] == "success"
        assert results["check"]["details"]["denied_by"] == "background"
        assert Path("log").read_text() == "x" and not Path("blocked").exists()
        assert Path("source").read_text() == "saved" and Path("source").stat().st_ino == written_inode
        assert [key for key, _ in result_pairs(protocol, parent)] == ["job", "join"]
        assert "Saved, check blocked." in dict(result_pairs(protocol, parent))["join"]["output"]
        assert parent.content.count(b"Saved, check blocked.") == 1 and b"<task-notification>" not in parent.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_sixty_seconds_excludes_approval_and_preserves_the_last_step_during_generation(
    protocol: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(Path(".replux/agents/editor.md"), "name: editor\ndescription: Edit files.\nmaxSteps: 2")
    write = tool_response(protocol, write_call("save", "source", "saved"))
    last = tool_response(protocol, write_call("second", "unapproved", "wrong"))
    write.gate_after = last.gate_after = 0
    parent = ControlledSSE(reply_events(protocol, text="Still working."), gate_after=0)
    transport = RecordingTransport([
        tool_response(protocol, call("job", "agent", subagent_type="editor", prompt="Update files.")),
        write, last, parent,
    ])
    loop = asyncio.get_running_loop()
    clock = loop.time
    elapsed = 0
    monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        stream = agent.stream_reply("Edit both files.")
        await asyncio.wait_for(write.blocked.wait(), 2)
        [task_id] = agent.tasks.traces.tasks
        started = agent.tasks.traces.tasks[task_id].started_at
        elapsed += 20
        write.release.set()
        async for event in stream:
            if isinstance(event, PermissionRequested):
                assert event.task and event.task.task_id == task_id
                elapsed += 90
                await asyncio.sleep(0.01)
                assert len(transport.requests) == 2 and not Path("source").exists()
                agent.resolve_permission(event.request_id, "allow_once")
                break
        await asyncio.wait_for(last.blocked.wait(), 2)
        elapsed += 39
        await asyncio.sleep(0.01)
        assert len(transport.requests) == 3 and not last.closed
        elapsed += 1
        await asyncio.wait_for(parent.blocked.wait(), 0.5)
        assert not last.closed and Path("source").read_text() == "saved"
        parent.release.set()
        events = [event async for event in stream]
        [launch] = [e.result for e in events if isinstance(e, ToolFinished)]
        assert launch.details == {"task_id": task_id, "agent_type": "editor", "status": "running"}
        assert events[-1] == TurnFinished("completed", turn_id=1, step=2)
        transport.enqueue(tool_response(protocol, call("join", "agent", action="wait", task_ids=[task_id])),
                          text_response(protocol, "Only the first file changed."))
        async for event in agent.stream_reply("Check the result."):
            if isinstance(event, ToolStarted) and event.call_id == "join":
                last.release.set()
        trace = agent.tasks.traces.tasks[task_id]
        assert (trace.turn_id, trace.call_id, trace.started_at) == (1, "job", started)
        assert [(t.call_id, t.status) for t in trace.tools] == [("save", "success"), ("second", "error")]
        assert trace.usage.steps == trace.usage.requests == 2
        assert trace.usage.output_tokens.value == (40 if protocol == "anthropic" else 10)
        assert not Path("unapproved").exists()
        final = transport.requests[-1]
        assert_tool_pairs(protocol, final, ["job", "join"])
        report = dict(result_pairs(protocol, final))["join"]
        assert report["error_code"] == "step_limit" and "permission_denied" in report["output"]
        assert final.content.count(b"Wrote 5 bytes") == 1


@pytest.mark.parametrize(("protocol", "via_skill"), [("anthropic", False), ("openai", False), ("anthropic", True)])
async def test_escape_interrupts_only_the_wait_and_keeps_early_and_late_reports(protocol: str, via_skill: bool) -> None:
    if via_skill:
        install(Path(".replux/skills/collect.md"), "name: collect\ndescription: Collect reports.\nmode: fork")
    first = ControlledSSE(reply_events(protocol, text="First finding."), gate_after=0)
    second = ControlledSSE(reply_events(protocol, text="Second finding."), gate_after=0)
    transport = start_pair(protocol, first, second, text_response(protocol, "Started."))
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(116, 36)) as pilot, asyncio.timeout(8):
        await submit(app, pilot, "Investigate both.")
        ids = [r["details"]["task_id"] for req in transport.requests for _, r in result_pairs(protocol, req)]
        assert len(ids) == 2
        if via_skill:
            transport.enqueue(tool_response(protocol, skill_call("collect", "collect")))
        transport.enqueue(tool_response(protocol, call("join", "agent", action="wait", task_ids=ids)),
                          text_response(protocol, "First finding received."),
                          text_response(protocol, "Both findings received."))
        app.query_one("#prompt", TextArea).text = "Wait for both."
        await pilot.press("enter")
        first.release.set()
        await first.closing.wait()
        await pilot.pause(0.15)
        assert "Esc to stop waiting · Ctrl+C to cancel" in screen_text(app), screen_text(app)
        await pilot.press("ctrl+t", "escape", "escape")
        await app.workers.wait_for_complete()
        while "First finding received." not in screen_text(app):
            await pilot.pause()
        await app.workers.wait_for_complete()
        assert "Wait interrupted" in screen_text(app)
        assert agent.is_idle and not second.closed and len(transport.requests) == (7 if via_skill else 6)
        assert transport.requests[-1].content.count(b"<task-notification>") == 1
        second.release.set()
        while "Both findings received." not in screen_text(app):
            await pilot.pause()
        await app.workers.wait_for_complete()
        final = transport.requests[-1]
        outer = "collect" if via_skill else "join"
        assert_tool_pairs(protocol, final, ["formats", "options", outer])
        assert dict(result_pairs(protocol, final))[outer]["error_code"] == "wait_interrupted"
        assert final.content.count(b"First finding.") == final.content.count(b"Second finding.") == 1
        assert final.content.count(b"<task-notification>") == 2
        turns = agent.session.read_turns()
        assert [t.user_input for t in turns] == ["Investigate both.", "Wait for both.", None, None]
        assert all(t.reason == "completed" and not t.damaged for t in turns)


async def test_resuming_an_interrupted_slash_fork_keeps_operations_before_the_wait() -> None:
    install(Path(".replux/skills/collect.md"), "name: collect\ndescription: Collect results.\nmode: fork")
    worker = ControlledSSE(reply_events(text="Background evidence."), gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", call("audit", "agent", prompt="Audit.")), worker,
        text_response("anthropic", "Audit started."),
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="acceptEdits")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(116, 42)) as pilot, asyncio.timeout(8):
        await submit(app, pilot, "Start an audit.")
        task_id = dict(result_pairs("anthropic", transport.requests[-1]))["audit"]["details"]["task_id"]
        transport.enqueue(tool_response("anthropic", write_call("note", "progress.txt", "done")),
                          tool_response("anthropic", call("join", "agent", action="wait", task_ids=[task_id])),
                          text_response("anthropic", "Reviewed the audit."), text_response("anthropic", "Note saved."))
        app.query_one("#prompt", TextArea).text = f"/collect {task_id}"
        await pilot.press("enter")
        while "Esc to stop waiting" not in screen_text(app):
            await pilot.pause()
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        assert not worker.closed and Path("progress.txt").read_text() == "done"
        worker.release.set()
        while "Reviewed the audit." not in screen_text(app):
            await pilot.pause()
        await app.workers.wait_for_complete()
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await submit(app, pilot, "What happened before the wait?")
        request = transport.requests[-1]
        assert b"progress.txt" in request.content and b"wait_interrupted" in request.content
        assert request.content.count(b"Background evidence.") == 1
        assert all(not turn.damaged for turn in agent.session.read_turns())
