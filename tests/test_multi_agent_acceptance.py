"""Repair a permission check in a shared workspace, verify it and resume the Conversation."""

import asyncio
from pathlib import Path

import httpx2 as httpx
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp, UserMessage
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages
from tests.test_background_tasks import background
from tests.test_edit_file import edit_call
from tests.test_load_skill_ui import assert_tool_pairs
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


async def test_investigate_repair_handoff_verify_and_resume() -> None:
    Path("rules.py").write_text("def allowed(role):\n    return role == 'editor'\n")
    caller = Path("caller.py")
    caller.write_text("from rules import allowed\n\ndef can_edit(role):\n    return not allowed(role)\n")
    regression = (
        "from caller import can_edit\n"
        "assert not can_edit('guest')\nassert can_edit('editor')\n"
        "with open('runs', 'a') as log:\n    log.write('ok\\n')\n"
        "print('Guest denied')\nprint('Editor allowed')\n"
    )
    goal = "Fix guest edits and verify both roles."
    check = "python3 test_access.py"
    conclusion = "Fixed caller.py. Guest denied and editor allowed. Both checks passed."
    rules = tool_response("anthropic", read_call("inspect-rule", "rules.py"))
    usage = tool_response("anthropic", read_call("inspect-caller", "caller.py"))
    tests = tool_response("anthropic", write_call("save-tests", "test_access.py", regression))
    source = tool_response("anthropic", edit_call("fix", "caller.py", [
        {"old_text": "return not allowed(role)", "new_text": "return allowed(role)"},
    ]), command_call("blocked", check))
    for gate in (rules, usage, tests, source):
        gate.gate_after = 0
    progress = ControlledSSE(reply_events(text="Both edits are in progress."), gate_after=2)

    def investigate(request: httpx.Request) -> ControlledSSE:
        last = request_messages("anthropic", request)[-1]["content"]
        if last == "Inspect rules.":
            return rules
        if last == "Inspect caller.":
            return usage
        ids = [r["details"]["task_id"] for _, r in result_pairs("anthropic", request)]
        return tool_response("anthropic", call("evidence", "agent", action="wait", task_ids=ids))

    def findings(request: httpx.Request) -> ControlledSSE:
        [(_, result)] = result_pairs("anthropic", request)
        if "role == 'editor'" in result["output"]:
            return text_response("anthropic", "rules.py:2 permits editors only.")
        assert "return not allowed(role)" in result["output"]
        return text_response("anthropic", "caller.py:4 inverts the check.")

    def edits(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs("anthropic", request))
        if b"Fork subagent" in request.content:
            assert "caller.py:4" in results["evidence"]["output"]
            return tests
        if not results:
            return tool_response("anthropic", read_call("before", "caller.py"))
        assert "return not allowed(role)" in results["before"]["output"]
        return source

    def report(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs("anthropic", request))
        if "save-tests" in results:
            assert results["save-tests"]["status"] == "success"
            return text_response("anthropic", "Regression added in test_access.py.")
        assert results["fix"]["status"] == "success"
        assert results["blocked"]["details"]["denied_by"] == "background"
        return text_response("anthropic", "Corrected caller.py. Verification needs approval.")

    transport = RecordingTransport([
        tool_response("anthropic", background("rules"), background("caller")),
        investigate, investigate, investigate, findings, findings,
        tool_response("anthropic", call("tests", "agent", prompt="Write test_access.py only."),
                      call("source", "agent", subagent_type="general-purpose", prompt="Fix caller.py only and verify.")),
        edits, edits, edits, progress, report, report,
        tool_response("anthropic", command_call("verify", check, tail_lines=1)),
        text_response("anthropic", conclusion), text_response("anthropic", "The two checks passed."),
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="acceptEdits")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(133, 70)) as pilot, asyncio.timeout(15):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = goal
        await pilot.press("enter")
        await rules.blocked.wait()
        await usage.blocked.wait()
        while "Esc to stop waiting" not in screen_text(app):
            await pilot.pause()
        rules.release.set()
        usage.release.set()
        await tests.blocked.wait()
        await source.blocked.wait()
        while "Esc to background" not in screen_text(app):
            await pilot.pause()
        await pilot.press("escape")
        await progress.blocked.wait()
        launch = dict(result_pairs("anthropic", transport.requests[-1]))
        assert launch["tests"]["details"]["agent_type"] == "Fork"
        assert launch["source"]["details"]["status"] == "running"
        tests.release.set()
        source.release.set()
        while agent.tasks.active:
            await pilot.pause()
        assert caller.read_text().endswith("    return allowed(role)\n")
        assert Path("test_access.py").read_text() == regression and not Path("runs").exists()
        assert not progress.closed and all(b"<task-notification>" not in r.content for r in transport.requests)
        progress.release.set()
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        assert check in screen_text(app) and not Path("runs").exists()
        takeover = transport.requests[-1]
        assert takeover.content.count(b"<task-notification>") == 2
        for fact in (b"rules.py:2", b"caller.py:4", b"Corrected caller.py.", b"Regression added", b"permission_denied"):
            assert takeover.content.count(fact) == 1
        assert b"return not allowed(role)" not in takeover.content
        await pilot.press("1")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert conclusion in screen_text(app) and Path("runs").read_text() == "ok\n"
        assert len(app.query(UserMessage)) == 1
        verification = dict(result_pairs("anthropic", transport.requests[-1]))["verify"]
        assert verification["details"]["exit_code"] == 0 and "Editor allowed" in verification["output"]
        log = Path(verification["details"]["log_path"])
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        assert conclusion in screen_text(app) and screen_text(app).count("Task notification") == 2
        assert log.read_text() == "Guest denied\nEditor allowed\n"
        await pilot.press("ctrl+t")
        assert "No tasks yet" in screen_text(app) and agent.tasks.traces.overall.requests == 0
        await pilot.press("escape")
        await submit(app, pilot, "What changed and which checks ran?")
        restored = transport.requests[-1]
        assert_tool_pairs("anthropic", restored, ["rules", "caller", "evidence", "tests", "source", "verify"])
        for item in (goal, conclusion, str(log), "rules.py:2", "caller.py:4", "Regression added", "Corrected caller.py."):
            assert item.encode() in restored.content
        assert restored.content.count(b"<task-notification>") == 2 and Path("runs").read_text() == "ok\n"
