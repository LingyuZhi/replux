"""Interview rounds using the unmodified mattpocock/skills packages."""

import asyncio
import json
from pathlib import Path
import shutil

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config
from tests.test_load_skill_ui import assert_tool_pairs, skill_call
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_sessions_ui import submit
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


# mattpocock/skills @ 5863806dd4e15c63174bee4e7515a4256792ecfa, skills/productivity.
UPSTREAM = Path(__file__).parent / "fixtures" / "upstream_skills"
AUDIENCE = {
    "question": "Who uses the export screen?",
    "options": [
        {"label": "Administrators", "description": "Only site owners."},
        {"label": "Analysts", "description": "All report users."},
    ],
}
DEFAULT = {
    "question": "Keep TSV for analysts because the importer requires it?",
    "options": [{"label": "Keep TSV", "description": "Preserve compatibility."}],
}


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("first", ["evidence", "answer"])
async def test_grill_me_loads_grilling_and_preserves_the_draft_and_pending_choice(protocol: str, first: str) -> None:
    for name in ("grill-me", "grilling"):
        shutil.copytree(UPSTREAM / name, Path.home() / ".agents/skills" / name)
    Path("consumer.py").write_text('assert fmt == "tsv"')
    lookup = ControlledSSE(batch_events(protocol, (read_call("read", "consumer.py"),)), gate_after=0)
    ask = call("audience", "request_user_input", questions=[AUDIENCE])
    first_round = ControlledSSE(batch_events(protocol, (ask,)), gate_after=0)
    transport = RecordingTransport([
        tool_response(protocol, skill_call("automatic", "grill-me")), text_response(protocol, "Manual only."),
        tool_response(protocol, skill_call("load", "grilling")),
        tool_response(protocol, call("list", "find_files", pattern="*.py"),
                      call("fact", "agent", subagent_type="Explore", prompt="What format does the importer accept?")),
        lookup, first_round, text_response(protocol, "consumer.py:1 requires TSV."),
        tool_response(protocol, call("default", "request_user_input", questions=[DEFAULT])),
        tool_response(protocol, write_call("write", "settings", "tsv")),
        text_response(protocol, "Analysts keep TSV. No settings changed."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="default")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(128, 58)) as pilot, asyncio.timeout(10):
        await submit(app, pilot, "Interview me.")
        initial, denied = transport.requests
        assert b"grill-me" not in initial.content
        assert dict(result_pairs(protocol, denied))["automatic"]["error_code"] == "skill_denied"

        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/grill-me Design export settings."
        await pilot.press("enter")
        await lookup.blocked.wait()
        await first_round.blocked.wait()
        await pilot.press(*"draft", "left")
        caret = prompt.cursor_location
        first_round.release.set()
        while "Tab to answer" not in screen_text(app):
            await pilot.pause()
        assert prompt.has_focus
        await pilot.press("tab", "down", "tab", *"reports")
        assert "Who uses the export screen?" in screen_text(app)
        if first == "evidence":
            lookup.release.set()
            while "consumer.py:1 requires TSV." not in screen_text(app):
                await pilot.pause()
            screen = screen_text(app)
            assert "Who uses the export screen?" in screen and "reports" in screen
            assert "Keep TSV for analysts" not in screen and len(transport.requests) == 7
            await pilot.press("enter")
        else:
            await pilot.press("enter")
            while "Note: reports" not in screen_text(app):
                await pilot.pause()
            assert prompt.has_focus and prompt.text == "draft" and prompt.cursor_location == caret
            assert "Keep TSV for analysts" not in screen_text(app) and len(transport.requests) == 6
            lookup.release.set()
        while "Tab to answer" not in screen_text(app):
            await pilot.pause()
        await pilot.press("tab")
        assert "Keep TSV for analysts" in screen_text(app)
        await pilot.press("enter")
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        assert not Path("settings").exists()
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Analysts keep TSV." in screen_text(app)
        assert prompt.text == "draft" and prompt.cursor_location == caret and prompt.has_focus
        assert not Path("settings").exists()

    _, _, manual, dispatch, child, asking, read, decision, answered, final = transport.requests
    assert b'Call the Skill tool with' in manual.content and b'Work the tree' not in manual.content
    assert b'Work the tree' in dispatch.content and b'Work the tree' in asking.content
    assert b'Work the tree' not in child.content and b'consumer.py:1 requires TSV.' not in asking.content
    assert {tool["name"] for tool in json.loads(child.content)["tools"]} == {
        "read_file", "find_files", "search_content", "run_command", "compact_context",
    }
    assert 'assert fmt == "tsv"' in dict(result_pairs(protocol, read))["read"]["output"]
    assert_tool_pairs(protocol, decision, ["automatic", "load", "list", "fact", "audience"])
    results = dict(result_pairs(protocol, decision))
    assert "consumer.py:1 requires TSV." in results["fact"]["output"]
    assert results["audience"]["details"]["data"]["answers"] == [
        {"question": AUDIENCE["question"], "answer": "Analysts", "note": "reports"},
    ]
    assert dict(result_pairs(protocol, answered))["default"]["details"]["data"]["answers"][0]["answer"] == "Keep TSV"
    assert dict(result_pairs(protocol, final))["write"]["error_code"] == "permission_denied"
    assert b"draft" not in final.content


async def test_a_read_needing_confirmation_waits_for_the_question_panel() -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(defaults.txt)]\n")
    Path("defaults.txt").write_text("private contents")
    read = ControlledSSE(batch_events("anthropic", (read_call("read", "defaults.txt"),)), gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", call("fact", "agent", subagent_type="Explore", prompt="What format is in defaults.txt?")),
        read, tool_response("anthropic", call("ask", "request_user_input", questions=[AUDIENCE])),
        text_response("anthropic", "Read denied."), text_response("anthropic", "Unknown format."),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 42)) as pilot, asyncio.timeout(8):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Design the export screen."
        await pilot.press("enter")
        while "Who uses the export screen?" not in screen_text(app):
            await pilot.pause()
        read.release.set()
        await read.closing.wait()
        await pilot.pause()
        assert "Allow once" not in screen_text(app)
        await pilot.press("down", "enter")
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        assert "Task: Explore" in screen_text(app) and "Goal: What format is in defaults.txt?" in screen_text(app)
        assert "Target: defaults.txt" in screen_text(app)
        assert "Enter submit" not in screen_text(app)
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert prompt.has_focus and "Unknown format." in screen_text(app)
    assert dict(result_pairs("anthropic", transport.requests[-2]))["read"]["error_code"] == "permission_denied"
    assert b"private contents" not in transport.requests[-1].content
