"""Forked Skills through slash commands, native model requests and the shared workspace."""

import asyncio
import json
from pathlib import Path

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.config import load_config
from replux.tui import RepluxApp
from tests.support import RecordingTransport, provider_config, request_messages
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_discovery import config_file, server
from tests.test_mcp_tool_calls import load
from tests.test_mcp_ui import wait_for_approval
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install, workspace as workspace
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_slash_fork_starts_with_project_and_task_and_returns_its_reply(workspace: Path, protocol: str) -> None:
    (workspace / "AGENTS.md").write_text("Project convention.")
    install(workspace / ".agents/skills/inspect/SKILL.md",
            "name: inspect\ndescription: Inspect files.\ncontext: fork", "Investigate <$ARGUMENTS>.")
    transport = RecordingTransport([
        text_response(protocol, "Prior reply."), text_response(protocol, "Inspection complete."),
        text_response(protocol, "Follow-up."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 42)) as pilot:
        await submit(app, pilot, "Prior question.")
        task = "/inspect   first\n  second  "
        await submit(app, pilot, task)
        assert "Inspection complete." in screen_text(app)
        await submit(app, pilot, "/session")
        assert "Current" in screen_text(app) and "Prior question." in screen_text(app)
        assert len(agent.session.list_sessions()) == 1
        await pilot.press("escape")
        assert agent.session.read_turns()[-1].reply == "Inspection complete."
        await submit(app, pilot, "What did you find?")
    _, child, after = transport.requests
    messages = request_messages(protocol, child)
    assert f"Working directory: {Path.cwd()}" in messages[0]["content"]
    assert messages[1]["content"] == "Project convention."
    assert any("Investigate <  first\n  second  >." in m["content"] for m in messages)
    assert messages[-1]["content"] == task
    assert b"Prior" not in child.content
    assert b"Prior question." in after.content and b"Prior reply." in after.content
    assert b"Inspection complete." in after.content and b"Investigate <" not in after.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("manual", [True, False])
async def test_fork_uses_real_approvals_and_returns_only_conclusion_and_operations(
    workspace: Path, protocol: str, manual: bool,
) -> None:
    install(workspace / ".replux/skills/save.md",
            "name: save\ndescription: Save notes.\nmode: fork\nhistory: none", "Private procedure.")
    Path("source").write_text("Private intermediate evidence.")
    Path("keep").write_text("Original.")
    task = "/save notes" if manual else "Save the notes."
    transport = RecordingTransport([
        text_response(protocol, "Previous reply."),
        *([] if manual else [tool_response(protocol, skill_call("delegate", "save", arguments="notes"))]),
        tool_response(protocol, read_call("inspect", "source")),
        tool_response(protocol, write_call("denied", "keep", "replaced")),
        tool_response(protocol, write_call("save", "notes", "done")),
        text_response(protocol, "Saved one document."),
        *([] if manual else [text_response(protocol, "Reported.")]),
        text_response(protocol, "Follow-up."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="default")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(120, 48)) as pilot:
        await submit(app, pilot, "Earlier question.")
        app.query_one("#prompt", TextArea).text = task
        await pilot.press("enter")
        for path, decision in (("keep", "escape"), ("notes", "1")):
            panel = await wait_for_approval(app, pilot)
            assert "write_file" in panel and f"Target: {path}" in panel
            assert Path("keep").read_text() == "Original." and not Path("notes").exists()
            await pilot.press(decision)
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        assert Path("keep").read_text() == "Original." and Path("notes").read_text() == "done"
        assert ("Saved one document." if manual else "Reported.") in screen_text(app)
        await submit(app, pilot, "Which files changed?")
    child = transport.requests[1 if manual else 2:-1 if manual else -2]
    assert len(child) == 4
    for request in child:
        assert b"Private procedure." in request.content and b"Previous reply." not in request.content
        assert {"role": "user", "content": task} in request_messages(protocol, request)
        assert any("Task arguments:\nnotes" in m["content"] for m in request_messages(protocol, request))
    assert b"Private intermediate evidence." in child[-1].content
    assert dict(result_pairs(protocol, child[-1]))["denied"]["error_code"] == "permission_denied"
    if not manual:
        [(key, result)] = result_pairs(protocol, transport.requests[-2])
        assert key == "delegate" and result["status"] == "success" and "Saved one document." in result["output"]
    for request in transport.requests[-1 if manual else -2:]:
        assert b"Previous reply." in request.content and b"Saved one document." in request.content
        assert b"Wrote 4 bytes" in request.content and b"permission_denied" in request.content
        assert b"Private procedure." not in request.content and b"Private intermediate evidence." not in request.content
    assert len(agent.session.list_sessions()) == 1
    assert [turn.reason for turn in agent.session.read_turns()] == ["completed"] * 3


async def test_fork_only_exposes_its_mcp_selection_inside_the_child(workspace: Path, tmp_path: Path) -> None:
    install(workspace / ".replux/skills/docs.md",
            "name: docs\ndescription: Look up references.\nmode: fork")
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(tmp_path / "docs", "pages")}))
    transport = RecordingTransport([
        tool_response("anthropic", load("parent", "docs/browse")),
        tool_response("anthropic", skill_call("inspect", "docs")),
        tool_response("anthropic", load("child", "docs/lookup")),
        text_response("anthropic", "Evidence."), text_response("anthropic", "Report."),
    ])
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Check references.")
    _, parent, child, loaded, resumed = [
        {t["name"] for t in json.loads(request.content)["tools"]} for request in transport.requests
    ]
    assert "mcp__docs__browse" in parent and child == parent
    assert "mcp__docs__lookup" in loaded and resumed == parent
