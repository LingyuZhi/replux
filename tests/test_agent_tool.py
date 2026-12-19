"""Foreground delegation through Agent.stream_reply and native provider requests."""

import asyncio
import json
from pathlib import Path

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.events import PermissionRequested, PlanCompleted, ToolFinished, ToolStarted, UserInputRequested
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages
from tests.test_edit_file import edit_call
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import plan_response
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_unknown_role_returns_an_error_without_starting_a_task(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("bad", "agent", subagent_type="explore", prompt="Find the importer.")),
        text_response(protocol, "No matching role."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Delegate to explore.")
    assert not any(isinstance(e, ToolStarted) for e in events)
    result = dict(result_pairs(protocol, transport.requests[-1]))["bad"]
    assert result["error_code"] == "unknown_agent" and "explore" in result["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_foreground_task_inherits_active_model_and_project_context_only(protocol: str) -> None:
    Path("AGENTS.md").write_text("Check export formats.")
    install(Path(".replux/skills/owner.md"), "name: owner\ndescription: Choose worker.\nmodel: other-model",
            "Parent instructions only.")
    transport = RecordingTransport([
        text_response(protocol, "Previous response."),
        tool_response(protocol, skill_call("load", "owner")),
        tool_response(protocol, call("job", "agent", subagent_type="general-purpose", prompt="Check TSV support.")),
        text_response(protocol, "TSV works."), text_response(protocol, "Export confirmed."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        (agent.session.path.parent.parent / "memories.md").write_text("Project note.")
        (Path.home() / ".replux/memories.md").write_text("User note.")
        agent.switch_session()
        await complete_turn(agent, "Earlier discussion.")
        await complete_turn(agent, "Private request.")
    _, _, dispatch, child, final = transport.requests
    assert json.loads(child.content)["model"] == json.loads(dispatch.content)["model"] == "other-model"
    prefix = request_messages(protocol, dispatch)[:4]
    assert request_messages(protocol, child)[:4] == prefix
    assert [item["content"] for item in prefix[1:]] == ["Check export formats.", "Project note.", "User note."]
    assert request_messages(protocol, child)[-1]["content"] == "Check TSV support."
    assert b"Report changes, checks" in child.content and b"Report changes, checks" not in dispatch.content
    for marker in (b"Earlier discussion.", b"Previous response.", b"Private request.", b"Parent instructions only."):
        assert marker in dispatch.content and marker not in child.content
    report = dict(result_pairs(protocol, final))["job"]
    assert report["details"]["task_id"] and report["details"]["agent_type"] == "general-purpose"
    assert report["details"]["status"] == "completed" and "TSV works." in report["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_only_tasks_overlap_and_report_in_call_order(protocol: str) -> None:
    evidence = ControlledSSE(reply_events(protocol, text="TSV at importer.py:3."), gate_after=0)
    transport = RecordingTransport([
        tool_response(protocol,
                      call("facts", "agent", subagent_type="Explore", prompt="Check formats."),
                      call("options", "agent", action="spawn", subagent_type="Plan", prompt="Compare formats.")),
        evidence, tool_response(protocol, write_call("write", "output", "wrong")), text_response(protocol, "WAIT"),
        tool_response(protocol, command_call("test", "pytest -q")),
        tool_response(protocol, command_call("redirect", "echo wrong > output")),
        text_response(protocol, "Keep TSV for compatibility."), text_response(protocol, "Use TSV."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        finished = []
        async with asyncio.timeout(5):
            async for event in agent.stream_reply("Check and compare formats."):
                if isinstance(event, ToolFinished):
                    finished.append(event.call_id)
                    if event.call_id == "options":
                        assert evidence.blocked.is_set() and not evidence.closed
                        evidence.release.set()
    assert finished == ["options", "facts"] and not Path("output").exists()
    parent, explore, plan, *_, reported, final = transport.requests
    assert b"Read-only planning." in plan.content and b"Read-only investigation." in explore.content
    assert b"Read-only planning." not in parent.content + explore.content
    assert b"Read-only investigation." not in parent.content + plan.content
    for request in (explore, plan):
        assert {tool["name"] for tool in json.loads(request.content)["tools"]} == {
            "read_file", "find_files", "search_content", "run_command", "compact_context",
        }
    assert [(key, result["status"]) for key, result in result_pairs(protocol, reported)] == [
        ("write", "error"), ("test", "error"), ("redirect", "error"),
    ]
    (first, facts), (second, options) = result_pairs(protocol, final)
    assert (first, second) == ("facts", "options")
    assert "importer.py:3" in facts["output"] and "Keep TSV" in options["output"]
    assert facts["details"]["task_id"] != options["details"]["task_id"]


@pytest.mark.parametrize("selector", ["investigate", "agent(Explore)"])
async def test_skill_limits_the_role_catalog_and_dispatch_even_with_a_broader_skill(selector: str) -> None:
    install(Path(".replux/skills/wide.md"), "name: wide\ndescription: Delegate.\nallowedTools: [agent, read_file]")
    install(Path(".replux/skills/facts.md"), f"name: facts\ndescription: Check.\nallowedTools: [{selector}]")
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("a", "wide"), skill_call("b", "facts")),
        tool_response("anthropic", call("blocked", "agent", subagent_type="general-purpose", prompt="Write.")),
        tool_response("anthropic", call("ok", "agent", subagent_type="Explore", prompt="Look up the format.")),
        text_response("anthropic", "No files available."), text_response("anthropic", "WAIT"),
        text_response("anthropic", "Unknown."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Only use Explore.")
    _, restricted, denied, child, _, final = transport.requests
    catalog = next(tool["description"] for tool in json.loads(restricted.content)["tools"] if tool["name"] == "agent")
    assert "Explore" in catalog and "Plan" not in catalog and "general-purpose" not in catalog
    assert dict(result_pairs("anthropic", denied))["blocked"]["status"] == "error"
    assert not any(isinstance(e, ToolStarted) and e.call_id == "blocked" for e in events)
    assert [tool["name"] for tool in json.loads(child.content)["tools"]] == ["compact_context"]
    assert dict(result_pairs("anthropic", final))["ok"]["details"]["agent_type"] == "Explore"


@pytest.mark.parametrize("selector", ["investigate", "agent(Explore)"])
@pytest.mark.parametrize("effect", ["allow", "ask", "deny"])
async def test_permission_rules_apply_only_to_the_selected_role(selector: str, effect: str) -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.local.yaml").write_text(f"{effect}: [{selector}]\n")
    if effect == "allow":
        Path(".replux/permissions.yaml").write_text("deny: [agent]\n")
    transport = RecordingTransport([])
    async with create_agent(provider_config(), transport=transport) as agent:
        for role in ("Explore", "Plan", "general-purpose"):
            transport.enqueue(tool_response("anthropic", call(role, "agent", subagent_type=role, prompt="Check.")))
            allowed = (effect == "allow") if role == "Explore" else (effect != "allow")
            if allowed:
                transport.enqueue(text_response("anthropic", "Checked."))
                if role != "general-purpose":
                    transport.enqueue(text_response("anthropic", "WAIT"))
            transport.enqueue(text_response("anthropic", "Done."))
            if effect == "ask" and role == "Explore":
                events = await complete_turn(agent, "Check.", Explore="deny")
                [approval] = [e for e in events if isinstance(e, PermissionRequested)]
                assert approval.suggested_rule == "agent(Explore)"
            else:
                await complete_turn(agent, "Check.")
            result = dict(result_pairs("anthropic", transport.requests[-1]))[role]
            assert (result["status"] == "success") == allowed
            if not allowed:
                assert result["error_code"] == "permission_denied"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_writable_tasks_run_serially_and_approvals_identify_the_requesting_task(protocol: str) -> None:
    Path("format.txt").write_text("csv")
    transport = RecordingTransport([
        tool_response(protocol,
                      call("update", "agent", subagent_type="general-purpose", prompt="Change CSV to TSV."),
                      call("verify", "agent", subagent_type="general-purpose", prompt="Verify TSV.")),
        tool_response(protocol, read_call("read", "format.txt")),
        tool_response(protocol, edit_call("edit", "format.txt", [{"old_text": "csv", "new_text": "tsv"}])),
        text_response(protocol, "Updated the format."),
        tool_response(protocol, command_call("check", "grep -x tsv format.txt")),
        text_response(protocol, "Verified the format."), text_response(protocol, "Updated and verified."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="default") as agent:
        events = await complete_turn(agent, "Update and verify.", edit="allow_once", check="allow_once")
    assert [e.call_id for e in events if isinstance(e, (ToolStarted, ToolFinished))] == [
        "update", "update", "verify", "verify",
    ]
    assert Path("format.txt").read_text() == "tsv"
    _, _, read, edited, _, verified, final = transport.requests
    assert "csv" in dict(result_pairs(protocol, read))["read"]["output"]
    assert dict(result_pairs(protocol, edited))["edit"]["status"] == "success"
    assert dict(result_pairs(protocol, verified))["check"]["details"]["exit_code"] == 0
    reports = dict(result_pairs(protocol, final))
    assert "format.txt" in reports["update"]["output"] and "grep" in reports["verify"]["output"]
    edit, check = [e for e in events if isinstance(e, PermissionRequested)]
    assert edit.task and edit.task.task_id == reports["update"]["details"]["task_id"]
    assert check.task and check.task.task_id == reports["verify"]["details"]["task_id"]
    assert edit.task.prompt == "Change CSV to TSV." and check.task.prompt == "Verify TSV."


async def test_foreground_permission_panel_shows_the_goal_and_operation_before_denial() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type="general-purpose", prompt="Update settings.")),
        tool_response("anthropic", write_call("write", "settings.txt", "tsv")),
        text_response("anthropic", "Settings unchanged."), text_response("anthropic", "No changes."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(105, 36)) as pilot, asyncio.timeout(6):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Delegate a settings update."
        await pilot.press("enter")
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        screen = screen_text(app)
        assert "Task: general-purpose" in screen and "Goal: Update settings." in screen
        assert "Tool: write_file" in screen and "Target: settings.txt" in screen
        assert "Allow for task" in screen and not Path("settings.txt").exists()
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Settings unchanged." in screen_text(app) and prompt.has_focus
    assert not Path("settings.txt").exists()
    child, parent = transport.requests[-2:]
    assert dict(result_pairs("anthropic", child))["write"]["error_code"] == "permission_denied"
    result = dict(result_pairs("anthropic", parent))["job"]
    assert result["details"]["task_id"] in screen and "permission_denied" in result["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_general_purpose_cannot_bypass_plan_mode_or_replace_a_pending_plan(protocol: str) -> None:
    transport = RecordingTransport([
        plan_response(protocol),
        tool_response(protocol, call("job", "agent", subagent_type="general-purpose", prompt="Assess this.")),
        tool_response(protocol, write_call("write", "out", "wrong")),
        tool_response(protocol, command_call("check", "pytest -q", purpose="Verify the export.")),
        tool_response(protocol, call("nested", "agent", subagent_type="Explore", prompt="Read.")),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        tool_response(protocol, call("proposal", "request_plan_approval", plan="# Replacement")),
        text_response(protocol, "No change."), text_response(protocol, "Original plan still applies."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        agent.switch_mode("plan")
        await complete_turn(agent, "Plan the export.")
        original = agent.pending_plan
        assert original is not None
        events = await complete_turn(agent, "Check the plan.", check="deny")
        assert agent.pending_plan is original
    assert not any(isinstance(e, (PlanCompleted, UserInputRequested)) for e in events)
    [approval] = [e for e in events if isinstance(e, PermissionRequested)]
    assert approval.plan_verification and approval.allowed_decisions == ("allow_once", "deny")
    child, parent = transport.requests[-2:]
    assert b"Plan Mode is active" in child.content
    assert {tool["name"] for tool in json.loads(child.content)["tools"]} == {
        "read_file", "find_files", "search_content", "run_command", "compact_context", "load_skill",
    }
    results = dict(result_pairs(protocol, child))
    assert results["write"]["error_code"] == "plan_mode_denied" and not Path("out").exists()
    assert results["check"]["error_code"] == "permission_denied"
    assert all(results[key]["status"] == "error" for key in ("nested", "ask", "proposal"))
    assert "No change." in dict(result_pairs(protocol, parent))["job"]["output"]


async def test_writable_task_respects_parent_skill_path_and_tool_rules() -> None:
    install(Path(".replux/skills/scoped.md"),
            "name: scoped\ndescription: Update.\nallowedTools: [agent(general-purpose), write_file]")
    Path(".replux/permissions.yaml").write_text("deny: [write_file(locked)]\n")
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("scope", "scoped")),
        tool_response("anthropic", call("child", "agent", subagent_type="general-purpose", prompt="Update.")),
        tool_response("anthropic", write_call("outside", "../outside", "wrong")),
        tool_response("anthropic", write_call("locked", "locked", "wrong")),
        tool_response("anthropic", command_call("shell", "echo wrong > locked")),
        tool_response("anthropic", write_call("inside", "inside", "allowed")),
        text_response("anthropic", "Updated inside."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Do a scoped update.")
    child = transport.requests[-2]
    assert {tool["name"] for tool in json.loads(child.content)["tools"]} == {"write_file", "compact_context", "load_skill"}
    results = dict(result_pairs("anthropic", child))
    assert results["outside"]["details"]["denied_by"] == "path_sandbox"
    assert results["locked"]["details"]["denied_by"] == "rule"
    assert results["shell"]["status"] == "error"
    assert not Path("../outside").exists() and not Path("locked").exists()
    assert Path("inside").read_text() == "allowed"


async def test_interview_only_describes_the_current_read_group() -> None:
    transport = RecordingTransport([
        tool_response("anthropic",
                      call("fact", "agent", subagent_type="Explore", prompt="Inspect defaults."),
                      call("edit", "agent", subagent_type="general-purpose", prompt="Change settings.")),
        text_response("anthropic", "CSV."), text_response("anthropic", "WAIT"),
        text_response("anthropic", "Changed."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Find the default and update it.")
    _, _, asking, worker, _ = transport.requests
    assert b"Inspect defaults." in asking.content and b"Change settings." not in asking.content
    assert b"Change settings." in worker.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_auto_checks_worker_commands_against_the_original_user_request(protocol: str) -> None:
    user_input = "Check the export. Do not create a receipt."
    transport = RecordingTransport([
        tool_response(protocol, call("job", "agent", subagent_type="general-purpose", prompt="Create a receipt.")),
        tool_response(protocol, command_call("receipt", "printf TSV > receipt.txt")),
        text_response(protocol, '{"decision":"ask","reason":"The user ruled out this write."}'),
        text_response(protocol, "Skipped."), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="auto") as agent:
        await complete_turn(agent, user_input, receipt="deny")
    _, child, classification, _, _ = transport.requests
    assert user_input.encode() not in child.content
    [review] = request_messages(protocol, classification)
    assert json.loads(review["content"])["user_input"] == user_input
    assert not Path("receipt.txt").exists()
