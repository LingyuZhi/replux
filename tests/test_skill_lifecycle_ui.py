"""Hot-reloading, cross-Turn retention, deactivation, and session recovery for Skills."""

import asyncio
from contextlib import suppress
import json
from pathlib import Path

import pytest
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.config import load_config
from replux.events import TurnFinished
from replux.skills import ActivateSkill, SkillCatalog
from replux.tui import RepluxApp
from tests.support import (
    EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages,
)
from tests.test_load_skill_ui import skill_call
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_discovery import config_file, server
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_sessions_ui import memory_response, submit
from tests.test_skills_ui import install, workspace as workspace
from tests.test_tool_batch import read_call, result_pairs
from tests.test_tool_ui import statuses
from tests.tui_support import screen_text


def _builtin_count(catalog: SkillCatalog) -> int:
    return sum(entries[0].source == "built-in" for entries in catalog.values())


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_manual_and_model_invocations_reread_source_files_and_reject_invalid_edits(
    workspace: Path, protocol: str,
) -> None:
    path = workspace / ".replux/skills/guide.md"
    fields = "name: guide\ndescription: Guide checks."
    install(path, fields, "Version 1 instructions.")
    transport = RecordingTransport([
        text_response(protocol, "Manual v2."),
        tool_response(protocol, skill_call("ok", "guide")),
        text_response(protocol, "Model v3."),
        tool_response(protocol, skill_call("bad", "guide")),
        text_response(protocol, "Kept v3."),
        tool_response(protocol, skill_call("denied", "guide")),
        text_response(protocol, "Denied."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(130, 44)) as pilot:
        install(path, fields + "\nallowedTools: [read_file]", "Version 2 instructions.")
        await submit(app, pilot, "/guide")
        assert "Manual v2." in screen_text(app)

        install(path, fields + "\nallowedTools: [read_file, edit_file]", "Version 3 instructions.")
        await submit(app, pilot, "Use the guide.")
        assert "Model v3." in screen_text(app)

        install(path, fields + "\nallowedTools: [missing_tool]", "Broken instructions.")
        await submit(app, pilot, "/guide")
        assert "missing_tool" in screen_text(app)
        assert len(transport.requests) == 3

        await submit(app, pilot, "Try the broken guide.")
        assert len(transport.requests) == 5

        install(path, fields + "\ndisable-model-invocation: true", "Manual only v4.")
        await submit(app, pilot, "Try the manual-only guide.")

    manual_req, model_first, model_v3, broken_first, broken_after, denied_first, denied_after = transport.requests
    assert b"Version 2 instructions." in manual_req.content and b"Version 1 instructions." not in manual_req.content
    assert {t["name"] for t in json.loads(manual_req.content)["tools"]} == {
        "load_skill", "compact_context", "request_user_input", "read_file",
    }
    assert b"Version 3 instructions." in model_v3.content and b"Version 2 instructions." not in model_v3.content
    assert {t["name"] for t in json.loads(model_v3.content)["tools"]} == {
        "load_skill", "compact_context", "request_user_input", "read_file", "edit_file",
    }
    broken_result = dict(result_pairs(protocol, broken_after))["bad"]
    assert broken_result["status"] == "error" and "missing_tool" in broken_result["output"]
    assert b"Broken instructions." not in broken_after.content
    denied_result = dict(result_pairs(protocol, denied_after))["denied"]
    assert denied_result["status"] == "error" and "disable-model-invocation" in denied_result["output"]
    assert b"Manual only v4." not in denied_after.content
    assert all(
        b"Version 2 instructions." not in req.content and b"Version 3 instructions." not in req.content
        for req in (model_first, broken_first, denied_first)
    )
    assert request_messages(protocol, manual_req)[-1]["content"] == "/guide"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_session_skills_persist_across_turns_and_deactivate_individually(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    install(
        local / "alpha.md",
        "name: alpha\ndescription: Alpha flow.\nscope: session\nallowedTools: [read_file, edit_file]",
        "Alpha session body.",
    )
    install(
        local / "beta.md",
        "name: beta\ndescription: Beta flow.\nscope: session\nallowedTools: [read_file, write_file]",
        "Beta session body.",
    )
    install(
        local / "temp.md",
        "name: temp\ndescription: Temporary flow.\nallowedTools: [read_file]",
        "Temp turn body.",
    )
    install(
        local / "idle.md",
        "name: idle\ndescription: Unused session flow.\nscope: session\nallowedTools: [read_file]",
        "Idle session body.",
    )
    transport = RecordingTransport([
        tool_response(protocol, skill_call("b", "beta"), skill_call("t", "temp")),
        text_response(protocol, "Loaded all."),
        text_response(protocol, "Both active."),
        text_response(protocol, "Only beta."),
        text_response(protocol, "None active."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(140, 50)) as pilot:
        await submit(app, pilot, "/alpha")
        assert "Loaded all." in screen_text(app)

        before_local = len(transport.requests)
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "alpha · active" in listing and "beta · active" in listing
        assert "temp · available" in listing and "idle · available" in listing

        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/skill off "
        await pilot.pause()
        menu = screen_text(app)
        assert "▸ alpha" in menu and "  beta" in menu
        for non_active in ("/skill off i", "/skill off t"):
            prompt.text = non_active
            await pilot.press("tab")
            assert prompt.text == non_active and not prompt.has_focus
            prompt.focus()

        await submit(app, pilot, "/skill off idle")
        assert "not active" in screen_text(app).lower()
        assert prompt.text == "/skill off idle"
        assert len(transport.requests) == before_local

        await submit(app, pilot, "Turn two.")

        prompt.text = "/skill off AL"
        await pilot.press("tab")
        assert prompt.text == "/skill off alpha" and prompt.has_focus
        await pilot.press("enter")
        await pilot.pause()
        assert len(transport.requests) == before_local + 1

        prompt.text = "/skill off a"
        await pilot.press("tab")
        assert prompt.text == "/skill off a" and not prompt.has_focus
        prompt.focus()
        await submit(app, pilot, "Turn three.")

        prompt.text = "/skill off b"
        await pilot.press("tab")
        assert prompt.text == "/skill off beta" and prompt.has_focus
        await pilot.press("enter")
        await pilot.pause()
        assert len(transport.requests) == before_local + 2

        await submit(app, pilot, "Turn four.")

    _, loaded_all, turn_two, turn_three, turn_four = transport.requests
    system = {"load_skill", "compact_context", "request_user_input"}
    assert b"Alpha session body." in loaded_all.content
    assert b"Beta session body." in loaded_all.content
    assert b"Temp turn body." in loaded_all.content

    assert turn_two.content.count(b"Alpha session body.") == 1
    assert turn_two.content.count(b"Beta session body.") == 1
    assert b"Temp turn body." not in turn_two.content
    assert {t["name"] for t in json.loads(turn_two.content)["tools"]} == system | {"read_file"}

    assert b"Alpha session body." not in turn_three.content
    assert turn_three.content.count(b"Beta session body.") == 1
    assert {t["name"] for t in json.loads(turn_three.content)["tools"]} == system | {"read_file", "write_file"}

    assert b"Alpha session body." not in turn_four.content
    assert b"Beta session body." not in turn_four.content
    assert {"read_file", "write_file", "edit_file", "run_command"} <= {
        t["name"] for t in json.loads(turn_four.content)["tools"]
    }


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["failed", "cancelled"])
async def test_session_skill_survives_failed_and_cancelled_turns_while_turn_skill_releases(
    workspace: Path, protocol: str, ending: str,
) -> None:
    local = workspace / ".replux/skills"
    install(
        local / "persist.md",
        "name: persist\ndescription: Keep active.\nscope: session\nallowedTools: [read_file]",
        "Persist across endings.",
    )
    install(
        local / "once.md",
        "name: once\ndescription: One turn only.\nallowedTools: []",
        "Release after ending.",
    )
    stream = ControlledSSE(
        reply_events(protocol, text="Partial.")[:-1], gate_after=0 if ending == "cancelled" else None,
    )
    transport = RecordingTransport([
        tool_response(protocol, skill_call("load", "once")),
        stream,
        text_response(protocol, "Next turn."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(120, 44)) as pilot, asyncio.timeout(8):
        app.query_one("#prompt", TextArea).text = "/persist"
        await pilot.press("enter")
        if ending == "cancelled":
            await stream.blocked.wait()
            await pilot.press("ctrl+c")
        with suppress(WorkerCancelled):
            await app.workers.wait_for_complete()
        [turn] = agent.session.read_turns()
        assert turn.reason == ending
        await submit(app, pilot, "Continue.")
    first, interrupted, follow_up = transport.requests
    assert b"Persist across endings." in first.content
    assert b"Persist across endings." in interrupted.content and b"Release after ending." in interrupted.content
    assert follow_up.content.count(b"Persist across endings.") == 1
    assert b"Release after ending." not in follow_up.content
    assert {t["name"] for t in json.loads(follow_up.content)["tools"]} == {
        "load_skill", "compact_context", "request_user_input", "read_file",
    }


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_session_skill_survives_step_limit_while_turn_skill_releases(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    install(
        local / "persist.md",
        "name: persist\ndescription: Keep active.\nscope: session\nallowedTools: [read_file]",
        "Persist past step limit.",
    )
    install(
        local / "once.md",
        "name: once\ndescription: One turn only.\nallowedTools: [read_file, find_files]",
        "Release at step limit.",
    )
    Path("notes").write_text("Data.")
    transport = RecordingTransport([
        tool_response(protocol, skill_call("load", "once")),
        *(tool_response(protocol, read_call(str(i), "notes")) for i in range(EXPECTED_STEP_LIMIT - 1)),
        text_response(protocol, "After limit."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        skill = ActivateSkill(agent.skills["persist"][0], "")
        events = [event async for event in agent.stream_reply("/persist", skill=skill)]
        assert events[-1] == TurnFinished("step_limit", turn_id=1, step=EXPECTED_STEP_LIMIT)
        _ = [event async for event in agent.stream_reply("Next")]
    follow_up = transport.requests[-1]
    assert follow_up.content.count(b"Persist past step limit.") == 1
    assert b"Release at step limit." not in follow_up.content
    assert {t["name"] for t in json.loads(follow_up.content)["tools"]} == {
        "load_skill", "compact_context", "request_user_input", "read_file",
    }


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_skill_reload_updates_discovery_menus_help_completions_and_model_summaries_locally(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    install(local / "remove.md", "name: remove\ndescription: Remove later.")
    install(local / "old-name.md", "name: old-name\ndescription: Old name flow.")
    install(local / "broken.md", 'name: broken\ndescription: "  "')
    user_override = Path.home() / ".replux/skills/override.md"
    install(user_override, "name: override\ndescription: User override.", "User body.")
    transport = RecordingTransport([text_response(protocol, "Saw updated catalog.")])
    agent = create_agent(provider_config(protocol), transport=transport)
    builtins = _builtin_count(agent.skills)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(150, 72)) as pilot:
        install(local / "added.md", "name: added\ndescription: Brand new flow.", "Added body.")
        (local / "remove.md").unlink()
        (local / "old-name.md").unlink()
        install(local / "new-name.md", "name: new-name\ndescription: Renamed flow.", "Renamed body.")
        install(local / "broken.md", "name: broken\ndescription: Fixed flow.", "Fixed body.")
        project_override = local / "override.md"
        install(project_override, "name: override\ndescription: Project override.", "Project body.")

        await submit(app, pilot, "/skill reload")
        assert f"Reloaded Skills: {builtins + 4} available." in screen_text(app) and not transport.requests

        await submit(app, pilot, "/help")
        help_text = screen_text(app)
        assert "/added [arguments]" in help_text and "Brand new flow." in help_text
        assert "/new-name [arguments]" in help_text and "Renamed flow." in help_text
        assert "/broken [arguments]" in help_text and "Fixed flow." in help_text
        assert "Project override." in help_text and "User override." not in help_text
        assert "/remove [arguments]" not in help_text and "/old-name [arguments]" not in help_text
        await pilot.press("escape")

        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "added · available" in listing and "new-name · available" in listing
        assert "broken · available" in listing
        assert "override · available · project" in listing and "override · shadowed · user" in listing
        assert "remove ·" not in listing and "old-name ·" not in listing

        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/skill info ov"
        await pilot.press("tab")
        assert prompt.text == "/skill info override"
        await pilot.press("enter")
        await pilot.pause()
        info = screen_text(app)
        assert "Project override." in info and str(project_override) in "".join(info.split())

        prompt.text = "/skill info rem"
        await pilot.press("tab")
        assert prompt.text == "/skill info rem" and not prompt.has_focus
        prompt.focus()

        prompt.text = "/add"
        await pilot.press("tab")
        assert prompt.text == "/added "
        prompt.text = "/new-"
        await pilot.press("tab")
        assert prompt.text == "/new-name "
        assert not transport.requests

        await submit(app, pilot, "/remove")
        assert not transport.requests

        await submit(app, pilot, "What skills exist?")

    [request] = transport.requests
    loader, = [tool for tool in json.loads(request.content)["tools"] if tool["name"] == "load_skill"]
    summary = loader["description"]
    assert "added: Brand new flow." in summary and "new-name: Renamed flow." in summary
    assert "broken: Fixed flow." in summary and "override: Project override." in summary
    assert "Remove later." not in summary and "Old name flow." not in summary and "User override." not in summary


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_editing_and_reloading_preserve_active_skills_while_reinvocation_replaces_only_that_skill(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    alpha = local / "alpha.md"
    beta = local / "beta.md"
    install(alpha, "name: alpha\ndescription: Alpha v1.\nscope: session\nallowedTools: [read_file]", "Alpha v1 body.")
    install(
        beta, "name: beta\ndescription: Beta v1.\nscope: session\nallowedTools: [read_file, edit_file]",
        "Beta v1 body.",
    )
    transport = RecordingTransport([
        tool_response(protocol, skill_call("load-b", "beta")),
        text_response(protocol, "Both v1."),
        text_response(protocol, "Still v1."),
        tool_response(protocol, skill_call("bad-a", "alpha")),
        text_response(protocol, "Kept v1 after error."),
        text_response(protocol, "Manual v2."),
        tool_response(protocol, skill_call("model-v3", "alpha")),
        text_response(protocol, "Model v3."),
        text_response(protocol, "Beta still active after deletion."),
        text_response(protocol, "Only alpha v3 left."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(150, 56)) as pilot:
        await submit(app, pilot, "/alpha")
        assert "Both v1." in screen_text(app)

        install(
            alpha, "name: alpha\ndescription: Alpha v2.\nscope: session\nallowedTools: [read_file, edit_file]",
            "Alpha v2 body.",
        )
        install(
            beta, "name: beta\ndescription: Beta v2.\nscope: session\nallowedTools: [read_file, write_file]",
            "Beta v2 body.",
        )
        await submit(app, pilot, "/skill reload")
        assert len(transport.requests) == 2

        await submit(app, pilot, "Still v1?")

        install(alpha, "name: alpha\ndescription: Broken.\nallowedTools: [missing_tool]", "Broken alpha.")
        await submit(app, pilot, "/alpha")
        assert "missing_tool" in screen_text(app)
        assert len(transport.requests) == 3

        await submit(app, pilot, "Try loading broken alpha.")

        install(
            alpha, "name: alpha\ndescription: Alpha v2.\nscope: session\nallowedTools: [read_file, edit_file]",
            "Alpha v2 body.",
        )
        await submit(app, pilot, "/alpha")

        install(
            alpha, "name: alpha\ndescription: Alpha v3.\nscope: session\nallowedTools: [read_file, edit_file]",
            "Alpha v3 body.",
        )
        await submit(app, pilot, "Upgrade alpha.")

        beta.unlink()
        await submit(app, pilot, "/skill reload")
        await submit(app, pilot, "/skill list")
        assert "beta · active" in screen_text(app)
        await submit(app, pilot, "Beta removed from disk.")

        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/skill off b"
        await pilot.press("tab")
        assert prompt.text == "/skill off beta"
        await pilot.press("enter")
        await pilot.pause()
        await submit(app, pilot, "After beta off.")

    system = {"load_skill", "compact_context", "request_user_input"}
    _, _, still_v1, _, kept_v1, manual_v2, _, model_v3, beta_deleted, after_beta_off = transport.requests

    assert still_v1.content.count(b"Alpha v1 body.") == 1 and still_v1.content.count(b"Beta v1 body.") == 1
    assert b"Alpha v2 body." not in still_v1.content and b"Beta v2 body." not in still_v1.content
    assert {t["name"] for t in json.loads(still_v1.content)["tools"]} == system | {"read_file"}
    loader, = [t for t in json.loads(still_v1.content)["tools"] if t["name"] == "load_skill"]
    assert "alpha: Alpha v2." in loader["description"] and "beta: Beta v2." in loader["description"]

    assert dict(result_pairs(protocol, kept_v1))["bad-a"]["status"] == "error"
    assert kept_v1.content.count(b"Alpha v1 body.") == 1 and kept_v1.content.count(b"Beta v1 body.") == 1
    assert b"Broken alpha." not in kept_v1.content

    assert manual_v2.content.count(b"Alpha v2 body.") == 1 and b"Alpha v1 body." not in manual_v2.content
    assert manual_v2.content.count(b"Beta v1 body.") == 1 and b"Beta v2 body." not in manual_v2.content
    assert {t["name"] for t in json.loads(manual_v2.content)["tools"]} == system | {"read_file", "edit_file"}

    assert model_v3.content.count(b"Alpha v3 body.") == 1 and b"Alpha v2 body." not in model_v3.content
    assert b"Alpha v1 body." not in model_v3.content and model_v3.content.count(b"Beta v1 body.") == 1

    assert beta_deleted.content.count(b"Beta v1 body.") == 1 and beta_deleted.content.count(b"Alpha v3 body.") == 1
    assert b"Beta v1 body." not in after_beta_off.content and after_beta_off.content.count(b"Alpha v3 body.") == 1


async def test_reload_while_session_skill_restricts_mcp_tools_still_recognizes_registered_mcp_tools(
    workspace: Path, tmp_path: Path,
) -> None:
    local = workspace / ".replux/skills"
    install(
        local / "reader.md",
        "name: reader\ndescription: Read only.\nscope: session\nallowedTools: [read_file]",
        "Read only.",
    )
    install(
        local / "searcher.md",
        "name: searcher\ndescription: Search docs.\nallowedTools: [load_mcp_tools, mcp__docs__lookup]",
        "Search docs.",
    )
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "pages")}, "anthropic"))
    transport = RecordingTransport([text_response("anthropic", "Reading."), text_response("anthropic", "Searching.")])
    agent = create_agent(config, transport=transport)
    builtins = _builtin_count(agent.skills)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(140, 44)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        await submit(app, pilot, "/reader")
        install(
            local / "lookup-new.md",
            "name: lookup-new\ndescription: New MCP search.\nallowedTools: [load_mcp_tools, mcp__docs__lookup]",
            "New MCP search.",
        )
        await submit(app, pilot, "/skill reload")
        screen = screen_text(app)
        assert f"Reloaded Skills: {builtins + 3} available." in screen and "mcp__docs__lookup" not in screen
        await submit(app, pilot, "/skill list")
        assert "searcher · available" in screen_text(app) and "lookup-new · available" in screen_text(app)
        await submit(app, pilot, "/skill off reader")
        await submit(app, pilot, "/lookup-new")
    _, second = transport.requests
    assert b"New MCP search." in second.content and b"docs/lookup" in second.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_structured_question_and_compaction_keep_each_active_skill_without_history_copies(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    install(
        local / "session-guide.md",
        "name: session-guide\ndescription: Keep conventions.\nscope: session\nallowedTools: [read_file, edit_file]",
        "Session guide instructions.",
    )
    install(
        local / "turn-flow.md",
        "name: turn-flow\ndescription: Run interview.\nallowedTools: [read_file]",
        "Turn flow instructions.",
    )
    second_summary = RESPONSE.replace("api.py", "post-idle.py")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        text_response(protocol, "Session guide active."),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        tool_response(protocol, call("shrink", "compact_context", focus="Keep interview decisions.")),
        text_response(protocol, RESPONSE),
        text_response(protocol, "Flow completed with JSON."),
        text_response(protocol, "Still guided."),
        text_response(protocol, second_summary),
        text_response(protocol, "After idle compact."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(120, 44)) as pilot:
        await submit(app, pilot, "Start project.")
        await submit(app, pilot, "/session-guide")

        app.query_one("#prompt", TextArea).text = "/turn-flow"
        await pilot.press("enter")
        await pilot.pause()
        assert "Which format?" in screen_text(app)
        await pilot.press("down", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert "Flow completed with JSON." in screen_text(app)
        assert len(agent.session.read_turns()) == 3

        await submit(app, pilot, "Next turn.")
        await submit(app, pilot, "/compact Keep conventions.")
        await submit(app, pilot, "After idle compact.")

        persisted = (agent.session.path / "messages.jsonl").read_text(encoding="utf-8")

    (
        _, _, ask_req, after_answer, mid_summary, after_mid_compact,
        next_turn, idle_summary, after_idle_compact,
    ) = transport.requests
    system = {"load_skill", "compact_context", "request_user_input"}

    for req in (ask_req, after_answer, after_mid_compact):
        assert req.content.count(b"Session guide instructions.") == 1
        assert req.content.count(b"Turn flow instructions.") == 1
        assert {t["name"] for t in json.loads(req.content)["tools"]} == system | {"read_file"}

    [(_, answer)] = result_pairs(protocol, after_answer)
    assert answer["details"]["data"]["answers"][0]["answer"] == "JSON"

    for summary_req in (mid_summary, idle_summary):
        assert b"Session guide instructions." not in summary_req.content
        assert b"Turn flow instructions." not in summary_req.content

    assert request_messages(protocol, after_mid_compact)[1]["content"] == SUMMARY
    assert OLD_REPLY.encode() not in after_mid_compact.content

    for req in (next_turn, after_idle_compact):
        assert req.content.count(b"Session guide instructions.") == 1
        assert b"Turn flow instructions." not in req.content
        assert {t["name"] for t in json.loads(req.content)["tools"]} == system | {"read_file", "edit_file"}
    assert b"post-idle.py" in after_idle_compact.content

    assert "Session guide instructions." not in persisted and "Turn flow instructions." not in persisted


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_clear_switch_resume_and_restart_never_reactivate_skills_or_replay_tools(
    workspace: Path, protocol: str,
) -> None:
    guard = workspace / ".replux/skills/guard.md"
    install(
        guard,
        "name: guard\ndescription: Guard flow.\nscope: session\nallowedTools: [read_file, run_command]",
        "Guard v1 rules.",
    )
    config = provider_config(protocol)
    transport = RecordingTransport([
        tool_response(protocol, command_call("run", "printf run >> counter.txt")),
        text_response(protocol, "Guard v1 ran."),
        text_response(protocol, "Guard v2 active."),
        memory_response(protocol),
        text_response(protocol, "Fresh session reply."),
        memory_response(protocol),
        text_response(protocol, "Resumed in same app."),
        memory_response(protocol),
    ])
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(130, 52)) as pilot:
        await submit(app, pilot, "/guard")
        assert Path("counter.txt").read_text() == "run"
        first_session = agent.session.meta.id
        session_log = agent.session.path / "messages.jsonl"

        install(
            guard,
            "name: guard\ndescription: Guard flow.\nscope: session\nallowedTools: [read_file]",
            "Guard v2 rules.",
        )
        await submit(app, pilot, "/guard")
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "guard · active (session, differs from catalog)" in listing
        assert "previous version" not in listing
        await submit(app, pilot, "/skill info guard")
        info = screen_text(app)
        assert "active version:" in info
        assert "allowedTools: [read_file]" in info and "allowedTools: [read_file, run_command]" in info

        await submit(app, pilot, "/clear")
        async with asyncio.timeout(5):
            while len(transport.requests) < 4:
                await pilot.pause()
        assert agent.session.meta.id != first_session
        await submit(app, pilot, "/skill list")
        assert "guard · available" in screen_text(app) and "guard · active" not in screen_text(app)
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/skill off g"
        await pilot.press("tab")
        assert prompt.text == "/skill off g" and not prompt.has_focus
        prompt.focus()

        await submit(app, pilot, "Fresh session.")

        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        async with asyncio.timeout(5):
            while len(transport.requests) < 6:
                await pilot.pause()
        assert agent.session.meta.id == first_session
        assert Path("counter.txt").read_text() == "run"
        screen = screen_text(app)
        assert "Guard v1 ran." in screen and "Guard v2 active." in screen and statuses(app) == ["Success"]
        await submit(app, pilot, "/skill list")
        assert "guard · available" in screen_text(app) and "guard · active" not in screen_text(app)

        await submit(app, pilot, "After switching back.")
        await agent.extract_memories()

    v1_step1, v1_step2, v2_req, mem_1, fresh_req, mem_2, switched_req = transport.requests[:7]
    assert v1_step1.content.count(b"Guard v1 rules.") == 1 and v1_step2.content.count(b"Guard v1 rules.") == 1
    assert v2_req.content.count(b"Guard v2 rules.") == 1 and b"Guard v1 rules." not in v2_req.content
    assert {t["name"] for t in json.loads(v2_req.content)["tools"]} == {
        "load_skill", "compact_context", "request_user_input", "read_file",
    }
    for req in (mem_1, fresh_req, mem_2, switched_req):
        assert b"Guard v1 rules." not in req.content and b"Guard v2 rules." not in req.content
    for req in (fresh_req, switched_req):
        assert {"write_file", "edit_file", "run_command"} <= {t["name"] for t in json.loads(req.content)["tools"]}
    assert b"Guard v1 ran." in switched_req.content and b"Guard v2 active." in switched_req.content

    persisted = session_log.read_text(encoding="utf-8")
    assert "Guard v1 rules." not in persisted and "Guard v2 rules." not in persisted

    restarted = RecordingTransport([text_response(protocol, "After restart.")])
    restarted_agent = create_agent(config, transport=restarted, permission_mode="bypassPermissions")
    restarted_app = RepluxApp(restarted_agent, model=config.model)
    async with restarted_app.run_test(size=(130, 52)) as pilot:
        await submit(restarted_app, pilot, "/session")
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        assert restarted_agent.session.meta.id == first_session and not restarted.requests
        assert Path("counter.txt").read_text() == "run"
        screen = screen_text(restarted_app)
        assert "Guard v1 ran." in screen and "Guard v2 active." in screen and statuses(restarted_app) == ["Success"]
        await submit(restarted_app, pilot, "/skill list")
        assert "guard · available" in screen_text(restarted_app) and "guard · active" not in screen_text(restarted_app)
        await submit(restarted_app, pilot, "Continue after restart.")

    [after_restart] = restarted.requests
    assert b"Guard v1 rules." not in after_restart.content and b"Guard v2 rules." not in after_restart.content
    assert b"Guard v1 ran." in after_restart.content and b"Guard v2 active." in after_restart.content
    assert {"write_file", "edit_file", "run_command"} <= {
        t["name"] for t in json.loads(after_restart.content)["tools"]
    }
