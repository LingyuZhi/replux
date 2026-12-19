"""Skill selection and tool access at the terminal and provider boundaries."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import sys

import httpx2 as httpx
import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.config import load_config
from replux.tui import RepluxApp
from tests.support import RecordingTransport, provider_config, request_messages
from tests.test_mcp_discovery import catalog, config_file, records, server, wait_blocked
from tests.test_mcp_tool_calls import call, load, native_calls
from tests.test_mcp_ui import wait_for_approval
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_plan_delivery import PLAN, plan_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install, workspace as workspace
from tests.test_tool_batch import ToolRequest, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


def skill_call(call_id: str, name: str, **params: object) -> ToolRequest:
    return call_id, "load_skill", (json.dumps({"name": name, **params}),)


def assert_tool_pairs(protocol: str, request: httpx.Request, expected: list[str]) -> None:
    assert [call_id for call_id, _, _ in native_calls(json.loads(request.content))] == expected
    assert [call_id for call_id, _ in result_pairs(protocol, request)] == expected


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_model_loads_the_same_instructions_and_arguments_as_the_slash_command(
    workspace: Path, protocol: str,
) -> None:
    package = workspace / ".agents/skills/draft"
    description = "Assemble release notes. " + "Include changes. " * 80 + "Exclude drafts."
    install(package / "SKILL.md", f"name: draft\ndescription: >-\n  {description}", "Review <$ARGUMENTS>.")
    (package / "guide.md").write_text("Private reference.")
    helper = package / "helper.py"
    helper.write_text(f"#!{sys.executable}\nprint('ok')\n")
    helper.chmod(0o755)
    (package / "tool.json").write_text(json.dumps([{
        "name": "private_tool",
        "description": "Private package helper.",
        "input_schema": {"type": "object"},
        "script": "helper.py",
    }]))
    args = "  first  line\n  next  "
    transport = RecordingTransport([
        tool_response(protocol, skill_call("select", "draft", arguments=args)),
        text_response(protocol, "Drafted."), text_response(protocol, "Revised."), text_response(protocol, "Next."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Prepare a release.")
        await submit(app, pilot, f"/draft {args}")
        await submit(app, pilot, "Continue")
    first, loaded, manual, after = transport.requests
    assert b"draft" in first.content and b"Assemble release notes." in first.content
    assert all(part not in first.content for part in (
        b"Review <", b"Private reference.", b"private_tool", str(package).encode(),
    ))
    loader, = [tool for tool in json.loads(first.content)["tools"] if tool["name"] == "load_skill"]
    assert "Skill tool" in loader["description"] and description in loader["description"]
    assert request_messages(protocol, first)[-1]["content"] == "Prepare a release."
    [(call_id, result)] = result_pairs(protocol, loaded)
    assert call_id == "select" and result["status"] == "success" and "Review <" not in str(result)
    for request in (loaded, manual):
        [prompt] = [
            item["content"] for item in request_messages(protocol, request)
            if isinstance(item.get("content"), str) and "Active Skill: draft" in item["content"]
        ]
        assert f"Review <{args}>." in prompt and str(package) in prompt
    assert b"Review <" not in after.content and b"Drafted." in after.content
    assert [turn.user_input for turn in agent.session.read_turns()] == [
        "Prepare a release.", f"/draft {args}", "Continue",
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_user_and_model_invocation_are_independent_even_for_nested_calls(
    workspace: Path, protocol: str,
) -> None:
    packages = workspace / ".agents/skills"
    flags = {
        "flow-both": (False, True),
        "flow-user": (True, True),
        "flow-model": (False, False),
        "flow-neither": (True, False),
        "flow-codex": (False, True),
    }
    for name, (disabled, manual) in flags.items():
        install(
            packages / name / "SKILL.md",
            f"name: {name}\ndescription: Select {name}.\n"
            f"disable-model-invocation: {disabled}\nuser-invocable: {manual}",
            f"Execute {name}.",
        )
    policy = packages / "flow-codex/agents/openai.yaml"
    policy.parent.mkdir()
    policy.write_text("interface:\n  display_name: Workflow\npolicy:\n  allow_implicit_invocation: false\n")
    transport = RecordingTransport([
        *(tool_response(protocol, skill_call(name, name)) for name in flags),
        text_response(protocol, "Finished."),
        *(text_response(protocol, "Executed.") for _ in range(3)),
    ])
    app = RepluxApp(create_agent(provider_config(protocol), transport=transport), model="test")
    async with app.run_test(size=(140, 68)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/flow-"
        await pilot.pause()
        menu = screen_text(app)
        await submit(app, pilot, "/help")
        help_text = screen_text(app)
        await pilot.press("escape")
        for name, (_, manual) in flags.items():
            assert (f"Select {name}." in menu) == manual
            assert (f"/{name} [arguments]" in help_text) == manual
            if not manual:
                await submit(app, pilot, f"/{name}")
                assert "user-invocable: false" in screen_text(app) and not transport.requests
        await submit(app, pilot, "Pick a workflow.")
        first, *_, last = transport.requests
        results = dict(result_pairs(protocol, last))
        for name, (_, manual) in flags.items():
            automatic = name in {"flow-both", "flow-model"}
            assert (f"Select {name}.".encode() in first.content) == automatic
            assert results[name]["status"] == ("success" if automatic else "error")
            if not automatic:
                assert f"Execute {name}.".encode() not in last.content
            if manual:
                await submit(app, pilot, f"/{name}")
                assert f"Execute {name}.".encode() in transport.requests[-1].content


async def test_unknown_allowed_tool_disables_only_the_owner_without_falling_back(workspace: Path) -> None:
    local = workspace / ".replux/skills"
    invalid = local / "release.md"
    install(invalid, "name: release\ndescription: Broken package.\nallowedTools: [read_file, missing_tool]")
    install(Path.home() / ".replux/skills/release.md", "name: release\ndescription: User fallback.")
    install(local / "check.md", "name: check\ndescription: Check the notes.\nallowed-tools: [Bash, Unknown]")
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("broken", "release")), text_response("anthropic", "Checked."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(140, 44)) as pilot:
        startup = screen_text(app)
        assert str(invalid) in "".join(startup.split()) and "allowedTools" in startup and "missing_tool" in startup
        await submit(app, pilot, "/release")
        assert not transport.requests and screen_text(app).count("missing_tool") == 2
        await submit(app, pilot, "/check")
        first, last = transport.requests
        assert b"Broken package." not in first.content and b"User fallback." not in first.content
        assert b"Check the notes." in first.content and "Checked." in screen_text(app)
        result = dict(result_pairs("anthropic", last))["broken"]
        assert result["status"] == "error" and "missing_tool" in result["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("manual", [True, False])
async def test_nested_skills_intersect_the_offered_and_executable_tools(
    workspace: Path, protocol: str, manual: bool,
) -> None:
    local = workspace / ".replux/skills"
    install(local / "outer.md", "name: outer\ndescription: Inspect notes.\nallowedTools: [read_file, run_command]",
            "Use the Skill tool to load inner.")
    install(local / "inner.md", "name: inner\ndescription: Gather data.\nallowedTools: [read_file, write_file]",
            "Keep the evidence.")
    Path("notes").write_text("Original evidence.")
    transport = RecordingTransport([
        *([] if manual else [tool_response(protocol, skill_call("start", "outer"))]),
        tool_response(protocol, skill_call("nest", "inner", arguments="  check\n  this  ")),
        tool_response(protocol, write_call("change", "notes", "edited")),
        tool_response(protocol, command_call("shell", "printf bad > marker")),
        tool_response(protocol, read_call("read", "notes")),
        text_response(protocol, "Inspected."), text_response(protocol, "Continued."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 46)) as pilot:
        await submit(app, pilot, "/outer" if manual else "Inspect the notes.")
        assert "Inspected." in screen_text(app)
        await submit(app, pilot, "Continue")
    outer, *nested, after = transport.requests[int(not manual):]
    system = {"load_skill", "compact_context", "request_user_input"}
    assert {t["name"] for t in json.loads(outer.content)["tools"]} == system | {"read_file", "run_command"}
    assert b"Keep the evidence." not in outer.content
    for request in nested:
        assert request.content.count(b"Use the Skill tool to load inner.") == 1
        assert request.content.count(b"Keep the evidence.") == 1
        assert any(
            "Task arguments:\n  check\n  this  " in item["content"]
            for item in request_messages(protocol, request) if isinstance(item.get("content"), str)
        )
        assert {t["name"] for t in json.loads(request.content)["tools"]} == system | {"read_file"}
    results = dict(result_pairs(protocol, nested[-1]))
    assert results["change"]["status"] == results["shell"]["status"] == "error"
    assert results["read"]["output"] == "1\tOriginal evidence."
    assert Path("notes").read_text() == "Original evidence." and not Path("marker").exists()
    assert b"Keep the evidence." not in after.content and b"Use the Skill tool" not in after.content
    assert {"write_file", "run_command"} <= {t["name"] for t in json.loads(after.content)["tools"]}


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_load_batch_keeps_successes_in_order_and_skips_everything_after_failure(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    for name in ("first", "second", "later"):
        install(local / f"{name}.md", f"name: {name}\ndescription: Select {name}.", f"Run {name}.")
    install(local / "private.md", "name: private\ndescription: User only.\ndisable-model-invocation: true")
    transport = RecordingTransport([
        tool_response(protocol, *(skill_call(name, name) for name in ("first", "second", "private", "later"))),
        text_response(protocol, "Loaded two."),
    ])
    app = RepluxApp(create_agent(provider_config(protocol), transport=transport), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Load these together.")
    first, last = transport.requests
    assert b"User only." not in first.content
    assert [(key, result["status"]) for key, result in result_pairs(protocol, last)] == [
        ("first", "success"), ("second", "success"), ("private", "error"), ("later", "skipped"),
    ]
    assert "disable-model-invocation" in dict(result_pairs(protocol, last))["private"]["output"]
    assert last.content.index(b"Run first.") < last.content.index(b"Run second.")
    assert b"Run later." not in last.content and b"Read the release notes." not in last.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_mixed_load_batch_rejects_every_call_before_writes_or_activation(workspace: Path, protocol: str) -> None:
    install(workspace / ".replux/skills/audit.md", "name: audit\ndescription: Inspect data.\nallowedTools: []")
    transport = RecordingTransport([
        tool_response(protocol, write_call("before", "notes", "before"), skill_call("load", "audit"),
                      write_call("after", "notes", "after")),
        text_response(protocol, "No changes."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Audit the notes.")
    first, last = transport.requests
    assert not Path("notes").exists()
    assert b"Active Skill:" not in last.content and json.loads(first.content)["tools"] == json.loads(last.content)["tools"]
    assert [(key, result["error_code"]) for key, result in result_pairs(protocol, last)] == [
        ("before", "exclusive_tool_batch"), ("load", "exclusive_tool_batch"), ("after", "exclusive_tool_batch"),
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_mcp_dependencies_use_registered_names_before_loading_and_obey_nested_limits(
    workspace: Path, tmp_path: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    install(local / "research.md", "name: research\ndescription: Search the docs.\n"
            "allowedTools: [load_mcp_tools, mcp__docs__search]")
    install(local / "absent.md", "name: absent\ndescription: Broken dependency.\nallowedTools: [mcp__docs__missing]")
    install(local / "report.md", "name: report\ndescription: Write a summary.\nallowedTools: []")
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(log, "pages", tool_aliases={"lookup": "search"}),
    }, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("select", "docs/lookup", "docs/browse")),
        tool_response(protocol, call("permitted", "mcp__docs__search", topic="api")),
        tool_response(protocol, skill_call("restrict", "report")),
        tool_response(protocol, call("blocked", "mcp__docs__search", topic="secret")),
        tool_response(protocol, load("reload", "docs/lookup")),
        text_response(protocol, "Reported."), text_response(protocol, "Next."),
    ])
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(120, 42)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        startup = screen_text(app)
        assert "absent.md" in startup and "mcp__docs__missing" in startup and "research.md" not in startup
        await submit(app, pilot, "/research")
        assert "Reported." in screen_text(app)
        await submit(app, pilot, "Continue")
    first, loaded, _, *restricted, after = transport.requests
    assert b"Broken dependency." not in first.content and b"Search the docs." in first.content
    assert b"docs/lookup" in first.content and b"docs/browse" not in first.content
    assert b"mcp__docs__search" not in first.content and b"mcp__docs__search" in loaded.content
    for request in restricted:
        assert {tool["name"] for tool in json.loads(request.content)["tools"]} == {
            "load_skill", "compact_context", "request_user_input",
        }
    results = dict(result_pairs(protocol, restricted[-1]))
    assert results["select"]["details"] == {
        "loaded": {"docs/lookup": "mcp__docs__search"}, "unavailable": ["docs/browse"],
    }
    assert results["permitted"]["status"] == "success"
    assert results["blocked"]["status"] == results["reload"]["status"] == "error"
    restored = json.loads(after.content)["tools"]
    assert "docs/browse" in str(restored)
    assert [tool["name"] for tool in restored if tool["name"].startswith("mcp__")] == ["mcp__docs__search"]
    assert [row["params"]["arguments"] for row in records(log) if row.get("method") == "tools/call"] == [
        {"topic": "api"},
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_external_allowed_tools_never_grant_approval_for_either_entry(workspace: Path, protocol: str) -> None:
    install(workspace / ".agents/skills/save/SKILL.md",
            "name: save\ndescription: Save notes.\nallowed-tools: [Write, write_file]")
    transport = RecordingTransport([
        tool_response(protocol, write_call("manual", "notes", "manual")), text_response(protocol, "Declined."),
        tool_response(protocol, skill_call("auto", "save")),
        tool_response(protocol, write_call("model", "notes", "model")), text_response(protocol, "Saved."),
    ])
    app = RepluxApp(create_agent(provider_config(protocol), transport=transport, permission_mode="default"), model="test")
    async with app.run_test(size=(110, 42)) as pilot:
        await submit(app, pilot, "/skill info save")
        assert "allowed-tools: ['Write', 'write_file'] (no permissions granted)" in screen_text(app)
        for task, decision in (("/save", "escape"), ("Save these notes.", "1")):
            app.query_one("#prompt", TextArea).text = task
            await pilot.press("enter")
            panel = await wait_for_approval(app, pilot)
            assert "write_file" in panel and "Target: notes" in panel
            assert not Path("notes").exists()
            await pilot.press(decision)
            await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        assert Path("notes").read_text() == "model"
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["manual"]["error_code"] == "permission_denied"
    assert results["auto"]["status"] == results["model"]["status"] == "success"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_system_tools_still_obey_plan_mode_exclusivity_and_read_only_review(workspace: Path, protocol: str) -> None:
    install(workspace / ".replux/skills/discuss.md",
            "name: discuss\ndescription: Discuss the plan.\nallowedTools: [request_plan_approval, write_file]")
    install(workspace / ".replux/skills/quiet.md", "name: quiet\ndescription: No operations.\nallowedTools: []")
    transport = RecordingTransport([
        tool_response(protocol, call("work", "request_plan_approval", plan=PLAN)), text_response(protocol, "Discussed."),
        tool_response(protocol, skill_call("review", "quiet")), text_response(protocol, "Reviewed."),
        tool_response(protocol, write_call("plan", "notes", "unapproved")),
        tool_response(protocol, skill_call("limit", "quiet")),
        tool_response(protocol, call("ask", "request_user_input"), call("compact", "compact_context", focus="Plan")),
        plan_response(protocol),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "/discuss")
        await submit(app, pilot, "/review")
        await submit(app, pilot, "/plan")
        await submit(app, pilot, "/discuss")
        assert agent.pending_plan and agent.pending_plan.text == PLAN and not Path("notes").exists()
    work, _, review, reviewed, plan, _, limited, final = transport.requests
    system = {"load_skill", "compact_context", "request_user_input"}
    assert {tool["name"] for tool in json.loads(work.content)["tools"]} == system | {"write_file"}
    assert "load_skill" not in {tool["name"] for tool in json.loads(review.content)["tools"]}
    for request in (plan, limited, final):
        assert {tool["name"] for tool in json.loads(request.content)["tools"]} == system | {"request_plan_approval"}
    results = dict(result_pairs(protocol, final))
    assert results["work"]["error_code"] == "work_mode_denied"
    assert dict(result_pairs(protocol, reviewed))["review"]["error_code"] == "review_denied"
    assert "review" not in results
    assert results["plan"]["error_code"] == "plan_mode_denied"
    assert results["limit"]["status"] == "success"
    assert results["ask"]["error_code"] == results["compact"]["error_code"] == "exclusive_tool_batch"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_inline_model_conflicts_preserve_active_instructions_and_tool_pairs(
    workspace: Path, protocol: str,
) -> None:
    local = workspace / ".replux/skills"
    install(local / "guide.md", "name: guide\ndescription: Guide.\nscope: session\nmodel: fast", "Follow the guide.")
    install(local / "tips.md", "name: tips\ndescription: Tips.\nscope: session\nmodel: fast", "Follow the tips.")
    install(local / "audit.md", "name: audit\ndescription: Audit.\nmodel: careful", "Audit instructions.")
    install(local / "extra.md", "name: extra\ndescription: Extra.", "Extra instructions.")
    Path("note").write_text("Recorded evidence.")
    config = provider_config(protocol)
    transport = RecordingTransport([
        tool_response(protocol, skill_call("first", "guide"), skill_call("second", "tips"),
                      skill_call("conflict", "audit"), skill_call("later", "extra")),
        tool_response(protocol, read_call("read", "note")), text_response(protocol, "Guided."),
        text_response(protocol, "Still fast."), text_response(protocol, "Audited."), text_response(protocol, "Done."),
    ])
    app = RepluxApp(create_agent(config, transport=transport), model=config.model)
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, "Guide me.")
        await submit(app, pilot, "/audit")
        assert "conflict" in screen_text(app) and len(transport.requests) == 3
        await submit(app, pilot, "/skill off guide")
        await submit(app, pilot, "/skill info extra")
        assert "model: inherit (fast)" in screen_text(app)
        assert "fast" in screen_text(app).splitlines()[-1]
        await submit(app, pilot, "/status")
        assert "Model: fast" in screen_text(app)
        await pilot.press("escape")
        await submit(app, pilot, "/extra")
        await submit(app, pilot, "/skill off tips")
        assert config.model in screen_text(app).splitlines()[-1]
        await submit(app, pilot, "/audit")
        await submit(app, pilot, "Continue.")
    first, loaded, read, remaining, manual, after = transport.requests
    assert [json.loads(r.content)["model"] for r in transport.requests] == [
        config.model, "fast", "fast", "fast", "careful", config.model,
    ]
    assert all(r.url == first.url for r in transport.requests)
    results = dict(result_pairs(protocol, loaded))
    assert results["first"]["status"] == results["second"]["status"] == "success"
    assert results["conflict"]["status"] == "error" and results["later"]["status"] == "skipped"
    assert all(word in results["conflict"]["output"] for word in ("conflict", "careful", "fast"))
    assert b"Follow the guide." in loaded.content and b"Follow the tips." in loaded.content
    assert b"Audit instructions." not in loaded.content and b"Extra instructions." not in loaded.content
    signature = b"tool-signature" if protocol == "anthropic" else b"opaque-offline-data"
    assert signature not in loaded.content and read.content.count(signature) == 1
    assert b"Follow the tips." in remaining.content and b"Follow the guide." not in remaining.content
    assert b"Extra instructions." in remaining.content
    assert b"Audit instructions." in manual.content and b"Audit instructions." not in after.content
    for request in (manual, after):
        assert signature not in request.content and b"Recorded evidence." in request.content
        assert_tool_pairs(protocol, request, ["first", "second", "conflict", "later", "read"])


async def test_changing_tools_without_mcp_only_replays_thinking_signed_for_the_same_tools(workspace: Path) -> None:
    install(workspace / ".replux/skills/check.md", "name: check\ndescription: Inspect a note.\nallowedTools: [read_file]")
    Path("note").write_text("Evidence.")
    config = replace(provider_config(), model="claude-opus-5-5")
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("load", "check")),
        tool_response("anthropic", read_call("read", "note")),
        text_response("anthropic", "Found it."), text_response("anthropic", "Next."),
    ])
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Inspect the note.")
        await submit(app, pilot, "Continue.")
    _, loaded, final, after = transport.requests
    assert b"tool-signature" not in loaded.content
    assert final.content.count(b"tool-signature") == 1
    assert b"tool-signature" not in after.content
    assert [key for key, _ in result_pairs("anthropic", after)] == ["load", "read"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_review_override_waits_for_mcp_dependencies_without_exposing_them(
    workspace: Path, tmp_path: Path, protocol: str,
) -> None:
    install(
        workspace / ".replux/skills/review.md",
        "name: review\ndescription: Inspect changes.\nallowedTools: [read_file, run_command, mcp__docs__lookup]",
        "Review project changes.",
    )
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "pages", "gate")}, protocol))
    transport = RecordingTransport(text_response(protocol, "Reviewed."))
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test() as pilot:
        await wait_blocked(log)
        app.query_one("#prompt", TextArea).text = "/review"
        await pilot.press("enter")
        await pilot.pause()
        assert "Waiting for MCP" in screen_text(app) and not transport.requests
        log.with_suffix(".release").touch()
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert "Reviewed." in screen_text(app)
    [request] = transport.requests
    assert b"Review project changes." in request.content
    assert {tool["name"] for tool in json.loads(request.content)["tools"]} == {"read_file", "run_command"}


async def test_mcp_discovery_removes_an_invalid_skill_from_open_completions(workspace: Path, tmp_path: Path) -> None:
    local = workspace / ".replux/skills"
    install(local / "lookup.md", "name: lookup\ndescription: Check docs.\nallowedTools: [mcp__docs__lookup]")
    install(local / "lookup-bad.md", "name: lookup-bad\ndescription: Check secrets.\nallowedTools: [mcp__docs__bad]")
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "pages", "gate")}))
    transport = RecordingTransport([])
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test(size=(110, 42)) as pilot:
        await wait_blocked(log)
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/look"
        await pilot.press("down")
        log.with_suffix(".release").touch()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "mcp__docs__bad" in screen_text(app) and "Check secrets." not in screen_text(app)
        await pilot.press("tab")
        assert prompt.text == "/lookup " and not transport.requests


async def test_invalid_invocation_policy_identifies_the_codex_metadata_file(workspace: Path) -> None:
    package = workspace / ".agents/skills/publish"
    install(package / "SKILL.md", "name: publish\ndescription: Publish the docs.")
    metadata = package / "agents/openai.yaml"
    metadata.parent.mkdir()
    metadata.write_text("policy: [")
    transport = RecordingTransport([])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(140, 42)) as pilot:
        assert str(metadata) in "".join(screen_text(app).split())
        await submit(app, pilot, "/skill info publish")
        assert screen_text(app).count("openai.yaml") == 2 and not transport.requests


@pytest.mark.parametrize("automatic", [False, True])
async def test_mcp_reconnect_updates_the_eligible_skills_without_reloading_files(
    workspace: Path, tmp_path: Path, automatic: bool,
) -> None:
    local = workspace / ".replux/skills"
    for name in ("old", "new"):
        install(local / f"lookup-{name}.md", f"name: lookup-{name}\ndescription: Lookup {name}.\n"
                f"allowedTools: [mcp__docs__{name}]", f"Check {name}.")
    log = tmp_path / "docs.log"
    docs = catalog(log, {"name": "old", "inputSchema": {"type": "object"}})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    transport = RecordingTransport([text_response("anthropic", "Done.")])
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 44)) as pilot:
        await app.workers.wait_for_complete()
        await submit(app, pilot, "/lookup-new")
        assert "mcp__docs__new" in screen_text(app) and not transport.requests
        catalog(log, {"name": "new", "inputSchema": {"type": "object"}})
        if automatic:
            os.kill(records(log)[0]["pid"], signal.SIGTERM)
        else:
            await submit(app, pilot, "/mcp reconnect docs")
        async with asyncio.timeout(5):
            while agent.mcp_servers["docs"].tools != ("new",):
                await pilot.pause()
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/look"
        await pilot.press("tab")
        assert prompt.text == "/lookup-new "
        await submit(app, pilot, "/lookup-old")
        assert "mcp__docs__old" in screen_text(app) and not transport.requests
        await submit(app, pilot, "/lookup-new")
        [request] = transport.requests
        assert b"Check new." in request.content and b"Lookup old." not in request.content


async def test_explicit_empty_allowlist_replaces_an_unrestricted_definition_on_session_start(workspace: Path) -> None:
    path = workspace / ".replux/skills/note.md"
    fields = "name: note\ndescription: Discuss the notes."
    install(path, fields)
    transport = RecordingTransport([text_response("anthropic", "Discussed.")])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test() as pilot:
        install(path, fields + "\nallowedTools: []")
        await submit(app, pilot, "/clear")
        await submit(app, pilot, "/note")
    [request] = transport.requests
    assert {tool["name"] for tool in json.loads(request.content)["tools"]} == {
        "load_skill", "compact_context", "request_user_input",
    }
