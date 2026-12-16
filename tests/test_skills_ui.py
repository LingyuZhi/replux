"""Discover and invoke local Skills from the terminal prompt."""

import asyncio
from contextlib import suppress
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux import skills
from replux.agent import create_agent
from replux.config import MCPServerConfig
from replux.events import TurnFinished
from replux.skills import ActivateSkill
from replux.tui import RepluxApp
from tests.support import (
    EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages,
    thinking_events,
)
from tests.test_context_budget import budgets
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.tui_support import screen_text


def install(path: Path, fields: str, body: str = "Read the release notes.") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{fields}\n---\n{body}\n", encoding="utf-8")


@pytest.fixture
def workspace(main_checkout: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    subdir = main_checkout / "apps" / "terminal"
    subdir.mkdir(parents=True)
    monkeypatch.chdir(subdir)
    return main_checkout


async def test_skill_info_completes_names_and_shows_the_selected_definition_locally(workspace: Path) -> None:
    package = workspace / ".agents/skills/release"
    install(package / "SKILL.md", """name: "release"
description: >-
  Prepare notes:
  check all packages.
metadata:
  author: {team: Docs}
  mode: fork
other-host: [one, two]
disable-model-invocation: true
allowed-tools: "Read Bash(git log:*)"
""")
    install(package / "guide.md", "name: guide\ndescription: Reference only.")
    install(workspace / ".agents/skills/loose.md", "name: loose\ndescription: Ignore loose files.")
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(160, 44)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "release" in listing and "project" in listing and "available" in listing
        assert "guide" not in listing and "loose" not in listing
        prompt = app.query_one("#prompt", TextArea)
        for draft in ("/skill info RE", "/skill info\n  RE"):
            prompt.text = draft
            await pilot.press("tab")
            assert prompt.text == "/skill info release"
        await pilot.press("enter")
        info = screen_text(app)
        assert str(package / "SKILL.md") in "".join(info.split()) and "Prepare notes: check all packages." in info
        assert "user-invocable: true" in info and "disable-model-invocation: true" in info
        assert "mode: inline" in info and "scope: turn" in info and "model: inherit" in info
        assert "history: none" in info and "allowed-tools: Read Bash(git log:*)" in info
        assert not transport.requests and not agent.session.read_turns()


async def test_broken_package_owns_the_name_and_reports_its_source_before_the_first_turn(workspace: Path) -> None:
    broken = Path.cwd() / ".agents/skills/publish/SKILL.md"
    install(broken, 'name: publish\ndescription: "  "')
    install(workspace / ".replux/skills/publish.md", "name: publish\ndescription: Root fallback.")
    install(Path.home() / ".agents/skills/publish/SKILL.md", "name: publish\ndescription: User fallback.")
    install(workspace.parent / ".replux/skills/outside.md", "name: outside\ndescription: Above the worktree.")
    transport = RecordingTransport(text_response("anthropic", "Ordinary reply."))
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(112, 44)) as pilot:
        startup = screen_text(app)
        assert "publish/SKILL.md" in startup and "description" in startup
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "publish · error" in listing and "outside" not in listing
        assert listing.count("publish · shadowed") == 2
        assert "shadowed · project" in listing and "shadowed · user" in listing
        await submit(app, pilot, "/PUBLISH Now")
        assert screen_text(app).count("description") > listing.count("description")
        assert not transport.requests and not agent.session.read_turns()
        await submit(app, pilot, "Hello")
        assert "Ordinary reply." in screen_text(app) and len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_manual_skill_uses_nearest_source_and_preserves_the_slash_command(workspace: Path, protocol: str) -> None:
    package = Path.cwd() / ".agents/skills/notes/SKILL.md"
    fields = "name: notes\ndescription: Inspect a draft."
    install(package, fields, "Check draft <$ARGUMENTS>.")
    install(workspace / ".replux/skills/notes.md", fields, "Root instructions.")
    install(Path.home() / ".replux/skills/notes.md", fields, "User instructions.")
    transport = RecordingTransport([text_response(protocol, "Checked."), text_response(protocol, "Next.")])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 42)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/NO"
        await pilot.press("tab")
        assert prompt.text == "/notes " and not transport.requests
        args = "  one  two\n    /help  "
        raw = f"/NoTeS {args}"
        await submit(app, pilot, raw)
        [request] = transport.requests
        messages = request_messages(protocol, request)
        instructions = [m["content"] for m in messages if "Check draft" in m["content"]]
        assert len(instructions) == 1 and f"Check draft <{args}>." in instructions[0]
        assert str(package) in instructions[0] and "$ARGUMENTS" not in instructions[0]
        assert b"Root instructions" not in request.content and b"User instructions" not in request.content
        assert messages[-1]["content"] == raw
        screen = screen_text(app)
        assert "/NoTeS   one  two" in screen and "Checked." in screen and "Check draft" not in screen
        [turn] = agent.session.read_turns()
        assert turn.user_input == raw and turn.reply == "Checked."
        await submit(app, pilot, "What did you check?")
        follow_up = transport.requests[-1]
        assert b"Check draft" not in follow_up.content and b"Checked." in follow_up.content
        assert {"role": "user", "content": raw} in request_messages(protocol, follow_up)


async def test_help_completion_and_dispatch_agree_on_manual_access_and_command_priority(workspace: Path) -> None:
    local = workspace / ".replux/skills"
    install(local / "draft.md", "name: draft\ndescription: Assemble notes.\ndisable-model-invocation: true")
    install(local / "draft-only.md", "name: draft-only\ndescription: Internal notes.\nuser-invocable: false")
    install(local / "review.md", "name: review\ndescription: Project review.")
    for name in ("help", "h", "skill"):
        install(local / f"{name}.md", f"name: {name}\ndescription: Command collision.")
    transport = RecordingTransport(text_response("anthropic", "Drafted."))
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 80)) as pilot:
        await submit(app, pilot, "/H")
        help_text = screen_text(app)
        assert "/draft [arguments]" in help_text and "Assemble notes." in help_text
        assert "Internal notes." not in help_text and "Command collision." not in help_text
        assert help_text.count("/review [focus]") == 1 and "Project review." in help_text
        await pilot.press("escape")
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/dra"
        await pilot.pause()
        assert "Assemble notes." in screen_text(app) and "Internal notes." not in screen_text(app)
        await submit(app, pilot, "/DrAfT-OnLy forbidden")
        assert "user-invocable: false" in screen_text(app)
        assert not transport.requests and not agent.session.read_turns()
        await submit(app, pilot, "/draft")
        assert len(transport.requests) == 1 and "Drafted." in screen_text(app)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_inline_steps_budget_one_copy_and_classify_the_original_request(workspace: Path, protocol: str) -> None:
    fields = "name: receipt\ndescription: Print a receipt.\nallowed-tools: Bash"
    body = "# Print a receipt\n\n" + "abc" * 3000
    install(workspace / ".replux/skills/receipt.md", fields, body)
    install(workspace / ".agents/skills/receipt/SKILL.md", fields, "Shared fallback.")
    install(Path.home() / ".replux/skills/receipt.md", fields, "Personal fallback.")
    earlier = reply_events(protocol, text="Earlier answer.")
    tool = batch_events(protocol, (command_call("print", "printf receipt"),))
    # Measure the local estimate without calibrating the prefix to fixture usage.
    for events in (earlier, tool):
        del (events[0]["message"] if protocol == "anthropic" else events[-1]["response"])["usage"]
    transport = RecordingTransport([
        ControlledSSE(earlier), ControlledSSE(tool),
        text_response(protocol, '{"decision":"allow","reason":"Print the requested receipt."}'),
        text_response(protocol, "Printed."), text_response(protocol, "Done."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="auto")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 44)) as pilot:
        await submit(app, pilot, "Earlier question")
        args = "    copy  one\n  and two  "
        raw = f"/receipt\n{args}"
        previous = agent.context_budget(raw).input_tokens
        await submit(app, pilot, raw)
        before, first, classifier, final = transport.requests
        assert b"Print a receipt." in before.content and b"# Print a receipt" not in before.content
        for request in (first, final):
            assert request.content.count(b"# Print a receipt") == 1 and b"Earlier answer." in request.content
            assert b"fallback." not in request.content
            assert any(
                body in item["content"] and f"Task arguments:\n{args}" in item["content"]
                for item in request_messages(protocol, request) if isinstance(item.get("content"), str)
            )
            assert budgets(json.loads(request.content))[-1][0] >= previous + 3000
        [message] = request_messages(protocol, classifier)
        assert json.loads(message["content"])["user_input"] == raw and b"Print a receipt" not in classifier.content
        native = b"tool-signature" if protocol == "anthropic" else b"opaque-offline-data"
        assert native in final.content
        prefix = request_messages(protocol, first)
        assert request_messages(protocol, final)[:len(prefix)] == prefix
        assert "Printed." in screen_text(app)
        [_, saved] = agent.session.read_turns()
        assert saved.user_input == raw and saved.reply == "Printed." and len(saved.steps) == 2
        assert "Print a receipt" not in str(saved)
        await submit(app, pilot, "Continue")
        after = transport.requests[-1]
        assert b"# Print a receipt" not in after.content and b"Printed." in after.content
        assert dict(result_pairs(protocol, after))["print"]["output"].endswith("receipt")


@pytest.mark.parametrize(("field", "value"), [
    ("name", "bad--name"), ("name", "mismatch"), ("name", "n" * 65),
    ("description", "1"), ("description", "d" * 1025), ("user-invocable", '"false"'),
    ("disable-model-invocation", "0"), ("mode", "background"), ("scope", "always"),
    ("model", '""'), ("model", "two models"), ("model", "{name: custom}"),
    ("history", "all"), ("history", "recent\nmode: fork"), ("allowedTools", "read_file"),
    ("allowedTools", "null"), ("allowedTools", '[""]'), ("allowed-tools", "12"),
    ("metadata", "[]"), ("compatibility", "[]"), ("license", "[]"),
])
async def test_invalid_skill_fields_are_diagnosed_at_the_entry(
    workspace: Path, field: str, value: str,
) -> None:
    name = value if field == "name" and value != "mismatch" else "sample"
    values = {"name": name, "description": "Check this project.", field: value}
    install(workspace / f".agents/skills/{name}/SKILL.md", "\n".join(f"{k}: {v}" for k, v in values.items()))
    transport = RecordingTransport(ControlledSSE())
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(140, 24)) as pilot:
        screen = screen_text(app)
        assert "SKILL.md" in screen and field in screen
        await submit(app, pilot, f"/skill info {name}")
        assert f"{name} · error" in screen_text(app) and not transport.requests


async def test_user_files_override_shared_and_built_in_packages(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    builtins = workspace.parent / "builtins"
    monkeypatch.setattr(skills, "BUILTIN_SKILLS", builtins)
    fields = "name: format\ndescription: Format selected files."
    install(builtins / "format/SKILL.md", fields, "Packaged instructions.")
    install(builtins / "lint/SKILL.md", "name: lint\ndescription: Run checks.", "Built-in checks.")
    install(Path.home() / ".agents/skills/format/SKILL.md", fields, "Shared instructions.")
    install(Path.home() / ".replux/skills/format.md", fields, "Personal instructions.")
    transport = RecordingTransport([text_response("openai", "Formatted."), text_response("openai", "Checked.")])
    app = RepluxApp(create_agent(provider_config("openai"), transport=transport), model="test")
    async with app.run_test(size=(110, 40)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "format · available · user" in listing and "format · shadowed · user" in listing
        assert "format · shadowed · built-in" in listing and "lint · available · built-in" in listing
        await submit(app, pilot, "/format")
        await submit(app, pilot, "/lint")
        first, second = transport.requests
        assert b"Personal instructions." in first.content and b"Shared instructions." not in first.content
        assert b"Packaged instructions." not in first.content and b"Built-in checks." in second.content


async def test_skill_info_shows_fork_history_and_model_and_isolates_bad_turn_counts(workspace: Path) -> None:
    local = workspace / ".replux/skills"
    fields = "description: Examine files.\ncontext: fork\nhistory: recent"
    install(local / "audit.md", f"name: audit\n{fields}\nrecentTurns: 2\nmodel: custom")
    for name, count in (("zero", "0"), ("negative", "-1"), ("boolean", "true"), ("string", '"2"')):
        install(local / f"{name}.md", f"name: {name}\n{fields}\nrecentTurns: {count}")
    install(local / "brief.md", "name: brief\ndescription: Brief the team.\nmode: fork\nhistory: summary")
    transport = RecordingTransport(text_response("anthropic", "Hello."))
    config = provider_config()
    app = RepluxApp(create_agent(config, transport=transport), model=config.model)
    async with app.run_test(size=(150, 50)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        for name in ("zero", "negative", "boolean", "string"):
            assert f"{name} · error: recentTurns" in listing and f"{name}.md" in "".join(listing.split())
        await submit(app, pilot, "/skill info audit")
        info = screen_text(app)
        assert "audit · available" in info and "model: custom" in info
        assert "history: recent" in info and "recentTurns: 2" in info
        await submit(app, pilot, "/skill info brief")
        info = screen_text(app)
        assert "history: summary" in info and f"model: inherit ({config.model})" in info
        assert not transport.requests
        await submit(app, pilot, "Hello")
        assert b"brief: Brief the team." in transport.requests[0].content
        assert b"zero: Examine files." not in transport.requests[0].content


async def test_skill_info_resolves_inheritance_after_replacing_the_active_version(workspace: Path) -> None:
    guide = workspace / ".replux/skills/guide.md"
    fields = "name: guide\ndescription: Guide.\nscope: session"
    install(guide, fields + "\nmodel: fast", "Old guide.")
    config = provider_config()
    transport = RecordingTransport([text_response("anthropic", "Ready."), text_response("anthropic", "Replaced.")])
    app = RepluxApp(create_agent(config, transport=transport), model=config.model)
    async with app.run_test(size=(140, 40)) as pilot:
        await submit(app, pilot, "/guide")
        install(guide, fields, "New guide.")
        await submit(app, pilot, "/skill reload")
        await submit(app, pilot, "/skill info guide")
        catalog, active = screen_text(app).split("active version:")
        assert f"model: inherit ({config.model})" in catalog and "model: fast" in active
        await submit(app, pilot, "/guide")
    first, second = transport.requests
    assert json.loads(first.content)["model"] == "fast" and b"Old guide." in first.content
    assert json.loads(second.content)["model"] == config.model and b"New guide." in second.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["failed", "cancelled"])
@pytest.mark.parametrize("mode", ["inline", "fork"])
async def test_interrupted_skill_keeps_tool_results_without_instructions(
    workspace: Path, protocol: str, ending: str, mode: str,
) -> None:
    install(workspace / ".replux/skills/check.md",
            f"name: check\ndescription: Verify the notes.\nmode: {mode}\nmodel: verifier", "Read every line.")
    Path("notes").write_text("Saved evidence.")
    stream = ControlledSSE(
        reply_events(protocol, text="Partial reply.")[:-1], gate_after=0 if ending == "cancelled" else None,
    )
    transport = RecordingTransport([
        tool_response(protocol, read_call("read", "notes")), stream, text_response(protocol, "Continuing."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 40)) as pilot, asyncio.timeout(8):
        app.query_one("#prompt", TextArea).text = "/check"
        await pilot.press("enter")
        if ending == "cancelled":
            await stream.blocked.wait()
            await pilot.press("ctrl+c")
        with suppress(WorkerCancelled):
            await app.workers.wait_for_complete()
        [turn] = agent.session.read_turns()
        assert turn.reason == ending and turn.user_input == "/check"
        assert stream.closed and agent.is_idle
        await submit(app, pilot, "What did you find?")
        first, interrupted, follow_up = transport.requests
        assert [json.loads(r.content)["model"] for r in transport.requests] == [
            "verifier", "verifier", provider_config(protocol).model,
        ]
        assert b"Read every line." in first.content and b"Read every line." in interrupted.content
        assert b"Read every line." not in follow_up.content and b"Partial reply." not in follow_up.content
        if mode == "inline":
            assert "Saved evidence." in dict(result_pairs(protocol, follow_up))["read"]["output"]
        else:
            assert b"Fork operations" in follow_up.content and b"Saved evidence." not in follow_up.content
            assert not result_pairs(protocol, follow_up)
        assert "Continuing." in screen_text(app)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_step_limit_releases_the_inline_skill(workspace: Path, protocol: str) -> None:
    install(workspace / ".replux/skills/scan.md",
            "name: scan\ndescription: Scan notes.\nmodel: scanner", "Read until done.")
    Path("notes").write_text("Kept.")
    transport = RecordingTransport([
        *(tool_response(protocol, read_call(str(i), "notes")) for i in range(EXPECTED_STEP_LIMIT)),
        text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        skill = ActivateSkill(agent.skills["scan"][0], "")
        events = [event async for event in agent.stream_reply("/scan", skill=skill)]
        assert events[-1] == TurnFinished("step_limit", turn_id=1, step=EXPECTED_STEP_LIMIT)
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        assert all(request.content.count(b"Read until done.") == 1 for request in transport.requests)
        assert all(json.loads(request.content)["model"] == "scanner" for request in transport.requests)
        _ = [event async for event in agent.stream_reply("Continue")]
        follow_up = transport.requests[-1]
        assert json.loads(follow_up.content)["model"] == provider_config(protocol).model
        assert b"Read until done." not in follow_up.content
        assert len(result_pairs(protocol, follow_up)) == EXPECTED_STEP_LIMIT


async def test_bad_entries_do_not_prevent_a_valid_neighbor_from_running(workspace: Path) -> None:
    local = workspace / ".replux/skills"
    install(local / "broken.md", "name: broken\ndescription: [")
    install(local / "invalid.md", "name: invalid\ndescription: Bad flag.\nuser-invocable: !!bool maybe")
    install(
        local / "duplicate.md", "name: duplicate\ndescription: Conflict.\nuser-invocable: false\nuser-invocable: true",
    )
    install(local / "missing.md", "name: missing")
    install(local / "empty.md", "name: empty\ndescription: Empty body.", body="  ")
    install(local / "docs/guide.md", "name: guide\ndescription: No entry point.")
    install(local / "valid/SKILL.md", "name: valid\ndescription: Check the package.", "## Steps\n\nCheck $ARGUMENTS.")
    transport = RecordingTransport(text_response("openai", "Checked."))
    app = RepluxApp(create_agent(provider_config("openai"), transport=transport), model="test")
    async with app.run_test(size=(140, 52)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        for name in ("broken", "invalid", "duplicate", "missing", "empty", "docs"):
            assert f"{name} · error" in listing
        assert "Duplicate field: user-invocable" in listing
        assert "description: Field required" in listing and "Markdown body" in listing
        assert "docs/SKILL.md" in listing and "guide ·" not in listing
        await submit(app, pilot, "/valid files")
        [request] = transport.requests
        assert b"Check files." in request.content and "Checked." in screen_text(app)


async def test_plan_skill_does_not_replay_thinking_bound_to_work_tools(workspace: Path) -> None:
    install(workspace / ".replux/skills/inspect.md", "name: inspect\ndescription: Inspect a note.", "Read this note.")
    Path("note").write_text("Evidence.")
    config = replace(
        provider_config(), model="claude-opus-5-5",
        mcp_servers={"docs": MCPServerConfig(command="docs", enabled=False)},
    )
    transport = RecordingTransport([
        ControlledSSE(thinking_events()), tool_response("anthropic", read_call("read", "note")),
        text_response("anthropic", "Found it."), text_response("anthropic", "Next."),
    ])
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Remember this.")
        await submit(app, pilot, "/plan")
        await submit(app, pilot, "/inspect")
        await submit(app, pilot, "Continue.")
        _, first, final, next_turn = transport.requests
        for request in (first, final, next_turn):
            assert b"opaque-signature" not in request.content and b"opaque-redacted" not in request.content
        assert b"tool-signature" in final.content and b"tool-signature" not in next_turn.content
        assert b"Read this note." not in next_turn.content and b"Evidence." in next_turn.content


async def test_unreadable_skill_directory_leaves_other_sources_usable(workspace: Path) -> None:
    shared = workspace / ".agents/skills"
    shared.mkdir(parents=True)
    install(workspace / ".replux/skills/check.md", "name: check\ndescription: Check notes.")
    transport = RecordingTransport(text_response("anthropic", "Done."))
    shared.chmod(0)
    try:
        if os.access(shared, os.R_OK):
            pytest.skip("The current user can read directories with mode 000.")
        app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
        async with app.run_test(size=(110, 32)) as pilot:
            screen = screen_text(app)
            assert ".agents/skills" in screen and "Permission denied" in screen
            await submit(app, pilot, "/check")
            assert "Done." in screen_text(app) and len(transport.requests) == 1
    finally:
        shared.chmod(0o755)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_compaction_replaces_the_prefix_and_keeps_one_copy_of_the_active_skill(
    workspace: Path, protocol: str,
) -> None:
    install(workspace / ".replux/skills/trace.md", "name: trace\ndescription: Trace calls.", "Trace every caller.")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        tool_response(protocol, call("shrink", "compact_context", focus="Preserve the API.")),
        text_response(protocol, RESPONSE), text_response(protocol, "Traced."), text_response(protocol, "Next."),
    ])
    app = RepluxApp(create_agent(provider_config(protocol), transport=transport), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Check the API.")
        await submit(app, pilot, "/trace")
        await submit(app, pilot, "What changed?")
        _, first, summary, resumed, follow_up = transport.requests
        assert b"Trace every caller." in first.content and b"Trace every caller." not in summary.content
        assert request_messages(protocol, resumed)[1]["content"] == SUMMARY
        assert resumed.content.count(b"Trace every caller.") == 1 and OLD_REPLY.encode() not in resumed.content
        assert b"Trace every caller." not in follow_up.content and b"Traced." in follow_up.content
