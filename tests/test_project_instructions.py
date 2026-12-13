"""Session instructions in native requests and the startup screen."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import pytest

from replux.agent import create_agent
from replux.events import AgentFailed, CompactionFinished, CompactionStarted, TurnFinished, UserMessageAccepted
from replux.tui import RepluxApp
from tests.support import RecordingTransport, provider_config, turn_input
from tests.test_compaction_recovery import overflow
from tests.test_context_budget import budgets
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import read_call, result_pairs
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_first_request_loads_instructions_from_nearest_directory_to_user_without_moving_tools(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    cwd = repo / "src" / "app"
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    user = Path.home() / ".replux"
    user.mkdir()
    (tmp_path / "AGENTS.md").write_text("Outside.")
    (repo / "AGENTS.md").write_text("Repository.")
    (cwd.parent / "AGENTS.md").write_text("Source.")
    (cwd / "AGENTS.md").write_text("App.")
    (user / "AGENTS.md").write_text("Personal.")
    (cwd / "notes").write_text("Local note.")

    transport = RecordingTransport([
        tool_response(protocol, read_call("local", "notes"), read_call("parent", "../AGENTS.md")),
        text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Read notes.")
    assert [e.user_input for e in events if isinstance(e, UserMessageAccepted)] == ["Read notes."]
    first, follow_up = transport.requests
    field = "messages" if protocol == "anthropic" else "input"
    environment, instructions, *turn = json.loads(first.content)[field]
    assert f"Working directory: {cwd}" in environment["content"]
    assert instructions == {"role": "user", "content": "App.\n\nSource.\n\nRepository.\n\nPersonal."}
    assert turn == turn_input("Read notes.")
    results = dict(result_pairs(protocol, follow_up))
    assert results["local"]["output"] == "1\tLocal note."
    assert results["parent"]["details"]["denied_by"] == "path_sandbox"


@pytest.fixture
def main_checkout(tmp_path: Path) -> Path:
    main = tmp_path / "main"
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "-c", "commit.gpgSign=false",
         "commit", "--allow-empty", "-qm", "Initial commit"], cwd=main, check=True,
    )
    return main


async def test_each_git_root_resolves_includes_from_the_declaring_file(
    main_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(main_checkout), str(clone)], check=True)
    for root in (main_checkout, clone):
        monkeypatch.chdir(root)
        docs = root / "docs"
        docs.mkdir()
        (root / "AGENTS.md").symlink_to("docs/base.md")
        (docs / "base.md").write_text("@include checks.md")
        (docs / "checks.md").write_text(f"Check {root.name}.")
        (root / "checks.md").write_text("Wrong directory.")
        transport = RecordingTransport(text_response("anthropic", "Ready."))
        async with create_agent(provider_config(), transport=transport) as agent:
            await complete_turn(agent, "Begin.")
        _, instructions, *turn = json.loads(transport.requests[0].content)["messages"]
        assert instructions["content"] == f"Check {root.name}."
        assert turn == turn_input("Begin.")


async def test_a_linked_worktree_uses_its_own_root_and_does_not_load_visited_directories(
    main_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(checkout)], cwd=main_checkout, check=True)
    (main_checkout / "AGENTS.md").write_text("Main checkout.")
    (checkout / "AGENTS.md").write_text("Linked checkout.")
    nested = checkout / "src" / "docs"
    nested.mkdir(parents=True)
    (nested / "AGENTS.md").write_text("Docs rules.")
    (nested / "note").write_text("Local note.")
    monkeypatch.chdir(checkout / "src")

    transport = RecordingTransport([
        tool_response("anthropic", read_call("read", "docs/note")), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Read the note.")
    first, follow_up = transport.requests
    assert json.loads(first.content)["messages"][1]["content"] == "Linked checkout."
    assert b"Local note." in follow_up.content
    assert b"Docs rules." not in follow_up.content and b"Main checkout." not in follow_up.content


async def test_includes_expand_in_place_relative_to_each_file_and_skip_fenced_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    examples = (
        "Example: @include extra.md\n"
        "@include extra.md is an example\n"
        "````md\n```\n@include extra.md\n````\n"
        "  ~~~text\n@include extra.md\n  ~~~\n"
    )
    (tmp_path / "AGENTS.md").write_text("Before.\n@include docs/rules.md\n" + examples + "After.\n")
    (docs / "rules.md").write_text("Rules.\n  @include ../extra.md  \nKeep this.\n")
    (tmp_path / "extra.md").write_text("More rules.")
    transport = RecordingTransport(text_response("anthropic", "Done."))
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Review.")
    instructions = json.loads(transport.requests[0].content)["messages"][1]["content"]
    assert instructions == "Before.\nRules.\nMore rules.\nKeep this.\n" + examples + "After.\n"


async def test_project_and_user_includes_stop_at_their_own_root_and_at_depth_five(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "plain"
    project.mkdir()
    monkeypatch.chdir(project)
    user = Path.home() / ".replux"
    user.mkdir()
    (tmp_path / "AGENTS.md").write_text("Not in this project.")
    (project / "link.md").symlink_to(tmp_path / "AGENTS.md")
    (project / "AGENTS.md").write_text(
        "@include ../AGENTS.md\n@include link.md\n@include 1.md\n@include missing.md\n@include valid.md\nEnd."
    )
    for level in range(1, 6):
        (project / f"{level}.md").write_text(f"Level {level}.\n@include {level + 1}.md\n")
    (project / "6.md").write_text("Too deep.")
    (project / "valid.md").write_text("@include ./AGENTS.md\nStill valid.")
    (user / "AGENTS.md").write_text(f"Personal.\n@include {project}/valid.md\n@include local.md")
    (user / "local.md").write_text("User note.")

    transport = RecordingTransport(text_response("anthropic", "Done."))
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Review.")
    instructions = json.loads(transport.requests[0].content)["messages"][1]["content"]
    assert instructions == (
        "Level 1.\nLevel 2.\nLevel 3.\nLevel 4.\nLevel 5.\nStill valid.\nEnd.\n\nPersonal.\nUser note."
    )


async def test_startup_warnings_leave_the_prompt_usable_and_instructions_out_of_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AGENTS.md").write_text(
        "Project rules.\n@include testing.md\n@include broken.md\n@include loop.md\n"
        "@include ../outside.md\n@include valid.md"
    )
    (tmp_path / "broken.md").write_bytes(b"\xff")
    (tmp_path / "loop.md").write_text("@include loop.md")
    (tmp_path / "valid.md").write_text("Valid guidance.")
    (Path.home() / ".replux" / "AGENTS.md").mkdir(parents=True)

    transport = RecordingTransport(text_response("anthropic", "Ready to help."))
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test-model")
    async with app.run_test(size=(100, 30)) as pilot:
        screen = screen_text(app)
        assert "Skipped testing.md (file not found)." in screen
        assert "Skipped broken.md (invalid UTF-8)." in screen
        assert "Skipped loop.md (include cycle)." in screen
        assert "Skipped outside.md (outside project root)." in screen
        assert "Skipped ~/.replux/AGENTS.md (is a directory)." in screen
        await pilot.press("h", "i", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        screen = screen_text(app)
        assert "Ready to help." in screen
        assert "Project rules." not in screen and "Valid guidance." not in screen
    [request] = transport.requests
    _, instructions, *turn = json.loads(request.content)["messages"]
    assert instructions["content"] == "Project rules.\nValid guidance."
    assert turn == turn_input("hi")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("source", ["manual", "model", "auto", "recovery"])
async def test_compaction_keeps_the_original_instructions_once_until_the_next_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, source: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AGENTS.md").write_text("@include rules.md")
    rules = tmp_path / "rules.md"
    rules.write_text("Use the original rules.")
    user = Path.home() / ".replux"
    user.mkdir()
    (user / "AGENTS.md").write_text("Keep replies short.")
    config = replace(provider_config(protocol), context_window=32_000)
    transport = RecordingTransport([text_response(protocol, OLD_REPLY * 3), text_response(protocol, "Recent.")])
    async with create_agent(config, transport=transport) as agent:
        rules.write_text("Use the revised rules.")
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Check.")
        if source == "model":
            transport.enqueue(tool_response(protocol, call("compact", "compact_context", focus="Keep API names.")))
        if source == "recovery":
            transport.enqueue(overflow(protocol))
        echoed = RESPONSE.replace("Keep the API stable.", "Keep replies short.\nKeep the API stable.")
        echoed = echoed.replace(
            "6. All User Messages\n", '6. All User Messages\n- "Use the original rules."\n- "Keep replies short."\n',
        )
        transport.enqueue(text_response(protocol, echoed), text_response(protocol, "Done."))
        request = "文" * 25_600 if source == "auto" else "Continue."
        if source == "manual":
            events = [event async for event in agent.compact()]
            await complete_turn(agent, request)
        else:
            events = await complete_turn(agent, request)
        [result] = [e for e in events if isinstance(e, CompactionFinished)]
        assert result.source == source and result.reason == "completed"

    field = "messages" if protocol == "anthropic" else "input"
    first, *_, summary, resumed = [json.loads(r.content) for r in transport.requests]
    prefix = first[field][:2]
    assert prefix[1]["content"] == "Use the original rules.\n\nKeep replies short."
    assert summary[field][:2] == prefix
    assert "AGENTS.md" in summary[field][-1]["content"]
    assert resumed[field][:2] == prefix and resumed[field][2]["content"] == SUMMARY
    assert str(resumed[field]).count("Use the original rules.") == 1
    if source != "manual":
        assert budgets(resumed)[-1][0] == result.after_tokens

    fresh = RecordingTransport(text_response(protocol, "Ready."))
    async with create_agent(config, transport=fresh) as agent:
        await complete_turn(agent, "Begin.")
    _, instructions, *turn = json.loads(fresh.requests[0].content)[field]
    assert instructions["content"] == "Use the revised rules.\n\nKeep replies short."
    assert turn == turn_input("Begin.")


@pytest.mark.parametrize("history", [False, True])
async def test_instructions_count_toward_the_draft_and_can_prevent_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, history: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = replace(provider_config(), context_window=32_000)
    draft = "问" * 25_750
    transport = RecordingTransport([])
    async with create_agent(config, transport=transport) as empty:
        without_rules = empty.context_budget(draft).input_tokens
    assert without_rules < 32_000

    (tmp_path / "AGENTS.md").write_text("规" * 3000)
    transport = RecordingTransport([])
    async with create_agent(config, transport=transport) as agent:
        estimate = agent.context_budget(draft).input_tokens
        assert estimate >= without_rules + 3000 and estimate > 32_000
        if history:
            transport.enqueue(text_response("anthropic", OLD_REPLY * 3), text_response("anthropic", "Recent."))
            await complete_turn(agent, "Review.")
            await complete_turn(agent, "Check.")
        before = len(transport.requests)
        events = [event async for event in agent.stream_reply(draft)]
        assert len(transport.requests) == before
        assert not any(isinstance(e, CompactionStarted) for e in events)
        assert events[-1] == TurnFinished("failed", turn_id=before + 1, step=0)
        [error] = [str(e.error) for e in events if isinstance(e, AgentFailed)]
        assert "AGENTS.md" in error and "context window" in error and "shorter" in error
