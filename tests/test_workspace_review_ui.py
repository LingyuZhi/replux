"""Read-only workspace reviews through the prompt and native model requests."""

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import subprocess

import pytest
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.llm import AgentMode
from replux.tui import RepluxApp
from tests.support import (
    EXPECTED_PLAN_TOOLS, ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages, turn_input,
)
from tests.test_edit_file import edit_call
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_plan_delivery import plan_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_sessions_ui import memory_response, submit
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", ["work", "plan"])
@pytest.mark.parametrize("draft", ["/review", "/ReVieW Check  None\n    and /work"], ids=["all", "focus"])
async def test_review_reads_current_changes_and_leaves_a_reply_in_the_same_conversation(
    protocol: str, mode: AgentMode, draft: str, main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    report = "lookup.py:2 returns None for a missing key. caller.py:1 then calls len(None) and raises TypeError."
    transport = RecordingTransport([
        *([plan_response(protocol)] if mode == "plan" else []),
        tool_response(protocol, read_call("untracked", "caller.py")),
        text_response(protocol, report), text_response(protocol, "Use an empty list as the default."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(120, 62)) as pilot:
        if mode == "plan":
            await submit(app, pilot, "/plan Prepare a plan.")
            await pilot.press("escape")
        session = agent.session
        pending = agent.pending_plan
        pinned = session.meta.pinned_plan_turn
        lookup = Path("lookup.py")
        lookup.write_text("def lookup(key):\n    return items.get(key, [])\n")
        subprocess.run(["git", "add", "lookup.py"], check=True)
        lookup.write_text("def lookup(key):\n    return items.get(key)\n")
        Path("caller.py").write_text("count = len(lookup(name))\n")
        await submit(app, pilot, draft)
        first, final = transport.requests[-2:]
        messages = request_messages(protocol, first)
        assert "lookup.py" not in messages[0]["content"]
        changes = messages[-3]["content"]
        assert "AM lookup.py" in changes and "?? caller.py" in changes
        assert "+    return items.get(key, [])" in changes
        assert "-    return items.get(key, [])" in changes and "+    return items.get(key)" in changes
        reminder = messages[-2]["content"]
        assert f"{mode.title()} Mode" in reminder and "read-only" in reminder
        for instruction in ("untracked", "file", "trigger", "impact"):
            assert instruction in reminder
        assert messages[-1]["content"] == draft
        for request in (first, final):
            tools = json.loads(request.content)["tools"]
            assert {tool["name"] for tool in tools} == {"read_file", "find_files", "search_content", "run_command"}
            command = next(tool for tool in tools if tool["name"] == "run_command")
            assert "read-only" in command["description"] and "one-time approval" not in command["description"]
        assert "len(lookup(name))" in dict(result_pairs(protocol, final))["untracked"]["output"]
        review = session.read_turns()[-1]
        assert review.mode == mode and review.reason == "completed" and review.user_input == draft
        assert review.reply == report and review.plan.text is None
        assert report in screen_text(app) and "Implement this plan?" not in screen_text(app)
        assert agent.session is session and agent.mode == mode and agent.permission_mode == "default"
        assert agent.pending_plan == pending and session.meta.pinned_plan_turn == pinned

        await submit(app, pilot, "How can I fix this?")
        follow_up = transport.requests[-1]
        assert report.encode() in follow_up.content
        assert request_messages(protocol, follow_up)[-3:] == turn_input("How can I fix this?", mode)
        names = {tool["name"] for tool in json.loads(follow_up.content)["tools"]}
        if mode == "plan":
            assert names == EXPECTED_PLAN_TOOLS and "Implement plan" in screen_text(app)
        else:
            assert {"write_file", "edit_file", "request_user_input"} <= names


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", ["work", "plan"])
async def test_review_refuses_writes_verification_and_interaction_even_when_permissions_are_bypassed(
    protocol: str, mode: AgentMode, main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    Path("notes.txt").write_text("Original")
    calls = [
        write_call("write", "new.txt", "Changed"),
        edit_call("edit", "notes.txt", [{"old_text": "Original", "new_text": "Changed"}]),
        command_call("redirect", "echo Changed > notes.txt"),
        command_call("check", "./verify.sh", purpose="Run a check."),
        call("ask", "request_user_input", questions=[FORMAT]),
        call("replace", "request_plan_approval", plan="Unexpected revision"),
    ]
    transport = RecordingTransport([
        *([plan_response(protocol)] if mode == "plan" else []),
        tool_response(protocol, command_call("status", "git status --short"), read_call("notes", "notes.txt")),
        *(tool_response(protocol, request) for request in calls),
        text_response(protocol, "No issues found."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 68)) as pilot:
        if mode == "plan":
            await submit(app, pilot, "/plan Plan a change.")
            await pilot.press("escape")
        pending = agent.pending_plan
        await submit(app, pilot, "/review")
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["notes"]["output"] == "1\tOriginal"
        for call_id, _, _ in calls:
            assert results[call_id]["status"] == "error"
            assert "review" in results[call_id]["output"].lower()
        assert Path("notes.txt").read_text() == "Original" and not Path("new.txt").exists()
        assert agent.pending_plan == pending and agent.mode == mode and agent.permission_mode == "bypassPermissions"
        screen = screen_text(app)
        assert "No issues found." in screen and "Unexpected revision" not in screen
        assert "Implement this plan?" not in screen and "Which format?" not in screen
        review = agent.session.read_turns()[-1]
        assert review.reply == "No issues found." and review.plan.text is None
        assert all(not step.plan_drafts for step in review.steps)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_resume_replays_a_partial_review_as_a_reply_without_repeating_the_reads(
    protocol: str, main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    report = "No defects found in notes.txt. I could not inspect data.bin because it is binary."
    transport = RecordingTransport([
        tool_response(protocol, command_call("status", "git status --short")),
        tool_response(protocol, read_call("notes", "notes.txt"), read_call("data", "data.bin")),
        text_response(protocol, report), memory_response(protocol),
    ])
    config = provider_config(protocol)
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(108, 44)) as pilot:
        await submit(app, pilot, "/plan")
        Path("notes.txt").write_text("First version")
        Path("data.bin").write_bytes(b"\x00\x01")
        await submit(app, pilot, "/review Check the data")
        changes, reminder = request_messages(protocol, transport.requests[0])[-3:-1]
        assert "could not inspect" in reminder["content"]
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["notes"]["output"] == "1\tFirst version" and results["data"]["error_code"] == "binary_file"
        assert report in screen_text(app)
        await agent.extract_memories()

    Path("notes.txt").write_text("New version")
    resumed = RecordingTransport(text_response(protocol, "The file was binary."))
    app = RepluxApp(create_agent(config, transport=resumed), model="test")
    async with app.run_test(size=(108, 44)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert report in screen and "Copy plan" not in screen and "Work Mode" in screen
        assert not resumed.requests
        await submit(app, pilot, "What was missing?")
    [request] = resumed.requests
    assert request_messages(protocol, request).count(changes) == 1
    assert request_messages(protocol, request).count(reminder) == 1
    assert dict(result_pairs(protocol, request)) == results
    assert report.encode() in request.content and b"New version" not in request.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", ["work", "plan"])
@pytest.mark.parametrize("ending", ["cancelled", "failed"])
async def test_interrupted_review_keeps_the_plan_and_restores_the_next_turn(
    protocol: str, mode: AgentMode, ending: str, main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    events = reply_events(protocol, text="Partial report")
    stream = ControlledSSE(events[:-1], gate_after=4 if ending == "cancelled" else None)
    transport = RecordingTransport([
        *([plan_response(protocol)] if mode == "plan" else []),
        tool_response(protocol, command_call("status", "git status --short")), stream,
        text_response(protocol, "Ready to discuss."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="acceptEdits")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(104, 48)) as pilot, asyncio.timeout(8):
        if mode == "plan":
            await submit(app, pilot, "/plan Plan a change.")
            await pilot.press("escape")
        pending = agent.pending_plan
        pinned = agent.session.meta.pinned_plan_turn
        app.query_one("#prompt", TextArea).text = "/review"
        await pilot.press("enter")
        if ending == "cancelled":
            await stream.blocked.wait()
            await pilot.press("ctrl+c")
            with suppress(WorkerCancelled):
                await app.workers.wait_for_complete()
        else:
            await app.workers.wait_for_complete()
        assert stream.closed and agent.is_idle and agent.session.read_turns()[-1].reason == ending
        assert agent.mode == mode and agent.permission_mode == "acceptEdits"
        assert agent.pending_plan == pending and agent.session.meta.pinned_plan_turn == pinned
        await submit(app, pilot, "Continue.")
        request = transport.requests[-1]
        assert "Partial report" in screen_text(app) and b"Partial report" not in request.content
        assert dict(result_pairs(protocol, request))["status"]["status"] == "success"
        assert request_messages(protocol, request)[-3:] == turn_input("Continue.", mode)
        names = {tool["name"] for tool in json.loads(request.content)["tools"]}
        assert "request_user_input" in names
        assert ("request_plan_approval" if mode == "plan" else "write_file") in names


async def test_review_respects_read_rules_without_offering_to_change_them(permission_project: Path) -> None:
    (permission_project / "review-draft.txt").write_text("Draft")
    read = read_call("draft", "review-draft.txt")
    transport = RecordingTransport([
        tool_response("anthropic", read, read_call("denied", "private.txt")),
        text_response("anthropic", "I could not inspect private.txt."),
        tool_response("anthropic", read), text_response("anthropic", "Skipped."),
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="default")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 40)) as pilot, asyncio.timeout(6):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/review"
        await pilot.press("enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Target: review-draft.txt" in screen and "Allow once" in screen and "Deny" in screen
        assert "Allow for session" not in screen and "Always allow" not in screen
        await pilot.press("1")
        await app.workers.wait_for_complete()
        results = dict(result_pairs("anthropic", transport.requests[-1]))
        assert results["draft"]["output"] == "1\tDraft"
        assert results["denied"]["details"]["denied_by"] == "rule"
        prompt.text = "Open the draft."
        await pilot.press("enter")
        await pilot.pause()
        assert "Allow for session" in screen_text(app) and "Always allow" in screen_text(app)
        await pilot.press("escape")
        await app.workers.wait_for_complete()


async def test_initial_review_distinguishes_a_denied_diff_from_a_truncated_diff(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("deny: ['run_command(git diff)']\n")
    transport = RecordingTransport(text_response("anthropic", "The unstaged diff was denied."))
    agent = create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        Path("large.txt").write_text("Beginning of the file\n" + "A line of text\n" * 5000 + "Last line\n")
        subprocess.run(["git", "add", "large.txt"], check=True)
        Path("large.txt").write_text("Unstaged content\n")
        await submit(app, pilot, "/review")
    [request] = transport.requests
    changes = request_messages("anthropic", request)[-3]["content"]
    assert "AM large.txt" in changes and "+Last line" in changes
    assert "Beginning of the file" not in changes and "log_path" in changes and "omitted" in changes
    assert "Unstaged content" not in changes and "permission_denied" in changes


async def test_strict_review_waits_for_permission_before_sending_the_staged_diff(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    transport = RecordingTransport([
        tool_response("anthropic", command_call("staged", "git diff --cached")),
        text_response("anthropic", "No defects found in the staged diff."),
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="strict")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 40)) as pilot, asyncio.timeout(6):
        Path("note.txt").write_text("Requires confirmation\n")
        subprocess.run(["git", "add", "note.txt"], check=True)
        app.query_one("#prompt", TextArea).text = "/review"
        await pilot.press("enter")
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        [first] = transport.requests
        changes = request_messages("anthropic", first)[-3]["content"]
        assert "skipped" in changes and "Requires confirmation" not in changes
        assert "Command: git diff --cached" in screen_text(app)
        await pilot.press("1")
        await app.workers.wait_for_complete()
        results = dict(result_pairs("anthropic", transport.requests[-1]))
        assert "+Requires confirmation" in results["staged"]["output"] and agent.permission_mode == "strict"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_failed_first_decision_keeps_the_review_in_the_transcript_only(
    protocol: str, main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text="Incomplete review")[:-1]), text_response(protocol, "Ready."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        Path("late.txt").write_text("New data")
        await submit(app, pilot, "/review")
        assert "Incomplete review" in screen_text(app) and agent.session.read_turns()[-1].reason == "failed"
        await submit(app, pilot, "Next.")
    first, following = transport.requests
    assert b"late.txt" in first.content
    assert b"late.txt" not in following.content and b"Incomplete review" not in following.content
    assert request_messages(protocol, following)[1:] == turn_input("Next.")


async def test_review_includes_staged_submodule_commits_and_changes_inside_the_checkout(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = main_checkout.parent / "project"
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    monkeypatch.chdir(project)
    transport = RecordingTransport([
        text_response("anthropic", "New library."), text_response("anthropic", "No issues found in lib."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test() as pilot:
        subprocess.run([
            "git", "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(main_checkout), "lib",
        ], check=True)
        await submit(app, pilot, "/review")
        added = request_messages("anthropic", transport.requests[0])[-3]["content"]
        assert "A  lib" in added and "+Subproject commit" in added
        subprocess.run([
            "git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "-c", "commit.gpgSign=false",
            "commit", "-qm", "Add library",
        ], check=True)
        Path("lib/note.txt").write_text("Staged note\n")
        subprocess.run(["git", "-C", "lib", "add", "note.txt"], check=True)
        Path("lib/note.txt").write_text("Updated note\n")
        Path("lib/extra.txt").write_text("Untracked\n")
        await submit(app, pilot, "/review")
    changes = request_messages("anthropic", transport.requests[1])[-3]["content"]
    assert "+Subproject commit" not in changes
    assert "lib" in changes and "AM note.txt" in changes and "?? extra.txt" in changes
    assert "+Staged note" in changes and "-Staged note" in changes and "+Updated note" in changes
