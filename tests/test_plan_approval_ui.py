"""Review a delivered Plan and start implementation through the terminal."""

import asyncio
from contextlib import suppress
import json
from pathlib import Path

import pytest
from textual.containers import VerticalScroll
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages, turn_input
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN, plan_events, plan_response
from tests.test_request_user_input import FORMAT
from tests.test_sessions_ui import memory_response, submit
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text, text_position


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_review_is_idle_and_can_be_reopened_from_the_latest_plan(protocol: str) -> None:
    revision = PLAN.replace("notes.txt", "guide.txt")
    transport = RecordingTransport([
        plan_response(protocol), text_response(protocol, "It is a text file."), plan_response(protocol, revision),
        text_response(protocol, "Explicit task completed."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 72)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, "/plan Update the notes.")
        screen = screen_text(app)
        assert "Implement this plan?" in screen and "Implement plan" in screen
        assert "Implement in this session" in screen and "Clear context and implement in a new session" in screen
        assert "Continue planning" in screen and "Finished in" in screen
        assert agent.is_idle and not prompt.has_focus and len(transport.requests) == 1
        await pilot.press("tab")
        assert prompt.has_focus
        await submit(app, pilot, "/status")
        assert agent.session.meta.id in screen_text(app)
        await pilot.press("escape")
        assert "Implement this plan?" in screen_text(app)
        await pilot.click(offset=text_position(app, "Copy plan"))
        assert app.clipboard == PLAN
        await pilot.press("escape")
        assert prompt.has_focus and "Implement this plan?" not in screen_text(app)
        assert "Implement plan" in screen_text(app) and agent.mode == "plan"

        await pilot.press("shift+tab", "shift+tab", "enter")
        assert "Implement this plan?" in screen_text(app)
        await pilot.press("end", "enter")
        assert prompt.has_focus and len(transport.requests) == 1 and agent.mode == "plan"
        await submit(app, pilot, "What format is the file?")
        assert "Implement this plan?" not in screen_text(app) and "Implement plan" in screen_text(app)
        await submit(app, pilot, "Use guide.txt instead.")
        assert screen_text(app).count("Implement plan") == 1 and screen_text(app).count("Copy plan") == 2
        screen = screen_text(app)
        assert screen.index("notes.txt") < screen.index("Implement plan") < screen.index("Edit guide.txt.")
        await pilot.press("escape")
        await pilot.click(offset=text_position(app, "Implement plan"))
        assert "Implement this plan?" in screen_text(app) and len(transport.requests) == 3
        await pilot.press("escape")
        await submit(app, pilot, "/work Check the current file.")
        screen = screen_text(app)
        assert "Explicit task completed." in screen and "Implement plan" not in screen
        assert screen.count("Copy plan") == 2 and len(transport.requests) == 4
        assert agent.session.read_turns()[-1].user_input == "Check the current file."


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("new_session", [False, True], ids=["current", "new"])
async def test_implementation_uses_the_selected_context_and_work_permissions(protocol: str, new_session: bool) -> None:
    revision = PLAN + "\n\nKeep **Markdown**.  \n    Preserve indentation.\n"
    transport = RecordingTransport([
        tool_response(protocol, write_call("seed", "notes.txt", "Initial evidence.")),
        text_response(protocol, "Created the original."),
        tool_response(protocol, read_call("inspect", "notes.txt")),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        plan_response(protocol), plan_response(protocol, revision),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="strict")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(104, 70)) as pilot:
        original = agent.session
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, "/permission default")
        prompt.text = "Create the initial file."
        await pilot.press("enter")
        assert "Allow for session" in screen_text(app)
        await pilot.press("2")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        prompt.text = "/plan Explore before revising."
        await pilot.press("enter")
        await pilot.pause()
        assert "Which format?" in screen_text(app)
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.press("escape")
        await submit(app, pilot, "Keep the format and indentation.")
        assert "Implement this plan?" in screen_text(app) and "Plan Mode" in screen_text(app)
        assert len(transport.requests) == 6 and Path("notes.txt").read_text() == "Initial evidence."

        Path("AGENTS.md").write_text("New project instructions.")
        (original.project_directory / "memories.md").write_text("Long-term project note.")
        (Path.home() / ".replux/memories.md").write_text("Long-term user note.")
        if new_session:
            transport.enqueue(memory_response(protocol))
            await pilot.press("down")
        transport.enqueue(
            tool_response(protocol, write_call("update", "notes.txt", "Revised."), write_call("extra", "extra", "Other.")),
            text_response(protocol, "Updated the notes."),
        )
        await pilot.press("enter")
        await pilot.pause()
        assert agent.mode == "work" and agent.permission_mode == "default"
        assert (agent.session.meta.id != original.meta.id) == new_session
        assert "Implement plan" not in screen_text(app) and agent.pending_plan is None
        [request] = [r for r in transport.requests[6:] if "tools" in json.loads(r.content)]
        messages = request_messages(protocol, request)
        task = messages[-1]["content"]
        assert "implement" in task.lower() and messages[-3:] == turn_input(task)
        assert "write_file" in {tool["name"] for tool in json.loads(request.content)["tools"]}
        if new_session:
            assert task.endswith(revision) and task.count(revision) == 1
            environment, instructions, project, user = messages[:-3]
            assert environment != request_messages(protocol, transport.requests[0])[0]
            assert [item["content"] for item in (instructions, project, user)] == [
                "New project instructions.", "Long-term project note.", "Long-term user note.",
            ]
            assert b"Explore before revising." not in request.content and b"Initial evidence." not in request.content
            assert not native_calls(json.loads(request.content)) and not result_pairs(protocol, request)
            assert "Created the original." not in screen_text(app)
            assert original.read_turns()[-1].plan.text == revision
            assert "Target: notes.txt" in screen_text(app) and Path("notes.txt").read_text() == "Initial evidence."
            await pilot.press("1")
            await pilot.pause()
        else:
            assert b"Explore before revising." in request.content and b"Created the original." in request.content
            assert native_calls(json.loads(request.content))[-1] == ("proposal", "request_plan_approval", {"plan": revision})
            results = dict(result_pairs(protocol, request))
            assert results["inspect"]["output"] == "1\tInitial evidence."
            assert results["ask"]["details"]["data"]["answers"][0]["answer"] == "Markdown"
        assert Path("notes.txt").read_text() == "Revised." and "Target: extra" in screen_text(app)
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        assert not Path("extra").exists() and len(transport.requests) == 8 + int(new_session)
        turns = agent.session.read_turns()
        assert [turn.mode for turn in turns] == (["work"] if new_session else ["work", "plan", "plan", "work"])
        assert turns[-1].user_input == task and all(turn.reason == "completed" for turn in turns)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("new_session", [False, True], ids=["current", "new"])
async def test_approval_waits_for_queued_compaction_before_starting_once(protocol: str, new_session: bool) -> None:
    delivery = ControlledSSE(plan_events(protocol), gate_after=0)
    summary = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=2)
    transport = RecordingTransport([text_response(protocol, OLD_REPLY), delivery, summary])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(96, 36)) as pilot, asyncio.timeout(10):
        original = agent.session
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, "/plan Explore the project.")
        prompt.text = "Propose the change."
        await pilot.press("enter")
        await delivery.blocked.wait()
        prompt.text = "/compact Keep the evidence."
        await pilot.press("enter")
        delivery.release.set()
        await summary.blocked.wait()
        await pilot.pause()
        assert "Compacting context" in screen_text(app) and "Implement this plan?" in screen_text(app)
        assert original.read_turns()[-1].reason == "completed"
        await pilot.press("escape")
        await pilot.click(offset=text_position(app, "Implement plan"))
        assert "Implement this plan?" in screen_text(app)
        choice = "Clear context and implement" if new_session else "Implement in this session"
        await pilot.click(offset=text_position(app, choice))
        await pilot.press("enter")
        assert "Implement plan" not in screen_text(app) and "Implement this plan?" not in screen_text(app)
        assert agent.session.meta.id == original.meta.id and "Plan Mode" in screen_text(app)
        assert not agent.is_idle and len(transport.requests) == 3
        if new_session:
            transport.enqueue(memory_response(protocol))
        transport.enqueue(text_response(protocol, "Implementation complete."))
        summary.release.set()
        while app.is_busy:
            await pilot.pause()
        await pilot.pause()
        assert "Implementation complete." in screen_text(app)
        assert (original.meta.id != agent.session.meta.id) == new_session
        assert agent.mode == "work" and len(transport.requests) == 4 + int(new_session)
        [request] = [r for r in transport.requests[3:] if "tools" in json.loads(r.content)]
        if new_session:
            assert request_messages(protocol, request)[-1]["content"].endswith(PLAN)
        else:
            assert b"Review complete." in request.content
            assert native_calls(json.loads(request.content)) == [("proposal", "request_plan_approval", {"plan": PLAN})]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_draft_enter_discusses_the_plan_and_only_the_panel_can_approve_it(protocol: str) -> None:
    ask = call("ask", "request_user_input", questions=[FORMAT])
    question = ControlledSSE(batch_events(protocol, (ask,)), gate_after=0)
    review = ControlledSSE(plan_events(protocol), gate_after=0)
    transport = RecordingTransport([
        question, plan_response(protocol), text_response(protocol, "The file is local."), review,
        memory_response(protocol), text_response(protocol, "All done."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(56, 30)) as pilot, asyncio.timeout(10):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan Prepare a change."
        await pilot.press("enter")
        await question.blocked.wait()
        prompt.text = "Where is the file?"
        await pilot.press("left")
        caret = prompt.cursor_location
        question.release.set()
        await pilot.pause()
        assert "Tab to answer" in screen_text(app) and prompt.has_focus
        await pilot.press("enter")
        assert len(transport.requests) == 1 and prompt.has_focus
        await pilot.press("tab", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert prompt.has_focus and prompt.text == "Where is the file?" and prompt.cursor_location == caret
        assert "Tab to review plan" in screen_text(app) and "Implement this plan?" not in screen_text(app)
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        assert request_messages(protocol, transport.requests[-1])[-3:] == turn_input("Where is the file?", "plan")
        assert "Implement this plan?" not in screen_text(app) and "Plan Mode" in screen_text(app)

        prompt.text = "Go ahead and implement it."
        await pilot.press("enter")
        await review.blocked.wait()
        await pilot.press("/", "s", "t")
        review.release.set()
        await app.workers.wait_for_complete()
        await pilot.press("tab")
        assert prompt.has_focus and prompt.text == "/status" and "Tab to review plan" in screen_text(app)
        await pilot.press("escape", "left", "tab")
        assert not prompt.has_focus and "Implement this plan?" in screen_text(app)
        await pilot.press("escape")
        assert prompt.has_focus and prompt.text == "/status" and prompt.cursor_location == (0, 6)
        assert agent.mode == "plan" and len(transport.requests) == 4
        reminder = request_messages(protocol, transport.requests[-1])[-2]["content"]
        assert "trade-offs" in reminder and "ordinary follow-up" in reminder
        assert "self-contained" in reminder and "request_plan_approval again" in reminder
        assert "cannot switch" in reminder
        await pilot.click(offset=text_position(app, "Implement plan"))
        assert "Implement this plan?" in screen_text(app)
        await pilot.press("down", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "All done." in screen_text(app) and "Work Mode" in screen_text(app)
        assert prompt.has_focus and prompt.text == "/status" and prompt.cursor_location == (0, 6)
        assert b"/status" not in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelling_implementation_retains_the_write_without_reopening_review(protocol: str) -> None:
    partial = "Unfinished implementation summary."
    events = reply_events(protocol, text=partial)
    delta = "content_block_delta" if protocol == "anthropic" else "response.output_text.delta"
    stream = ControlledSSE(events, gate_after=next(i for i, event in enumerate(events) if event["type"] == delta))
    transport = RecordingTransport([
        plan_response(protocol), tool_response(protocol, write_call("write", "notes.txt", "Saved.")), stream,
        text_response(protocol, "The write succeeded."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="acceptEdits")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(96, 44)) as pilot, asyncio.timeout(10):
        await submit(app, pilot, "/plan Update the notes.")
        await pilot.press("enter")
        await stream.blocked.wait()
        await pilot.pause()
        assert partial in screen_text(app)
        await pilot.press("ctrl+c")
        with suppress(WorkerCancelled):
            await app.workers.wait_for_complete()
        await pilot.pause()
        screen = screen_text(app)
        assert "Cancelled after" in screen and "Work Mode" in screen
        assert "Implement plan" not in screen and "Copy plan" in screen
        assert agent.session.read_turns()[-1].reason == "cancelled" and Path("notes.txt").read_text() == "Saved."
        await submit(app, pilot, "What changed?")
        assert len(transport.requests) == 4 and partial.encode() not in transport.requests[-1].content
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["write"]["status"] == "success" and "notes.txt" in results["write"]["output"]


@pytest.mark.parametrize("new_session", [False, True], ids=["current", "new"])
async def test_another_window_revising_the_plan_invalidates_the_open_review(new_session: bool) -> None:
    config = provider_config()
    transport = RecordingTransport(plan_response("anthropic"))
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 44), notifications=True) as pilot:
        await submit(app, pilot, "/plan Update the notes.")
        original = agent.session.meta.id
        revised = PLAN.replace("notes.txt", "guide.txt")
        async with create_agent(config, transport=RecordingTransport(plan_response("anthropic", revised))) as other:
            other.switch_session(original)
            other.switch_mode("plan")
            await complete_turn(other, "Update the guide instead.")
        if new_session:
            await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Session changed elsewhere" in screen and "Copy plan" in screen
        assert "Implement plan" not in screen and "Implement this plan?" not in screen
        assert agent.session.meta.id == original and agent.mode == "plan" and agent.pending_plan is None
        assert len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_approval_supplies_the_full_plan_when_another_window_released_it_before_compaction(protocol: str) -> None:
    config = provider_config(protocol)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), plan_response(protocol), text_response(protocol, "Read it back."),
        text_response(protocol, RESPONSE), text_response(protocol, "Implemented."),
    ])
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 45)) as pilot:
        await submit(app, pilot, "/plan Inspect the project.")
        await submit(app, pilot, "Update the notes.")
        await pilot.press("escape")
        await submit(app, pilot, "How can I verify it?")
        async with create_agent(config, transport=RecordingTransport([])) as other:
            other.switch_session(agent.session.meta.id)
            other.switch_mode("plan")
        await submit(app, pilot, "/compact")
        assert "Context compacted" in screen_text(app)
        await pilot.click(offset=text_position(app, "Implement plan"))
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        request = transport.requests[-1]
        assert agent.mode == "work" and len(transport.requests) == 5
        assert request_messages(protocol, request)[-1]["content"].endswith(PLAN)


async def test_review_focus_reveals_the_selected_revision_when_reading_an_old_plan() -> None:
    revision = "# Revised goal\n\n" + "Read each step.\n\n" * 22 + "Verify the guide."
    transport = RecordingTransport([
        plan_response("anthropic"), text_response("anthropic", OLD_REPLY), plan_response("anthropic", revision),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(88, 36)) as pilot:
        await submit(app, pilot, "/plan Update the notes.")
        await pilot.press("escape")
        await submit(app, pilot, "Explain the first step.")
        app.query_one("#transcript", VerticalScroll).focus()
        await pilot.press("home")
        await pilot.wait_for_scheduled_animations()
        assert "Edit notes.txt." in screen_text(app)
        app.query_one("#prompt", TextArea).focus()
        await submit(app, pilot, "Plan the guide instead.")
        screen = screen_text(app)
        assert "Revised goal" in screen and "Edit notes.txt." not in screen
        assert "Implement this plan? · Turn 3" in screen and "Implement plan" in screen
        await pilot.press("pagedown", "pagedown", "pagedown")
        await pilot.wait_for_scheduled_animations()
        assert "Verify the guide." in screen_text(app) and len(transport.requests) == 3
