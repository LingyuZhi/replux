"""Question panels, draft focus and Transcript recovery through the terminal."""

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
from textual.events import Paste
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.events import CompactionFinished, UserInputRequested
from replux.tools.request_user_input import Answer
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_request_user_input import FORMAT
from tests.test_sessions_ui import memory_response, submit
from tests.test_tool_batch import batch_events, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_empty_prompt_focuses_questions_but_an_answer_does_not_authorize_a_write(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        tool_response(protocol, write_call("write", "report", "{}")),
        text_response(protocol, "No file written."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="strict")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(90, 30)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Prepare a report."
        await pilot.press("enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Which format?" in screen and "1. Markdown (Recommended)" in screen
        assert "2. JSON" in screen and "3. Other…" in screen
        assert "Easy to review." in screen and "Easy to parse." in screen
        assert "Allow once" not in screen and app.focused is not prompt
        assert len(transport.requests) == 1

        await pilot.press("2")
        assert len(transport.requests) == 1 and "Which format?" in screen_text(app)
        await pilot.press("enter")
        await pilot.pause()
        assert "Allow once" in screen_text(app) and "Target: report" in screen_text(app)
        assert not Path("report").exists()
        [(_, answer)] = result_pairs(protocol, transport.requests[1])
        assert answer["details"]["data"]["answers"][0]["answer"] == "JSON"
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert "No file written." in screen_text(app) and not Path("report").exists()
        assert app.focused is prompt


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_keeps_the_draft_while_editing_a_group_of_answers(protocol: str) -> None:
    scope = {
        "question": "Which files?",
        "options": [{"label": "All", "description": "Complete coverage."}],
    }
    ask = call("ask", "request_user_input", questions=[FORMAT, scope])
    request = ControlledSSE(batch_events(protocol, (ask,)), gate_after=0)
    transport = RecordingTransport([request, text_response(protocol, "Ready to plan.")])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(90, 32)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan Prepare a report."
        await pilot.press("enter")
        await asyncio.wait_for(request.blocked.wait(), 3)
        await pilot.press(*"draft", "left")
        caret = prompt.cursor_location
        request.release.set()
        await pilot.pause()
        assert "Tab to answer" in screen_text(app) and app.focused is prompt
        await pilot.press("enter")
        assert len(transport.requests) == 1 and prompt.text == "draft" and app.focused is prompt
        await pilot.press("tab")
        assert "Question 1/2" in screen_text(app) and "Which format?" in screen_text(app)
        await pilot.press("enter")
        assert "Question 2/2" in screen_text(app) and "Which files?" in screen_text(app)
        await pilot.press("left", "down", "tab", *"Use v2")
        assert "Use v2" in screen_text(app)
        await pilot.press("enter")
        assert "Question 2/2" in screen_text(app)
        await pilot.press("2", "enter", *"src 12")
        assert "src 12" in screen_text(app) and len(transport.requests) == 1
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert app.focused is prompt and prompt.text == "draft" and prompt.cursor_location == caret
        assert agent.mode == "plan" and "Ready to plan." in screen_text(app)
        assert len(transport.requests) == 2
        [(_, result)] = result_pairs(protocol, transport.requests[1])
        assert result["details"]["data"]["answers"] == [
            {"question": "Which format?", "answer": "JSON", "note": "Use v2"},
            {"question": "Which files?", "answer": "src 12", "note": ""},
        ]


async def test_number_keys_can_highlight_a_two_digit_choice_without_submitting() -> None:
    question = {
        "question": "Which file?",
        "options": [{"label": f"File {i}", "description": "Preview."} for i in range(1, 12)],
    }
    transport = RecordingTransport([
        tool_response("anthropic", call("ask", "request_user_input", questions=[question])),
        text_response("anthropic", "Recorded."),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model=provider_config().model)
    async with app.run_test(size=(72, 26)) as pilot:
        await pilot.press("a", "enter", "1", "0")
        assert "10. File 10" in screen_text(app) and len(transport.requests) == 1
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        [(_, result)] = result_pairs("anthropic", transport.requests[1])
        assert result["details"]["data"]["answers"][0]["answer"] == "File 10"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_pasting_multiline_notes_and_free_text_keeps_every_line(protocol: str) -> None:
    second = {**FORMAT, "question": "Which output files?"}
    transport = RecordingTransport([
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT, second])),
        text_response(protocol, "Recorded."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(56, 24)) as pilot:
        await pilot.press("a", "enter", "tab")
        app.post_message(Paste("Keep keys\n  in order."))
        await pilot.pause()
        assert "in order." in screen_text(app)
        await pilot.press("enter", "end", "enter")
        app.post_message(Paste("src/a\nsrc/b\nsrc/c"))
        await pilot.pause()
        assert "src/c" in screen_text(app) and len(transport.requests) == 1
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        [(_, result)] = result_pairs(protocol, transport.requests[1])
        first, last = result["details"]["data"]["answers"]
        assert first["note"] == "Keep keys\n  in order."
        assert last["answer"] == "src/a\nsrc/b\nsrc/c"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_command_candidates_take_priority_then_escape_skips_all_questions(protocol: str) -> None:
    ask = call("ask", "request_user_input", questions=[FORMAT, {**FORMAT, "question": "Backup format?"}])
    request = ControlledSSE(batch_events(protocol, (ask,)), gate_after=0)
    transport = RecordingTransport([request, text_response(protocol, "Proceeding without answers.")])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(56, 24)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Plan exports."
        await pilot.press("enter")
        await asyncio.wait_for(request.blocked.wait(), 3)
        await pilot.press("/", "s", "t")
        request.release.set()
        await pilot.pause()
        await pilot.press("tab", "escape")
        assert prompt.has_focus and prompt.text == "/status"
        assert "Tab to answer" in screen_text(app)
        await pilot.press("tab", "enter", "tab", *"partial")
        assert "Question 2/2" in screen_text(app) and len(transport.requests) == 1
        await pilot.press("escape")
        await pilot.pause()
        assert prompt.has_focus and prompt.text == "/status"
        assert "Proceeding without answers." in screen_text(app)
        assert len(transport.requests) == 2
        [(key, result)] = result_pairs(protocol, transport.requests[1])
        assert key == "ask" and result["status"] == "skipped" and "No answers" in result["output"]
        assert b"partial" not in transport.requests[1].content
        [turn] = agent.session.read_turns()
        assert turn.reason == "completed" and len(turn.steps) == 2


async def test_queuing_compaction_keeps_the_pending_question_visible_until_the_user_answers() -> None:
    ask = call("ask", "request_user_input", questions=[FORMAT])
    request = ControlledSSE(batch_events("anthropic", (ask,)), gate_after=0)
    transport = RecordingTransport([request, text_response("anthropic", "Ready.")])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Prepare a report."
        await pilot.press("enter")
        await asyncio.wait_for(request.blocked.wait(), 3)
        prompt.text = "/compact"
        request.release.set()
        await pilot.pause()
        await pilot.press("enter")
        assert "Tab to answer" in screen_text(app) and "Compaction queued" in screen_text(app)
        assert prompt.has_focus and not prompt.text and len(transport.requests) == 1
        await pilot.press("tab", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        assert "Compaction skipped" in screen_text(app) and "Ready." in screen_text(app)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_ctrl_c_cancels_the_turn_and_keeps_the_executed_calls_for_the_next_turn(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, write_call("write", "report", "draft")),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "Next task."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Start a report."
        await pilot.press("enter")
        await pilot.pause()
        assert "Which format?" in screen_text(app) and Path("report").read_text() == "draft"
        await pilot.press("tab", *"not submitted", "ctrl+c")
        with suppress(WorkerCancelled):
            await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert "Cancelled after" in screen_text(app) and "Waiting for answers" not in screen_text(app)
        assert prompt.has_focus and agent.is_idle and len(transport.requests) == 2
        [turn] = agent.session.read_turns()
        assert turn.reason == "cancelled" and turn.committed

        prompt.text = "Continue."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        assert "Next task." in screen_text(app)
        request = transport.requests[2]
        assert b"not submitted" not in request.content
        assert [(key, result["status"]) for key, result in result_pairs(protocol, request)] == [
            ("write", "success"), ("ask", "cancelled"),
        ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_resume_after_compaction_displays_questions_answers_and_notes_without_asking_again(protocol: str) -> None:
    config = provider_config(protocol)
    previous = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "Format chosen."),
        text_response(protocol, RESPONSE),
        memory_response(protocol),
    ])
    async with create_agent(config, transport=previous) as agent:
        await complete_turn(agent, "Inspect the project.")
        async with asyncio.timeout(5):
            async for event in agent.stream_reply("Prepare a report."):
                if isinstance(event, UserInputRequested):
                    event.request.submit([Answer("JSON", "Keep [v2] keys.")])
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        await agent.extract_memories()
        assert b"Keep [v2] keys." in previous.requests[-1].content
    resumed = RecordingTransport(text_response(protocol, "Ready."))
    app = RepluxApp(create_agent(config, transport=resumed), model=config.model)
    async with app.run_test(size=(96, 32)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Context compacted" in screen and "Format chosen." in screen
        assert "Which format?" in screen and "JSON" in screen and "Keep [v2] keys." in screen
        assert "Waiting for answers" not in screen and "Tab to answer" not in screen
        assert not resumed.requests
        await submit(app, pilot, "Continue.")
        assert len(resumed.requests) == 1 and "Ready." in screen_text(app)
