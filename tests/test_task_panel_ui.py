"""Observe delegated work through the terminal without changing the Conversation."""

import asyncio
from pathlib import Path

import httpx2 as httpx
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages
from tests.test_background_tasks import background, start_pair
from tests.test_investigations import FACT
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_request_user_input import FORMAT
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text, widget_rows


async def test_shortcut_during_generation_keeps_the_draft_and_tracks_same_role_tasks_while_open() -> None:
    first = ControlledSSE(reply_events(text="First result."), gate_after=0)
    second = ControlledSSE(reply_events(text="Second result."), gate_after=0)
    parent = ControlledSSE(reply_events(text="Started both."), gate_after=2)

    def respond(request: httpx.Request) -> ControlledSSE:
        goal = request_messages("anthropic", request)[-1]["content"]
        if goal == "Inspect formats.":
            return first
        if goal == "Inspect options.":
            return second
        return parent

    transport = RecordingTransport([
        tool_response("anthropic", background("formats"), background("options")), respond, respond, respond,
        text_response("anthropic", "Second result received."),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 34)) as pilot, asyncio.timeout(8):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Start both."
        await pilot.press("enter")
        await parent.blocked.wait()
        prompt.text = "Next question"
        await pilot.press("end", "left", "left")
        cursor = prompt.cursor_location
        await pilot.pause(0.25)
        assert "2 tasks" in " ".join(widget_rows(app, "#statusline"))
        await pilot.press("ctrl+t")
        screen = screen_text(app)
        assert "Tasks" in screen and "2 active" in screen and "1/100 Steps" in screen
        assert "Inspect formats." in screen and "Inspect options." in screen
        assert "Main agent" in screen and "Subagents" in screen and "Overall" in screen
        await pilot.press("down", "enter")
        screen = screen_text(app)
        assert "Inspect options." in screen and "Inspect formats." not in screen
        assert "Turn 1" in screen and "Tool Call options" in screen and "Generating" in screen
        second.release.set()
        parent.release.set()
        await app.workers.wait_for_complete()
        await pilot.pause(0.25)
        assert "Second result." in screen_text(app) and "completed" in screen_text(app)
        await pilot.press("escape")
        assert "1 active" in screen_text(app) and "Inspect formats." in screen_text(app)
        await pilot.press("escape")
        assert first.blocked.is_set() and not first.closed and "Started both." in screen_text(app)
        assert prompt.has_focus and prompt.text == "Next question" and prompt.cursor_location == cursor
        assert "1 task" in " ".join(widget_rows(app, "#statusline"))
        while "Second result received." not in screen_text(app):
            await pilot.pause()
        await app.workers.wait_for_complete()
        assert len(transport.requests) == 5 and transport.requests[-1].content.count(b"Second result.") == 1
        await pilot.press("ctrl+t", "escape")
        assert prompt.has_focus and prompt.text == "Next question" and prompt.cursor_location == cursor
        prompt.clear()
        await submit(app, pilot, "/tasks")
        assert "1 active" in screen_text(app)
        await pilot.press("escape")
        assert prompt.has_focus and not prompt.text
        assert len(transport.requests) == 5
        assert [t.user_input for t in agent.session.read_turns()] == ["Start both.", None]


async def test_taskinfo_shows_the_saved_report_tool_activity_and_provider_totals_without_rebilling() -> None:
    Path("source.csv").write_text("name,price")
    read = batch_events("anthropic", (read_call("lookup", "source.csv"),))
    read[0]["message"]["usage"].update(cache_read_input_tokens=0, cache_creation_input_tokens=3)
    read[-2]["usage"].update(cost=0)
    report = reply_events(text="Two columns found.")
    report[0]["message"]["usage"].update(cache_read_input_tokens=5)
    transport = RecordingTransport([
        tool_response("anthropic", call("count", "agent", subagent_type="general-purpose", prompt="Count fields.")),
        ControlledSSE(read), ControlledSSE(report), text_response("anthropic", "Done."),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(105, 36)) as pilot:
        await submit(app, pilot, "Count the fields.")
        [(_, result)] = result_pairs("anthropic", transport.requests[-1])
        task_id = result["details"]["task_id"]
        for _ in range(2):
            await submit(app, pilot, f"/taskinfo {task_id}")
            screen = screen_text(app)
            for value in (
                task_id, "Count fields.", "foreground", "general-purpose", "completed", "2/100 Steps",
                "Turn 1", "Tool Call count", "custom-model-20261001", "Permissions", "default", "Started", "Ended",
                "lookup", "read_file", "source.csv", "name,price", "success", "Two columns found.",
                "2 requests", "2 Steps", "1 tool call", "Input 30 + ?", "Output 25", "Cache read 5",
                "Cache write 3 + ?", "Cost 0 + ?", "decision",
            ):
                assert value in screen, screen
            await pilot.press("escape")
            assert app.query_one("#prompt", TextArea).has_focus
        await submit(app, pilot, "/tasks")
        screen = screen_text(app)
        assert "Overall · 4 requests" in screen and "Input 52" in screen and "Cost —" in screen
        assert len(transport.requests) == 4 and len(agent.session.read_turns()) == 1


async def test_stopping_an_investigation_leaves_the_main_question_and_answer_selection_intact() -> None:
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", FACT), worker,
        tool_response("anthropic", call("format", "request_user_input", questions=[FORMAT])),
        text_response("anthropic", "Use JSON."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(90, 30)) as pilot, asyncio.timeout(8):
        app.query_one("#prompt", TextArea).text = "Check the format."
        await pilot.press("enter")
        while "Which format?" not in screen_text(app):
            await pilot.pause()
        await pilot.press("down")
        question = app.focused
        await pilot.press("ctrl+t", "x", "escape")
        assert worker.closed and app.focused is question and "Which format?" in screen_text(app)
        assert len(transport.requests) == 3
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        results = dict(result_pairs("anthropic", transport.requests[-1]))
        assert results["inspect"]["status"] == "cancelled"
        assert results["format"]["details"]["data"]["answers"][0]["answer"] == "JSON"


async def test_esc_restores_approval_but_stopping_the_task_withdraws_it() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type="general-purpose", prompt="Update CSV.")),
        tool_response("anthropic", write_call("change", "settings.csv", "new")),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 32)) as pilot, asyncio.timeout(8):
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Update settings."
        await pilot.press("enter")
        while "Allow once" not in screen_text(app):
            await pilot.pause()
        approval = app.focused
        await pilot.press("ctrl+t", "enter")
        screen = screen_text(app)
        assert "Waiting for approval" in screen and "write_file" in screen and "settings.csv" in screen
        await pilot.press("escape", "escape")
        assert app.focused is approval and "Allow once" in screen_text(app) and not Path("settings.csv").exists()
        await pilot.press("ctrl+t", "enter", "x")
        await pilot.pause(0.25)
        assert "cancelled" in screen_text(app) and "skipped" in screen_text(app)
        await pilot.press("escape", "escape")
        assert prompt.has_focus and "Allow once" not in screen_text(app)
        assert not Path("settings.csv").exists() and len(transport.requests) == 2


async def test_taskcancel_and_list_stop_target_only_the_selected_background_task() -> None:
    first, second = ControlledSSE(gate_after=0), ControlledSSE(gate_after=0)
    transport = start_pair("anthropic", first, second, text_response("anthropic", "Started."))
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(90, 26)) as pilot, asyncio.timeout(8):
        await submit(app, pilot, "Inspect both.")
        results = dict(pair for r in transport.requests for pair in result_pairs("anthropic", r))
        task_id = results["formats"]["details"]["task_id"]
        await submit(app, pilot, "/permission strict")
        await submit(app, pilot, f"/taskinfo {task_id}")
        assert "Permissions read-only · strict" in screen_text(app)
        await pilot.press("escape")
        first.release_close.clear()
        try:
            await submit(app, pilot, f"/taskcancel {task_id}")
            assert first.closing.is_set() and not second.closed
            await submit(app, pilot, "/tasks")
            screen = screen_text(app)
            assert "cancelling" in screen and "2 active" in screen and "cancelled" not in screen
        finally:
            first.release_close.set()
        await pilot.pause(0.25)
        assert "1 active" in screen_text(app) and "cancelled" in screen_text(app) and not second.closed
        assert "x stop" not in screen_text(app)
        await pilot.press("down")
        assert "x stop" in screen_text(app)
        await pilot.press("x")
        await pilot.pause(0.25)
        assert second.closed and "0 active" in screen_text(app)
        await pilot.press("escape")
        assert "0 tasks" in " ".join(widget_rows(app, "#statusline"))
        assert len(transport.requests) == 4 and len(agent.session.read_turns()) == 1


async def test_small_terminal_keeps_the_selected_task_visible_and_usage_accessible() -> None:
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("formats")), worker, text_response("anthropic", "Started."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(56, 15)) as pilot:
        await submit(app, pilot, "Inspect formats.")
        await submit(app, pilot, "/tasks")
        screen = screen_text(app)
        assert "Inspect formats." in screen and "1/100 Steps" in screen, screen
        await pilot.press("tab", "end")
        await pilot.wait_for_scheduled_animations()
        assert "Overall" in screen_text(app) and "Cost —" in screen_text(app)
        await pilot.press("escape")
        assert app.query_one("#prompt", TextArea).has_focus


async def test_task_model_follows_inline_skill_without_losing_the_first_request() -> None:
    install(Path(".replux/skills/format.md"), "name: format\ndescription: Format output.\nmodel: formatter")
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type="general-purpose", prompt="Format this.")),
        tool_response("anthropic", skill_call("style", "format")),
        text_response("anthropic", "Formatted."), text_response("anthropic", "Done."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(112, 34)) as pilot:
        await submit(app, pilot, "Format the report.")
        await pilot.press("ctrl+t", "enter")
        screen = screen_text(app)
        assert "Model formatter" in screen
        assert "1. decision · custom-model-20261001" in screen and "2. decision · formatter" in screen
