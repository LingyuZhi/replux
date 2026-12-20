"""Mode, Turn and Conversation boundaries with active tasks in the terminal."""

import asyncio
import json
from pathlib import Path

import httpx2 as httpx
import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config
from tests.test_background_tasks import background
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_plan_delivery import PLAN, plan_response
from tests.test_run_command import command_call, process_state, wait_for_text
from tests.test_sessions_ui import memory_response, submit
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.tui_support import screen_text, text_position


@pytest.mark.parametrize("handoff", [False, True])
async def test_ctrl_c_joins_only_this_turns_workers_and_quit_stops_the_older_task(handoff: bool) -> None:
    old, foreground = ControlledSSE(gate_after=0), ControlledSSE(gate_after=0)

    def respond(request: httpx.Request) -> ControlledSSE:
        if b"Inspect process." in request.content:
            return tool_response("anthropic", command_call("run", "echo $$ > pid && exec sleep 30"))
        return foreground

    transport = RecordingTransport([
        tool_response("anthropic", background("old")), old, text_response("anthropic", "Checking."),
        tool_response("anthropic", background("process", "general-purpose"),
                      call("now", "agent", subagent_type="general-purpose", prompt="Check implementation.")),
        respond, respond,
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(116, 40)) as pilot, asyncio.timeout(10):
        await submit(app, pilot, "Start the long investigation.")
        app.query_one("#prompt", TextArea).text = "Check the change."
        await pilot.press("enter")
        await foreground.blocked.wait()
        pid = int(await wait_for_text(Path("pid")))
        if handoff:
            parent = ControlledSSE(gate_after=0)
            transport.enqueue(parent)
            await pilot.press("escape")
            await parent.blocked.wait()
            assert not foreground.closed and not old.closed
            assert dict(result_pairs("anthropic", transport.requests[-1]))["now"]["details"]["status"] == "running"
        foreground.release_close.clear()
        try:
            await pilot.press("ctrl+c")
            await foreground.closing.wait()
            assert "Cancelling" in screen_text(app) and not old.closed
            while process_state(pid) != "dead":
                await asyncio.sleep(0.02)
        finally:
            foreground.release_close.set()
        await agent.wait_idle()
        await pilot.pause()
        assert foreground.closed and not old.closed
        await submit(app, pilot, "/tasks")
        screen = screen_text(app)
        assert "1 active" in screen and "Inspect old." in screen and screen.count("cancelled") == 2
        await pilot.press("escape", "ctrl+c")
    assert old.cancelled.is_set() and old.closed and transport.closed


async def test_plan_mode_waits_for_write_capabilities_even_while_workers_are_reading() -> None:
    install(Path(".replux/agents/reader.md"),
            "name: reader\ndescription: Read.\ntools: [read_file, edit_file]\ndisallowedTools: [edit_file]")
    install(Path(".replux/agents/check.md"), "name: check\ndescription: Check.\ntools: [run_command]")
    Path("notes").write_text("ready")
    reader, check, writer = (ControlledSSE(gate_after=0) for _ in range(3))

    def respond(request: httpx.Request) -> ControlledSSE:
        if b"general-purpose subagent" in request.content:
            if result_pairs("anthropic", request):
                return writer
            return tool_response("anthropic", read_call("inspect", "notes"))
        return text_response("anthropic", "Started.")

    transport = RecordingTransport([
        tool_response("anthropic", background("docs", "reader"), background("tests", "check"),
                      background("code", "general-purpose")),
        reader, check, respond, respond, respond,
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="acceptEdits")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(124, 36), notifications=True) as pilot, asyncio.timeout(8):
        await submit(app, pilot, "Check and update.")
        await writer.blocked.wait()
        launches = dict(pair for r in transport.requests for pair in result_pairs("anthropic", r) if pair[0] != "inspect")
        ids = {key: data["details"]["task_id"] for key, data in launches.items()}
        await submit(app, pilot, "/plan")
        screen = screen_text(app)
        warning = screen.partition("Cannot enter Plan Mode")[2]
        assert "Work Mode" in screen and "Wait" in warning and "cancel" in warning, screen
        assert ids["code"] in warning and ids["tests"] in warning and ids["docs"] not in warning, warning
        await submit(app, pilot, f"/taskcancel {ids['code']}")
        await submit(app, pilot, f"/taskcancel {ids['tests']}")
        await submit(app, pilot, "/plan")
        assert agent.mode == "plan" and "Plan Mode" in screen_text(app)
        assert writer.closed and check.closed and not reader.closed


@pytest.mark.parametrize("destination", ["clear", "resume", "delete"])
async def test_session_change_confirms_then_joins_workers_before_replacing_the_conversation(destination: str) -> None:
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 32)) as pilot, asyncio.timeout(10):
        previous = agent.session
        if destination == "resume":
            transport.enqueue(text_response("anthropic", "Previous answer."), memory_response())
            await submit(app, pilot, "Previous discussion.")
            await submit(app, pilot, "/new")
        original = agent.session
        transport.enqueue(tool_response("anthropic", background("fix", "general-purpose")),
                          worker, text_response("anthropic", "Started."))
        await submit(app, pilot, "Implement.")
        task_id = dict(result_pairs("anthropic", transport.requests[-1]))["fix"]["details"]["task_id"]
        await submit(app, pilot, "/clear" if destination == "clear" else "/session")
        if destination == "resume":
            await pilot.press("end", "enter")
        elif destination == "delete":
            await pilot.press("down", "tab", "end", "enter", "down", "enter")
        screen = screen_text(app)
        assert "Stop tasks" in screen and task_id in screen and "Inspect fix." in screen
        assert original.path.exists() and not worker.closing.is_set()
        if destination != "delete":
            transport.enqueue(memory_response())
        worker.release_close.clear()
        try:
            confirm = asyncio.create_task(pilot.press("down", "enter"))
            await worker.closing.wait()
            assert agent.session is original and original.path.exists()
        finally:
            worker.release_close.set()
        await confirm
        await pilot.pause()
        assert worker.closed and agent.session is not original and not agent.tasks.all
        assert original.path.exists() == (destination != "delete")
        if destination == "resume":
            assert agent.session.meta.id == previous.meta.id and "Previous answer." in screen_text(app)
        transport.enqueue(text_response("anthropic", "Current answer."))
        await submit(app, pilot, "Continue.")
        assert b"Inspect fix." not in transport.requests[-1].content
        assert b"<task-notification>" not in transport.requests[-1].content


async def test_new_session_implementation_keeps_the_review_until_stopping_tasks_is_confirmed() -> None:
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("evidence")), worker, plan_response("anthropic"),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 42)) as pilot, asyncio.timeout(10):
        original = agent.session
        await submit(app, pilot, "/plan Review the change.")
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Keep the draft."
        await pilot.press("down", "enter")
        assert "Stop tasks" in screen_text(app) and "Inspect evidence." in screen_text(app)
        await pilot.press("escape")
        assert agent.session is original and agent.pending_plan and not worker.closed
        assert "Implement this plan?" in screen_text(app) and prompt.text == "Keep the draft."

        def respond(request: httpx.Request) -> ControlledSSE:
            assert worker.closed
            if "tools" not in json.loads(request.content):
                return memory_response()
            return text_response("anthropic", "Implemented.")

        transport.enqueue(respond, respond)
        await pilot.press("down", "enter", "down", "enter")
        await app.workers.wait_for_complete()
        assert agent.session is not original and agent.mode == "work" and not agent.tasks.all
        assert "Implemented." in screen_text(app) and prompt.text == "Keep the draft."
        [implementation] = agent.session.read_turns()
        assert implementation.user_input is not None
        assert implementation.user_input.endswith(PLAN) and "Inspect evidence." not in implementation.user_input


async def test_abandoning_queued_implementation_restores_the_plan_card_after_compaction() -> None:
    worker = ControlledSSE(gate_after=0)
    delivery = plan_response("anthropic")
    delivery.gate_after = 0
    summary = text_response("anthropic", RESPONSE)
    summary.gate_after = 2
    transport = RecordingTransport([
        text_response("anthropic", OLD_REPLY), tool_response("anthropic", background("evidence")),
        worker, delivery, summary,
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 54)) as pilot, asyncio.timeout(10):
        await submit(app, pilot, "/plan Review the change.")
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Propose a change."
        await pilot.press("enter")
        await delivery.blocked.wait()
        prompt.text = "/compact"
        await pilot.press("enter")
        delivery.release.set()
        await summary.blocked.wait()
        await pilot.pause()
        await pilot.press("down", "enter")
        summary.release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Stop tasks" in screen_text(app)
        await pilot.press("escape", "escape")
        assert "Implement plan" in screen_text(app) and not worker.closed
        await pilot.click(offset=text_position(app, "Implement plan"))
        assert "Implement this plan?" in screen_text(app)
