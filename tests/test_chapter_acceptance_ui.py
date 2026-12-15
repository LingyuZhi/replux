"""Plan review and explicit implementation in one real application session."""

import asyncio
import json
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea

from replux.reply import ReplyMessage
from replux.tools import ToolRegistry
from replux.tools.request_plan_approval import RequestPlanApprovalTool
from replux.tools.run_command import RunCommandTool
from replux.tools.session import SessionDirectory
from replux.tools.write_file import WriteFileTool
from replux.tui import RepluxApp, ToolCallView
from tests.support import CONTEXT_BUDGET, SESSION_ENVIRONMENT, ControlledSSE, RecordingTransport, reply_events, turn_input
from tests.test_parallel_reads import ControlledRead
from tests.test_mcp_tool_calls import native_calls
from tests.test_plan_delivery import PLAN, plan_response
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs
from tests.test_tool_ui import statuses
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_one_conversation_explores_clarifies_reviews_and_explicitly_implements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    for path, content in (("notes.txt", "TODO\n"), ("reference.txt", "Reference\n"), ("after.txt", "After command\n")):
        (tmp_path / path).write_text(content, encoding="utf-8")
    monkeypatch.setenv("PLAN_FIXTURE", "notes.txt")
    monkeypatch.setenv("PLAN_PATTERN", "TODO")
    reader = ControlledRead(tmp_path, ("notes.txt", "reference.txt", "after.txt"))
    session = SessionDirectory()
    registry = ToolRegistry(session)
    for tool in (reader, RunCommandTool(tmp_path, session), WriteFileTool(tmp_path), RequestPlanApprovalTool()):
        registry.register(tool)
    question = "Which file should the plan cover?"
    plan_input = "<system-reminder>Work Mode</system-reminder>\nPlan a notes change."
    calls = (
        read_call("reused", "notes.txt"), read_call("reference", "reference.txt"),
        command_call("bash", 'cat <"$PLAN_FIXTURE" | grep -nF "${PLAN_PATTERN}" && wc -l <"$PLAN_FIXTURE" 2>&1'),
        read_call("after", "after.txt"),
    )
    write = ("reused", "write_file", ('{"path":"notes.txt","content":"Updated notes.\\n"}',))
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text=question)),
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(batch_events(protocol, (read_call("reused", "reference.txt"),))),
        plan_response(protocol),
        ControlledSSE(batch_events(protocol, (write, read_call("verify", "notes.txt")))),
        ControlledSSE(reply_events(protocol, text="Implemented the reviewed plan.")),
    ])
    agent = open_client(protocol, transport, registry)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 90)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        assert app.query_one("#mode", Static).content == "Work Mode"
        prompt.text = "/plan"
        await pilot.press("enter")
        assert app.query_one("#mode", Static).content == "Plan Mode"
        assert not transport.requests and not app.query(".user-message")
        prompt.text = plan_input
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert screen_text(app).count(question) == 1 and not app.query(".plan-message")
        assert app.query_one(".user", Static).content == plan_input and len(app.query(ReplyMessage)) == 1
        assert len(transport.requests) == 1 and agent.mode == "plan"

        prompt.text = "only notes.txt"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(reader.entered["reference.txt"].wait(), timeout=2)
            assert reader.active == reader.peak == 2
            prompt.text = "implementation draft"
            reader.release["reference.txt"].set()
            await asyncio.wait_for(reader.stopped["reference.txt"].wait(), timeout=2)
            await pilot.pause()
            assert statuses(app) == ["Running", "Success"]
            views = list(app.query(ToolCallView))
            assert views[1].query_one(".tool-output", Static).content == "1\tReference"
            reader.release["notes.txt"].set()
            await asyncio.wait_for(reader.entered["after.txt"].wait(), timeout=2)
            reader.release["after.txt"].set()
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=8)
            await pilot.pause()
            views = list(app.query(ToolCallView))
            assert statuses(app) == ["Success"] * 5
            assert [views[index].query_one(".tool-output", Static).content for index in (0, 1, 3, 4)] == [
                "1\tTODO", "1\tReference", "1\tAfter command", "1\tReference",
            ]
            command_output = str(views[2].query_one(".tool-output", Static).content)
            assert "1:TODO\n" in command_output and command_output.rstrip().endswith("1")
            assert len(app.query(".plan-message")) == 1
            plan_view = app.query_one(".plan-message", ReplyMessage)
            assert plan_view.query_one(".message-marker", Static).content == "Plan"
            assert len(app.query(".user-message")) == 2 and len(transport.requests) == 4
            assert prompt.text == "implementation draft" and agent.mode == "plan"
            screen = screen_text(app)
            for body in (question, "Update the notes.", "Edit notes.txt.", "Read the updated file."):
                assert screen.count(body) == 1
            assert "<plan>" not in screen and "</plan>" not in screen
            assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "TODO\n"
            await pilot.click(views[2].query_one(".tool-heading"))
            assert views[2].query_one(".tool-details").display
            assert "1:TODO" in screen_text(app)

            prompt.focus()
            prompt.text = "/work"
            await pilot.press("enter")
            await pilot.pause()
            assert app.query_one("#mode", Static).content == "Work Mode"
            assert len(transport.requests) == 4 and len(app.query(".user-message")) == 2
            assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "TODO\n"
            assert app.query_one(".plan-message", ReplyMessage) is plan_view

            prompt.text = "implement the reviewed plan"
            await pilot.press("enter")
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            await pilot.pause()
            assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "Updated notes.\n"
            views = list(app.query(ToolCallView))
            assert statuses(app) == ["Success"] * 7
            assert views[0].query_one(".tool-output", Static).content == "1\tTODO"
            assert views[4].query_one(".tool-output", Static).content == "1\tReference"
            assert views[-1].query_one(".tool-output", Static).content == "1\tUpdated notes."
            assert [body.content for body in app.query(".user").results(Static)] == [
                plan_input, "only notes.txt", "implement the reviewed plan",
            ]
            assert len(app.query(ReplyMessage)) == 6 and len(app.query(".turn-outcome")) == 3
            assert app.query_one(".plan-message", ReplyMessage) is plan_view
            assert screen_text(app).count("Implemented the reviewed plan.") == 1
            assert app.query_one("#status", Static).content == "Ready"
            assert agent.is_idle and len(transport.requests) == 6
            session_path = session.path
        finally:
            reader.release_all()
    assert transport.closed and len(list(session_path.glob("*.log"))) == 1
    for index, request in enumerate(transport.requests):
        body = json.loads(request.content)
        names = {tool["name"] for tool in body["tools"]}
        assert ("write_file" in names) == (index >= 4)
    context = json.loads(transport.requests[4].content)["messages" if protocol == "anthropic" else "input"]
    user_messages = [item for item in context if item.get("role") == "user" and isinstance(item["content"], str)]
    assert user_messages == [
        SESSION_ENVIRONMENT, *turn_input(plan_input, "plan"), *turn_input("only notes.txt", "plan"),
        CONTEXT_BUDGET, CONTEXT_BUDGET, *turn_input("implement the reviewed plan"),
    ]
    assert question in transport.requests[4].content.decode()
    proposal = native_calls(json.loads(transport.requests[4].content))[-1]
    assert proposal == ("proposal", "request_plan_approval", {"plan": PLAN})
    assert [call_id for call_id, _ in result_pairs(protocol, transport.requests[2])] == [
        "reused", "reference", "bash", "after",
    ]
