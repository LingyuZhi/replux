"""Plan delivery and history in the real TUI."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.reply import ReplyMessage
from replux.tui import RepluxApp
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config
from tests.test_manual_compaction import RESPONSE as COMPACTION_RESPONSE
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_plan_delivery import (
    PLAN, final_only_plan, fragmented_reply, plan_events, plan_response, tool_with_text,
)
from tests.test_mcp_tool_calls import native_calls
from tests.test_tool_batch import read_call, result_pairs
from tests.test_sessions import records
from tests.test_sessions_ui import submit
from tests.tui_support import screen_lines, screen_text, text_position


def argument_gate(events: list[dict[str, Any]], piece: str) -> int:
    """Pause immediately after a specific fragment in either native stream."""
    return next(
        i for i, event in enumerate(events)
        if event.get("delta") == piece or event.get("delta") == {"type": "input_json_delta", "partial_json": piece}
    )


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_copy_plan_keeps_markdown_separate_from_the_surrounding_reply(protocol: str) -> None:
    body = "\n    keep_indent()\n\n**Steps**  \nRun this check.\n\n```python\nif ready:\n\tcheck()\n```\n\nDone.  \n"
    transport = RecordingTransport(ControlledSSE(plan_events(protocol, body, text="Before the plan.")))
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(80, 40)) as pilot:
        await submit(app, pilot, "/plan Prepare a check")
        screen = screen_text(app)
        assert screen.count("Copy plan") == screen.count("Before the plan.") == 1
        assert "request_plan_approval" not in screen and "plan=" not in screen
        assert screen.count("keep_indent()") == screen.count("check()") == 1
        assert screen.index("Before the plan.") < screen.index("keep_indent()")
        await pilot.press("shift+tab", "enter")
        assert app.clipboard == body
        await pilot.press("escape")
        await submit(app, pilot, "/work")
        assert "Pending review" not in screen_text(app) and "Copy plan" in screen_text(app)
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        history = screen_text(app)
        assert "Work Mode" in history and "Implement" not in history
        assert history.count("Copy plan") == history.count("Before the plan.") == history.count("keep_indent()") == 1
        assert "request_plan_approval" not in history and "plan=" not in history
        assert history.index("Before the plan.") < history.index("keep_indent()")
        app.copy_to_clipboard("")
        await pilot.click(offset=text_position(app, "Copy plan"))
        assert app.clipboard == body
        assert len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_only_the_latest_plan_is_pending_but_all_versions_remain_copyable(protocol: str) -> None:
    revised = PLAN.replace("notes.txt", "guide.txt")
    latest = PLAN.replace("notes.txt", "manual.txt")
    interrupted = plan_events(protocol, text="Interrupted revision.")
    transport = RecordingTransport([
        plan_response(protocol), text_response(protocol, "The file is local."),
        plan_response(protocol, revised), plan_response(protocol, latest),
        text_response(protocol, "Check the file contents."), ControlledSSE(interrupted[:-1]),
        text_response(protocol, COMPACTION_RESPONSE), text_response(protocol, "No more changes."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 118)) as pilot:
        await submit(app, pilot, "/plan Update the notes")
        await pilot.press("escape")
        await submit(app, pilot, "Where are they?")
        screen = screen_text(app)
        assert screen.count("Pending review") == 1 and screen.count("Copy plan") == 1
        await submit(app, pilot, "Change the file.")
        await pilot.press("escape")
        await submit(app, pilot, "Revise the file again.")
        await pilot.press("escape")
        await submit(app, pilot, "How can I verify it?")
        await submit(app, pilot, "Try another revision.")
        await submit(app, pilot, "/compact")
        screen = screen_text(app)
        assert "Context compacted" in screen and "Failed after" in screen
        assert screen.count("Pending review") == 1 and screen.count("Copy plan") == 3
        assert screen.index("guide.txt") < screen.index("Pending review") < screen.index("manual.txt")
        assert screen.count("Interrupted revision.") == screen.count("Plan draft") == 1
        assert screen.count("Edit notes.txt.") == 2
        buttons = [(line.index("Copy plan"), y) for y, line in enumerate(screen_lines(app)) if "Copy plan" in line]
        await pilot.click(offset=buttons[1])
        assert app.clipboard == revised
        app.query_one("#prompt", TextArea).focus()
        await submit(app, pilot, "Any other changes?")
        request = transport.requests[-1].content
        assert native_calls(json.loads(request)) == [("proposal", "request_plan_approval", {"plan": latest})]
        [(key, result)] = result_pairs(protocol, transport.requests[-1])
        assert key == "proposal" and result["status"] == "success"
        assert all(text not in request for text in (b"guide.txt", b"notes.txt", b"Interrupted revision."))

        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Work Mode" in screen and "Pending review" not in screen and "Implement" not in screen
        assert "Failed after" in screen and screen.count("Interrupted revision.") == 1
        assert screen.count("Plan draft") == 1 and screen.count("Edit notes.txt.") == 2
        assert agent.pending_plan is None
        buttons = [(line.index("Copy plan"), y) for y, line in enumerate(screen_lines(app)) if "Copy plan" in line]
        for button, body in zip(buttons, [PLAN, revised, latest], strict=True):
            await pilot.click(offset=button)
            assert app.clipboard == body
        app.query_one("#prompt", TextArea).focus()
        await submit(app, pilot, "/plan")
        assert "Pending review" not in screen_text(app) and agent.pending_plan is None
        assert len(transport.requests) == 8


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_streamed_plan_is_readable_before_delivery_and_copyable_only_afterwards(protocol: str) -> None:
    pieces = (
        '{"pl', 'an": "## Goal  ', '\\', 'nUpdate \\u65', '87\\u4ef6.  \\nKeep the format.\\n\\n',
        '```python\\n    print(\\', '"a\\\\', '\\\\b\\")\\n```\\n\\nVerify \\ud83d', '\\ude80."}',
    )
    body = '## Goal  \nUpdate 文件.  \nKeep the format.\n\n```python\n    print("a\\\\b")\n```\n\nVerify 🚀.'
    events = tool_with_text(protocol, ("proposal", "request_plan_approval", pieces), "Review this proposal.")
    pending = ControlledSSE(events, gate_after=argument_gate(events, pieces[-2]))
    transport = RecordingTransport([text_response(protocol, "Which file?"), pending])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="strict")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(100, 50)) as pilot:
        await submit(app, pilot, "/plan Make a plan")
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "only notes.txt"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            await pilot.pause()
            screen = screen_text(app)
            assert screen.count("Review this proposal.") == 1 and "Which file?" in screen
            assert screen.count("Plan draft") == screen.count("Update 文件.") == screen.count("Verify") == 1
            assert screen.index("Review this proposal.") < screen.index("Plan draft") < screen.index("Update 文件.")
            assert text_position(app, "Keep the format.")[1] == text_position(app, "Update 文件.")[1] + 1
            assert '    print("a\\\\b")' in screen
            for hidden in ('"plan"', "##", "```", "\\n", "\\u", "🚀", "Copy plan", "Pending review", "Implement"):
                assert hidden not in screen
            assert agent.pending_plan is None and not agent.is_idle
        finally:
            pending.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        screen = screen_text(app)
        for text in ("Review this proposal.", "Update 文件.", '    print("a\\\\b")', "Verify 🚀.", "Pending review", "Copy plan"):
            assert screen.count(text) == 1
        assert "Plan draft" not in screen and "request_plan_approval" not in screen and "Plan Mode" in screen
        assert agent.is_idle and len(transport.requests) == 2 and screen.count("Finished in") == 2
        await pilot.click(offset=text_position(app, "Copy plan"))
        assert app.clipboard == body


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_invalid_mixed_and_tagged_replies_leave_the_original_plan_pending(protocol: str) -> None:
    def assert_rejected_drafts(screen: str) -> None:
        assert screen.count("Plan draft") == 2 and screen.count("Plan not delivered") == 2
        assert screen.count("Invalid revision.") == screen.count("Mixed proposal.") == 1
        assert "Unrelated" not in screen and '"plan"' not in screen
        assert "Invalid arguments" in screen and "Exclusive tool batch" in screen

    transport = RecordingTransport([
        plan_response(protocol),
        tool_response(protocol, ("revision", "request_plan_approval", ('{"plan":"Invalid **revision**."', ',"extra":1}'))),
        tool_response(
            protocol, ("revision", "request_plan_approval", ('{"plan":"Mixed ', 'proposal."}')),
            ("read", "read_file", ('{"plan":"Unrelated ', 'argument."}')),
        ),
        text_response(protocol, "<plan>Just a reply.</plan>"),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 74)) as pilot:
        await submit(app, pilot, "/plan Prepare a plan.")
        await pilot.press("escape")
        await submit(app, pilot, "Reconsider.")
        screen = screen_text(app)
        assert screen.count("Pending review") == screen.count("Copy plan") == 1
        assert_rejected_drafts(screen)
        assert screen.count("Just a reply.") == 1 and screen.count("Finished in") == 2
        assert agent.pending_plan is not None and agent.pending_plan.text == PLAN
        assert len(transport.requests) == 4
        assert [item["error_code"] for _, item in result_pairs(protocol, transport.requests[-1])[1:]] == [
            "invalid_arguments", "exclusive_tool_batch", "exclusive_tool_batch",
        ]
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("Copy plan") == screen.count("Just a reply.") == 1
        assert_rejected_drafts(screen)
        assert "Pending review" not in screen and "History gap" not in screen


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_reopening_a_plan_without_the_turn_end_keeps_the_draft(protocol: str) -> None:
    transport = RecordingTransport(plan_response(protocol))
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 44)) as pilot:
        await submit(app, pilot, "/plan Prepare a plan.")
        await pilot.press("escape")
        directory = agent.session.path
        *archive, end = records(directory)
        assert end["type"] == "turn_end"
        (directory / "messages.jsonl").write_text("".join(json.dumps(row) + "\n" for row in archive))
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Interrupted before the Turn ended." in screen
        assert screen.count("Plan draft") == screen.count("Edit notes.txt.") == 1
        assert "Pending review" not in screen and "Copy plan" not in screen
        assert "Plan not delivered" not in screen and agent.pending_plan is None
        assert len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_displays_native_plan_when_there_were_no_text_deltas(protocol: str) -> None:
    transport = RecordingTransport(ControlledSSE(final_only_plan(protocol)))
    agent = create_agent(provider_config(protocol), transport=transport)
    agent.switch_mode("plan")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(100, 40)) as pilot:
        app.query_one("#prompt", TextArea).text = "propose a plan"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        screen = screen_text(app)
        assert len(app.query(".plan-message")) == 1 and len(app.query(ReplyMessage)) == 1
        assert len(app.query(".user-message")) == 1
        for body in ["Copy plan", "Update the notes.", "Edit notes.txt.", "Read the updated file."]:
            assert screen.count(body) == 1
        assert "request_plan_approval" not in screen and "plan=" not in screen
        assert agent.mode == "plan" and len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["request_error", "truncated", "cancelled"])
async def test_tui_interrupted_plan_keeps_process_text_and_the_real_end_reason(protocol: str, ending: str) -> None:
    pieces = ('{"plan":"## Partial proposal\\n', 'Keep **this line**.\\', 'nNot received."}')
    events = tool_with_text(protocol, ("revision", "request_plan_approval", pieces), "Keep these process notes.")
    last_delta = argument_gate(events, pieces[1])
    pending = ControlledSSE(
        events[:last_delta + 1], gate_after=last_delta if ending == "cancelled" else None,
        read_error=httpx.ReadTimeout("offline failure") if ending == "request_error" else None,
    )
    if ending == "cancelled":
        pending.release_close.clear()
    transport = RecordingTransport(pending)
    agent = create_agent(provider_config(protocol), transport=transport)
    agent.switch_mode("plan")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one("#prompt", TextArea).text = "propose a plan"
        try:
            await pilot.press("enter")
            if ending == "cancelled":
                await asyncio.wait_for(pending.blocked.wait(), timeout=2)
                await pilot.press("ctrl+c")
                await asyncio.wait_for(pending.closing.wait(), timeout=2)
                assert not app.query(".turn-outcome") and not agent.is_idle
                assert app.query_one("#status", Static).content == "Cancelling…"
                pending.release_close.set()
            try:
                await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            except WorkerCancelled:
                assert ending == "cancelled"
            await pilot.pause()
            screen = screen_text(app)
            assert screen.count("Keep these process notes.") == 1
            assert screen.count("Plan draft") == screen.count("Partial proposal") == screen.count("Keep this line.") == 1
            assert "Not received." not in screen and "Copy plan" not in screen and "Pending review" not in screen
            assert "<plan>" not in screen and "No formal Plan" not in screen
            assert not app.query(".plan-message")
            assert len(app.query(ReplyMessage)) == 1
            outcome = str(app.query_one(".turn-outcome", Static).content)
            assert outcome.startswith("Cancelled after " if ending == "cancelled" else "Failed after ")
            notices = [str(widget.content) for widget in app.query(".turn-status").results(Static)]
            if ending == "cancelled":
                assert not notices
            else:
                assert len(notices) == 1 and ("Request failed:" in notices[0] or "incomplete" in notices[0])
            assert app.query_one("#mode", Static).content == "Plan Mode"
            assert app.query_one("#status", Static).content == "Ready"
            assert agent.mode == "plan" and agent.is_idle and len(transport.requests) == 1
            await submit(app, pilot, "/session")
            await pilot.press("down", "enter")
            await pilot.pause()
            history = screen_text(app)
            assert outcome in history and history.count("Keep these process notes.") == 1
            assert history.count("Plan draft") == history.count("Partial proposal") == history.count("Keep this line.") == 1
            assert "Copy plan" not in history and "Pending review" not in history and "History gap" not in history
            assert agent.pending_plan is None and len(transport.requests) == 1
        finally:
            pending.release.set()
            pending.release_close.set()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("deliver", [True, False])
async def test_tui_last_step_only_completes_for_a_successful_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, deliver: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("Only explore.", encoding="utf-8")
    batch = tool_with_text(protocol, read_call("read", "notes.txt"), "Intermediate proposal.")
    steps = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    transport = RecordingTransport([*steps, plan_response(protocol) if deliver else ControlledSSE(batch)])
    agent = create_agent(provider_config(protocol), transport=transport)
    agent.switch_mode("plan")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one("#prompt", TextArea).text = "keep exploring"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        await pilot.pause()
        screen = screen_text(app)
        assert "Intermediate proposal." in screen
        assert ("Step limit reached" in screen) != deliver
        assert ("Finished in" if deliver else "Stopped after") in screen
        assert screen.count("Copy plan") == screen.count("Update the notes.") == int(deliver)
        assert "request_plan_approval" not in screen
        assert app.query_one("#mode", Static).content == "Plan Mode"
        assert app.query_one("#status", Static).content == "Ready"
        assert agent.mode == "plan" and len(transport.requests) == EXPECTED_STEP_LIMIT


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("text", ["An ordinary reply ending with <pla", "Another reply ending with </p"])
async def test_tui_flushes_a_literal_marker_prefix_at_the_end_of_an_ordinary_reply(protocol: str, text: str) -> None:
    transport = RecordingTransport(ControlledSSE(fragmented_reply(protocol, tuple(text))))
    agent = create_agent(provider_config(protocol), transport=transport)
    agent.switch_mode("plan")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one("#prompt", TextArea).text = "clarify the proposal"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert text in screen_text(app)
        assert not app.query(".plan-message") and not app.query(".turn-status")
