"""Plan text, streaming markers, and completion notices in the real TUI."""

import asyncio
from pathlib import Path

import httpx2 as httpx
import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.reply import ReplyMessage
from replux.tui import RepluxApp
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_manual_compaction import RESPONSE as COMPACTION_RESPONSE
from tests.test_permission_acceptance import text_response
from tests.test_plan_delivery import PLAN, PLAN_RESPONSE, final_only_reply, fragmented_reply, plan_tool_events
from tests.test_sessions_ui import submit
from tests.tui_support import screen_lines, screen_text, text_position


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_copy_plan_keeps_markdown_separate_from_the_surrounding_reply(protocol: str) -> None:
    body = "\n    keep_indent()\n\n**Steps**  \nRun this check.\n\n```python\nif ready:\n\tcheck()\n```\n\nDone.  \n"
    response = f"Before the plan.<plan>\n{body}\n</plan>After the plan."
    transport = RecordingTransport(ControlledSSE(reply_events(protocol, text=response)))
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(80, 40)) as pilot:
        await submit(app, pilot, "/plan Prepare a check")
        screen = screen_text(app)
        assert screen.count("Copy plan") == 1
        assert screen.count("keep_indent()") == screen.count("check()") == 1
        assert screen.index("Before the plan.") < screen.index("keep_indent()") < screen.index("After the plan.")
        await pilot.press("shift+tab", "enter")
        assert app.clipboard == body
        await pilot.press("tab")
        await submit(app, pilot, "/work")
        assert "Pending review" not in screen_text(app) and "Copy plan" in screen_text(app)
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        history = screen_text(app)
        assert "Work Mode" in history and "Implement" not in history
        assert history.index("Before the plan.") < history.index("keep_indent()") < history.index("After the plan.")
        app.copy_to_clipboard("")
        await pilot.click(offset=text_position(app, "Copy plan"))
        assert app.clipboard == body
        assert len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_only_the_latest_plan_is_pending_but_all_versions_remain_copyable(protocol: str) -> None:
    revised = PLAN.replace("notes.txt", "guide.txt")
    latest = PLAN.replace("notes.txt", "manual.txt")
    interrupted = reply_events(protocol, text="<plan>Interrupted revision.</plan>")
    transport = RecordingTransport([
        text_response(protocol, PLAN_RESPONSE), text_response(protocol, "The file is local."),
        text_response(protocol, f"<plan>{revised}</plan>"), text_response(protocol, f"<plan>{latest}</plan>"),
        text_response(protocol, "Check the file contents."), ControlledSSE(interrupted[:-1]),
        text_response(protocol, COMPACTION_RESPONSE), text_response(protocol, "No more changes."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 94)) as pilot:
        await submit(app, pilot, "/plan Update the notes")
        await submit(app, pilot, "Where are they?")
        screen = screen_text(app)
        assert screen.count("Pending review") == 1 and screen.count("Copy plan") == 1
        await submit(app, pilot, "Change the file.")
        await submit(app, pilot, "Revise the file again.")
        await submit(app, pilot, "How can I verify it?")
        await submit(app, pilot, "Try another revision.")
        await submit(app, pilot, "/compact")
        screen = screen_text(app)
        assert "Context compacted" in screen and "Failed after" in screen
        assert screen.count("Pending review") == 1 and screen.count("Copy plan") == 3
        assert screen.index("guide.txt") < screen.index("Pending review") < screen.index("manual.txt")
        assert screen.count("Interrupted revision.") == 1
        await pilot.press("shift+tab", "shift+tab", "enter")
        assert app.clipboard == revised
        await pilot.press("tab", "tab")
        await submit(app, pilot, "Any other changes?")
        request = transport.requests[-1].content
        assert request.count(latest.replace("\n", "\\n").encode()) == 1
        assert all(text not in request for text in (b"guide.txt", b"notes.txt", b"Interrupted revision."))

        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Work Mode" in screen and "Pending review" not in screen and "Implement" not in screen
        assert "Failed after" in screen and screen.count("Interrupted revision.") == 1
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
@pytest.mark.parametrize("boundary", ["open", "close"])
async def test_tui_hides_split_markers_and_completes_the_existing_plan_body(protocol: str, boundary: str) -> None:
    question = "Which file should the plan cover?"
    chunks = ("Review this proposal:\n<pl", "an>\n", PLAN, "\n</p", "lan>\nReady for review.")
    events = fragmented_reply(protocol, chunks)
    kind = "content_block_delta" if protocol == "anthropic" else "response.output_text.delta"
    deltas = [index for index, event in enumerate(events) if event["type"] == kind]
    pending = ControlledSSE(events, gate_after=deltas[0 if boundary == "open" else 3])
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text=question)), pending,
        ControlledSSE(reply_events(protocol, text="Keep reviewing.")),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(100, 50)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan"
        await pilot.press("enter")
        prompt.text = "make a plan"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        assert screen_text(app).count(question) == 1 and not app.query(".turn-status")
        prompt.text = "only notes.txt"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            await pilot.pause()
            screen = screen_text(app)
            assert screen.count("Review this proposal:") == 1
            assert "<pl" not in screen and "</p" not in screen
            assert not app.query(".plan-message") and not app.query(".turn-status")
            replies = list(app.query(ReplyMessage))
            assert len(replies) == 2
            streaming = replies[-1]
            pending.release.set()
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            await pilot.pause()
            assert app.query_one(".plan-message", ReplyMessage) is streaming
            assert streaming.query_one(".message-marker", Static).content == "Plan"
            assert len(app.query(ReplyMessage)) == 2 and len(app.query(".user-message")) == 2
            screen = screen_text(app)
            for text in ["Update the notes.", "Edit notes.txt.", "Read the updated file.", "Ready for review."]:
                assert screen.count(text) == 1
            assert "<plan>" not in screen and "</plan>" not in screen
            assert app.query_one("#mode", Static).content == "Plan Mode"
            assert app.query_one("#status", Static).content == "Ready"
            assert agent.mode == "plan" and len(transport.requests) == 2
            prompt.text = "keep discussing"
            await pilot.press("enter")
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            assert PLAN_RESPONSE.replace("\n", "\\n") in transport.requests[2].content.decode()
        finally:
            pending.release.set()
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("text,readable", [
    ("<plan>Keep this unfinished proposal.", ["Keep this unfinished proposal."]),
    ("Before an empty plan.<plan> \n\t </plan>After the empty plan.", ["Before an empty plan.", "After the empty plan."]),
    ("<plan></plan>", []),
    ("<plan>First proposal.</plan>Between.<plan>Second proposal.</plan>", ["First proposal.", "Between.", "Second proposal."]),
])
async def test_tui_preserves_invalid_plan_text_and_shows_one_english_notice(
    protocol: str, text: str, readable: list[str],
) -> None:
    transport = RecordingTransport(ControlledSSE(fragmented_reply(protocol, tuple(text))))
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 40)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan"
        await pilot.press("enter")
        prompt.text = "propose a plan"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=8)
        await pilot.pause()
        screen = screen_text(app)
        for body in readable:
            assert screen.count(body) == 1
        assert "<plan>" not in screen and "</plan>" not in screen
        assert not app.query(".plan-message")
        assert len(app.query(ReplyMessage)) == (1 if readable else 0) and len(app.query(".user-message")) == 1
        [notice] = list(app.query(".turn-status").results(Static))
        assert str(notice.content).startswith("No formal Plan was produced.")
        assert str(app.query_one(".turn-outcome", Static).content).startswith("Finished in ")
        assert app.query_one("#mode", Static).content == "Plan Mode"
        assert app.query_one("#status", Static).content == "Ready"
        assert agent.mode == "plan" and len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_displays_native_plan_when_there_were_no_text_deltas(protocol: str) -> None:
    transport = RecordingTransport(ControlledSSE(final_only_reply(protocol)))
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
        for body in ["Review this proposal:", "Update the notes.", "Edit notes.txt.", "Read the updated file.", "Ready for review."]:
            assert screen.count(body) == 1
        assert "<plan>" not in screen and "</plan>" not in screen
        assert agent.mode == "plan" and len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["request_error", "truncated", "cancelled"])
async def test_tui_interrupted_plan_keeps_process_text_and_the_real_end_reason(protocol: str, ending: str) -> None:
    events = reply_events(protocol, text="<plan>Keep these process notes.")
    kind = "content_block_delta" if protocol == "anthropic" else "response.output_text.delta"
    last_delta = max(index for index, event in enumerate(events) if event["type"] == kind)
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
        finally:
            pending.release.set()
            pending.release_close.set()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_plan_step_limit_preserves_process_text_without_formal_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("Only explore.", encoding="utf-8")
    transport = RecordingTransport([ControlledSSE(plan_tool_events(protocol)) for _ in range(EXPECTED_STEP_LIMIT)])
    agent = create_agent(provider_config(protocol), transport=transport)
    agent.switch_mode("plan")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one("#prompt", TextArea).text = "keep exploring"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        await pilot.pause()
        assert not app.query(".plan-message")
        assert len(app.query(ReplyMessage)) == EXPECTED_STEP_LIMIT and len(app.query(".user-message")) == 1
        screen = screen_text(app)
        assert "Intermediate proposal." in screen
        assert "Step limit reached" in screen and "No formal Plan" not in screen
        assert "<plan>" not in screen and "</plan>" not in screen
        assert str(app.query_one(".turn-outcome", Static).content).startswith("Stopped after ")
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
