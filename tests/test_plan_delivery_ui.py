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
from tests.test_plan_delivery import PLAN, PLAN_RESPONSE, final_only_reply, fragmented_reply, plan_tool_events
from tests.tui_support import screen_text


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
