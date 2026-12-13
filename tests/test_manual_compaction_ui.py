"""Keyboard commands, Transcript and cancellation during idle compaction."""

import asyncio
import json
import re

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.reply import ReplyMessage
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, thinking_events
from tests.test_manual_compaction import RESPONSE
from tests.test_permission_acceptance import text_response
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_compacting_preserves_the_transcript_and_next_draft(protocol: str, cancel: bool) -> None:
    summary = thinking_events(text=RESPONSE) if protocol == "anthropic" else reply_events(protocol, text=RESPONSE)
    pending = ControlledSSE(summary, gate_after=len(summary) - 3)
    transport = RecordingTransport([
        text_response(protocol, "Earlier reply. " * 60), text_response(protocol, "Recent reply."),
        pending, text_response(protocol, "Continued."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 40)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        for task in ("Review the API.", "Review callers."):
            prompt.text = task
            await pilot.press("enter")
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        replies = list(app.query(ReplyMessage))
        prompt.text = "/compact" if cancel else "/compact  Preserve  API names"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), 2)
            await pilot.pause()
            assert "Compacting context…" in screen_text(app) and "Ctrl+C to cancel" in screen_text(app)
            assert "private draft" not in screen_text(app) and not app.query(".thinking")
            assert not prompt.text and not agent.is_idle
            prompt.text = "Continue with tests."
            if cancel:
                await pilot.press("ctrl+c")
            else:
                pending.release.set()
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        finally:
            pending.release.set()
        await pilot.pause()
        screen = screen_text(app)
        assert pending.closed and agent.is_idle and prompt.text == "Continue with tests."
        assert list(app.query(ReplyMessage)) == replies and len(app.query(".user-message")) == 2
        assert "Earlier reply." in screen and "Recent reply." in screen
        assert "private draft" not in screen and "Next Step" not in screen
        if cancel:
            assert pending.cancelled.is_set() and screen.count("Compaction cancelled.") == 1
        else:
            [(before, after)] = re.findall(r"Context compacted \(manual\) · ~(\d+) → ~(\d+) tokens", screen)
            assert int(before) > int(after)
            assert b"Preserve  API names" in transport.requests[-1].content
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert screen_text(app).count("Continued.") == 1
        assert len(transport.requests) == 4
        field = "messages" if protocol == "anthropic" else "input"
        for request in transport.requests:
            items = json.loads(request.content)[field]
            assert not any(
                item["content"].startswith("/compact")
                for item in items if item.get("role") == "user" and isinstance(item["content"], str)
            )
        assert (b"Earlier reply." in transport.requests[-1].content) == cancel


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_skipped_and_failed_commands_explain_the_outcome_without_a_reply(protocol: str) -> None:
    transport = RecordingTransport([
        text_response(protocol, "Earlier reply."), text_response(protocol, "Recent reply."),
        text_response(protocol, "<analysis>private draft</analysis>"),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(100, 35)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        for task in ("/compact", "Review.", "Check.", "/compact"):
            prompt.text = task
            await pilot.press("enter")
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        screen = screen_text(app)
        assert "Compaction skipped. No older Steps" in screen
        assert "Compaction failed." in screen and "nine-section summary" in screen
        assert "private draft" not in screen and "Context compacted" not in screen
        assert len(app.query(".user-message")) == len(app.query(ReplyMessage)) == 2
        assert len(transport.requests) == 3 and agent.is_idle
