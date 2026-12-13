"""Compaction pause and context window recovery in the terminal."""

import asyncio
import re

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import RecordingTransport, provider_config
from tests.test_compaction_recovery import overflow
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_permission_acceptance import complete_turn, text_response
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_transcript_explains_the_pause_and_reports_window_recovery_once(protocol: str) -> None:
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent reply."),
        *(text_response(protocol, "Incomplete.") for _ in range(3)),
        text_response(protocol, RESPONSE), text_response(protocol, "Ready."),
        overflow(protocol), text_response(protocol, RESPONSE), text_response(protocol, "Recovered."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    await complete_turn(agent, "Review.")
    await complete_turn(agent, "Check.")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(125, 45)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        for task in ("/compact", "/compact", "/compact", "/compact", "Keep going.", "Retry this step."):
            prompt.text = task
            await pilot.press("enter")
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("Compaction failed.") == 3
        assert screen.count("paused") == 1 and "/compact" in screen
        assert screen.count("Context compacted (manual)") == 1
        [(before, after)] = re.findall(r"Context compacted \(overflow recovery\) · ~(\d+) → ~(\d+) tokens", screen)
        assert int(before) > int(after)
        assert screen.count("Recovered.") == 1 and screen.count("Retry this step.") == 1
        assert "private draft" not in screen and "Request failed" not in screen
