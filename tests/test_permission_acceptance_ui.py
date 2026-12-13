"""Change permission modes and resolve tool requests in one CLI-started TUI session."""

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled
import yaml

from replux.permission_panel import PermissionPanel
from tests.support import ControlledSSE, RecordingTransport, reply_events
from tests.test_permission_acceptance import start_permission_app, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_permission_choices_and_mode_switches_in_one_app(permission_project: Path, protocol: str) -> None:
    root = permission_project
    startup = ControlledSSE(batch_events(protocol, (
        write_call("start", "state.txt", "started"), read_call("shared", "../shared/reference.txt"),
        read_call("guide", "guide.txt"), read_call("private", "private.txt"),
    )), gate_after=0)
    transport = RecordingTransport([startup, text_response(protocol, "Loaded the allowed references.")])
    app = start_permission_app(root, protocol, transport)
    async with app.run_test(size=(110, 32), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        mode = app.query_one("#permission-mode", Static)
        transcript = app.query_one("#transcript", VerticalScroll)
        composer = app.query_one("#composer")

        async def submit(text: str) -> None:
            prompt.text = text
            await pilot.press("enter")

        async def finish() -> None:
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            await pilot.pause()
            assert app.focused is prompt

        async def cancel_turn() -> None:
            previous_outcomes = len(app.query(".turn-outcome"))
            await pilot.press("ctrl+c")
            with suppress(WorkerCancelled):
                await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            await pilot.pause()
            [outcome] = list(app.query(".turn-outcome").results(Static))[previous_outcomes:]
            assert str(outcome.content).startswith("Cancelled after ") and app.focused is prompt
            assert list(app.query(".tool-status").results(Static))[-1].content == "Skipped"

        assert mode.content == "bypassPermissions" and mode.has_class("warning")
        assert "bypassPermissions" in screen_text(app)
        assert mode.styles.color != app.query_one("#mode", Static).styles.color
        await submit("Collect the references.")
        await asyncio.wait_for(startup.blocked.wait(), timeout=3)
        await submit("/permission strict")
        assert mode.content == "bypassPermissions" and "Cancel the active Turn" in screen_text(app)
        startup.release.set()
        await finish()
        assert (root / "state.txt").read_text() == "started"
        loaded = dict(result_pairs(protocol, transport.requests[-1]))
        assert loaded["shared"]["output"] == "1\tShared reference" and loaded["guide"]["output"] == "1\tProject guide"
        assert loaded["private"]["details"]["denied_by"] == "rule"
        await submit("/permission default")
        assert mode.content == "default" and not mode.has_class("warning")
        assert len(transport.requests) == 2

        transport.enqueue(
            tool_response(
                protocol, write_call("once", "once.txt", "first"), write_call("session", "session.txt", "first"),
                write_call("always", "saved.txt", "first"),
            ),
            text_response(protocol, "Saved all three files."),
        )
        await submit("\n".join(f"Review context line {n:02d}" for n in range(40)) + "\nSave the three files.")
        await pilot.pause()
        screen = screen_text(app)
        assert "Target: once.txt" in screen and "Suggested rule: write_file(once.txt)" in screen
        assert all(choice in screen for choice in ("1. Allow once", "2. Allow for session", "3. Always allow", "4. Deny"))
        assert composer.query_one(PermissionPanel).is_on_screen and transcript.region.bottom <= composer.region.y
        assert not (root / "once.txt").exists()
        bottom = transcript.scroll_y
        await pilot.press("pageup")
        await pilot.wait_for_scheduled_animations()
        assert transcript.scroll_y < bottom and "Review context line" in screen_text(app)
        assert "Target: once.txt" in screen_text(app)
        await pilot.press("pagedown")
        await pilot.wait_for_scheduled_animations()
        assert transcript.is_vertical_scroll_end
        await pilot.press("1")
        await pilot.pause()
        assert (root / "once.txt").read_text() == "first" and "Target: session.txt" in screen_text(app)
        await pilot.press("down", "enter")
        await pilot.pause()
        assert (root / "session.txt").read_text() == "first" and "Target: saved.txt" in screen_text(app)
        await pilot.press("3")
        await finish()
        assert (root / "saved.txt").read_text() == "first"
        local_rules = root / ".replux" / "permissions.local.yaml"
        assert yaml.safe_load(local_rules.read_text()) == {
            "mode": "strict", "allow": ["read_file(guide.txt)", "write_file(saved.txt)"],
        }

        transport.enqueue(
            tool_response(
                protocol, write_call("session_again", "session.txt", "second"),
                write_call("saved_again", "saved.txt", "second"), write_call("once_again", "once.txt", "second"),
                write_call("later", "later.txt", "skipped"),
            ),
            text_response(protocol, "Kept the one-time file as it was."),
        )
        await submit("Update the three files again.")
        await pilot.pause()
        assert "Target: once.txt" in screen_text(app)
        assert (root / "session.txt").read_text() == (root / "saved.txt").read_text() == "second"
        await pilot.press("escape")
        await finish()
        assert "Kept the one-time file as it was." in screen_text(app)
        denied = dict(result_pairs(protocol, transport.requests[-1]))
        assert denied["once_again"]["details"]["denied_by"] == "user" and denied["later"]["status"] == "skipped"
        assert (root / "once.txt").read_text() == "first" and not (root / "later.txt").exists()

        await submit("/permission strict")
        assert mode.content == "strict"
        transport.enqueue(tool_response(protocol, write_call("strict", "saved.txt", "cancelled")))
        await submit("Update the saved file in strict mode.")
        await pilot.pause()
        screen = screen_text(app)
        assert "Target: saved.txt" in screen and "1. Allow once" in screen and "2. Deny" in screen
        assert all(label not in screen for label in ("Allow for session", "Always allow", "Suggested rule"))
        await cancel_turn()
        assert not composer.query(PermissionPanel) and (root / "saved.txt").read_text() == "second"

        await submit("/permission auto")
        classifier = ControlledSSE(reply_events(protocol), gate_after=0)
        transport.enqueue(tool_response(protocol, command_call("classify", "printf receipt > receipt.txt")), classifier)
        await submit("Print a receipt.")
        await asyncio.wait_for(classifier.blocked.wait(), timeout=3)
        await cancel_turn()
        assert classifier.cancelled.is_set() and classifier.closed and not (root / "receipt.txt").exists()
        transport.enqueue(text_response(protocol, "Ready to continue."))
        await submit("Continue after cancellation.")
        await finish()
        assert "Ready to continue." in screen_text(app)
        replay = transport.requests[-1]
        assert dict(result_pairs(protocol, replay)) == denied
        assert b"Update the saved file in strict mode." not in replay.content
        assert b"Print a receipt." not in replay.content
    assert transport.closed
