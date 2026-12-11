"""Permission decisions through the terminal chat interface."""

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.config import load_permissions_config
from replux.permissions import PermissionMode
from replux.tools import ToolRegistry
from replux.tui import RepluxApp, ToolCallView
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_parallel_reads import ControlledRead
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, open_client, read_call
from tests.test_tool_ui import statuses
from tests.test_write_file import write_call
from tests.tui_support import screen_lines, screen_text


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def permission_app(*streams: ControlledSSE, mode: PermissionMode = "default") -> RepluxApp:
    transport = RecordingTransport(list(streams))
    agent = create_agent(provider_config("anthropic"), transport=transport, permission_mode=mode)
    return RepluxApp(agent, model="test-model")


async def test_numbered_allow_once_executes_the_write_and_restores_the_draft(project: Path) -> None:
    write = write_call("write", "notes.txt", "approved")
    request = ControlledSSE(batch_events("anthropic", (write,)), gate_after=0)
    app = permission_app(request, ControlledSSE(reply_events("anthropic", text="Notes saved.")))
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "save notes"
        await pilot.press("enter")
        await asyncio.wait_for(request.blocked.wait(), timeout=2)
        prompt.text = "draft for the next Turn"
        request.release.set()
        await pilot.pause()

        screen = screen_text(app)
        assert "Waiting for permission" in screen
        assert "write_file" in screen and "Target: notes.txt" in screen
        assert "Confirmation required for write operation in default mode." in screen
        assert "Suggested rule: write_file(notes.txt)" in screen
        for option in ("1. Allow once", "2. Allow for session", "3. Always allow", "4. Deny"):
            assert option in screen
        assert "draft for the next Turn" not in screen
        assert not (project / "notes.txt").exists() and not statuses(app)

        await pilot.press("1")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert (project / "notes.txt").read_text() == "approved"
        assert statuses(app) == ["Success"] and "Notes saved." in screen_text(app)
        assert "Allow once" not in screen_text(app)
        assert app.focused is prompt and prompt.text == "draft for the next Turn"


@pytest.mark.parametrize("deny_key", ["escape", "2"])
async def test_strict_denial_shows_the_failed_command_and_the_next_reply(project: Path, deny_key: str) -> None:
    command = "printf '%s' '[bold]  literal[/bold]' > pending.txt"
    (project / "work").mkdir()
    call = command_call("cmd", command, cwd="work")
    app = permission_app(
        ControlledSSE(batch_events("anthropic", (call,))),
        ControlledSSE(reply_events("anthropic", text="I skipped the command.")),
        mode="strict",
    )
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "run the command"
        await pilot.press("enter", "3")
        await pilot.pause()
        screen = screen_text(app)
        assert f"Command: {command}" in screen and "Directory: work" in screen
        assert "1. Allow once" in screen and "2. Deny" in screen
        assert all(label not in screen for label in ("Allow for session", "Always allow", "Suggested rule"))
        assert not statuses(app)

        await pilot.press(deny_key)
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
        await pilot.pause()
        assert statuses(app) == ["Failed"]
        view = app.query_one(ToolCallView)
        assert "permission_denied" in str(view.query_one(".tool-metadata", Static).content)
        assert "I skipped the command." in screen_text(app)
        assert not (project / "work" / "pending.txt").exists()
        assert app.focused is prompt


async def test_ctrl_c_cancels_the_pending_call_and_accepts_a_new_turn(project: Path) -> None:
    write = write_call("write", "pending.txt", "cancelled")
    app = permission_app(
        ControlledSSE(batch_events("anthropic", (write,))),
        ControlledSSE(reply_events("anthropic", text="New Turn received.")),
    )
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "start a write"
        await pilot.press("enter")
        await pilot.pause()
        assert "Always allow" in screen_text(app)
        await pilot.press("ctrl+c")
        with suppress(WorkerCancelled):
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
        await pilot.pause()
        screen = screen_text(app)
        assert "Cancelled after" in screen and "Always allow" not in screen
        assert statuses(app) == ["Skipped"] and not (project / "pending.txt").exists()
        assert app.focused is prompt

        await pilot.press(*"resume", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
        await pilot.pause()
        assert "New Turn received." in screen_text(app)


@pytest.mark.parametrize(("mode", "height", "deny_option"), [("strict", 24, "2. Deny"), ("default", 16, "4. Deny")])
async def test_can_page_through_the_transcript_and_review_a_long_command(
    project: Path, mode: PermissionMode, height: int, deny_option: str,
) -> None:
    command = "\n".join(f"printf 'part {number:02d}'" for number in range(40))
    app = permission_app(
        ControlledSSE(batch_events("anthropic", (command_call("cmd", command),))),
        ControlledSSE(reply_events("anthropic", text="Command skipped.")),
        mode=mode,
    )
    async with app.run_test(size=(80, height)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "\n".join(f"Context line {number:02d}" for number in range(40))
        await pilot.press("enter")
        await pilot.pause()
        transcript = app.query_one("#transcript", VerticalScroll)
        composer = app.query_one("#composer")
        assert 0 < transcript.region.bottom <= composer.region.y
        assert transcript.scrollable_content_region.height > 0
        initial_history = screen_lines(app)[:composer.region.y]
        assert "Command: printf 'part 00'" in screen_text(app) and deny_option in screen_text(app)

        bottom = transcript.scroll_y
        await pilot.press("pageup")
        await pilot.wait_for_scheduled_animations()
        assert transcript.scroll_y < bottom
        history = screen_lines(app)[:composer.region.y]
        assert history != initial_history and any("Context line" in line for line in history)
        assert deny_option in screen_text(app)
        await pilot.press("pagedown")
        await pilot.wait_for_scheduled_animations()
        assert screen_lines(app)[:composer.region.y] == initial_history

        await pilot.press("shift+tab", "end")
        await pilot.wait_for_scheduled_animations()
        assert "printf 'part 39'" in screen_text(app) and deny_option in screen_text(app)
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
        assert app.focused is prompt and statuses(app) == ["Failed"]


@pytest.mark.parametrize(("keys", "local_rules"), [
    (("down", "enter"), ()),
    (("down", "down", "down", "up", "enter"), ("write_file(notes.txt)",)),
], ids=["allow-session", "always-allow"])
async def test_selected_rule_allows_the_same_target_next_turn(
    project: Path, keys: tuple[str, ...], local_rules: tuple[str, ...],
) -> None:
    first = write_call("first", "notes.txt", "first version")
    second = write_call("second", "notes.txt", "second version")
    app = permission_app(
        ControlledSSE(batch_events("anthropic", (first,))),
        ControlledSSE(reply_events("anthropic", text="First write complete.")),
        ControlledSSE(batch_events("anthropic", (second,))),
        ControlledSSE(reply_events("anthropic", text="Second write complete.")),
    )
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "write the first version"
        await pilot.press("enter")
        await pilot.pause()
        assert "3. Always allow" in screen_text(app)
        await pilot.press(*keys)
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
        assert (project / "notes.txt").read_text() == "first version"
        assert load_permissions_config(project).local.allow == local_rules
        assert app.focused is prompt

        prompt.text = "write the second version"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
        await pilot.pause()
        assert (project / "notes.txt").read_text() == "second version"
        assert statuses(app) == ["Success", "Success"] and "Second write complete." in screen_text(app)


async def test_parallel_read_finishes_while_the_next_permission_stays_visible(project: Path) -> None:
    paths = ("first.txt", "second.txt")
    for path in paths:
        (project / path).write_text(path)
    reader = ControlledRead(project, paths)
    registry = ToolRegistry(root=project)
    registry.register(reader)
    calls = tuple(read_call(path, path) for path in paths)
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", calls)),
        ControlledSSE(reply_events("anthropic", text="Read both files.")),
    ])
    app = RepluxApp(open_client("anthropic", transport, registry, permission_mode="strict"), model="test-model")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "read both"
        try:
            await pilot.press("enter")
            await pilot.pause()
            assert "Target: first.txt" in screen_text(app)
            await pilot.press("1")
            await asyncio.wait_for(reader.entered["first.txt"].wait(), timeout=2)
            await pilot.pause()
            assert statuses(app) == ["Running"] and "Target: second.txt" in screen_text(app)
            reader.release["first.txt"].set()
            await asyncio.wait_for(reader.stopped["first.txt"].wait(), timeout=2)
            await pilot.pause()
            assert statuses(app) == ["Success"]
            assert "Waiting for permission" in screen_text(app)

            await pilot.press("enter")
            await asyncio.wait_for(reader.entered["second.txt"].wait(), timeout=2)
            await pilot.pause()
            assert "Reading… second.txt" in screen_text(app) and app.focused is prompt
            assert app.query_one(".tool-dot.running").is_on_screen
            reader.release["second.txt"].set()
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
            assert statuses(app) == ["Success", "Success"]
        finally:
            reader.release_all()
