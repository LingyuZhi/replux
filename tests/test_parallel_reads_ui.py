"""Actual TUI states when parallel reads finish out of order."""

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea

from replux.tui import RepluxApp, ToolCallView
from replux.tools import create_default_registry
from tests.support import ControlledSSE, RecordingTransport, reply_events
from tests.test_parallel_reads import ControlledRead
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs
from tests.test_tool_ui import statuses, visible_text
from tests.test_run_command import command_call
from tests.tui_support import widget_rows


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_pairs_out_of_order_reads_and_shows_skipped_barriers(tmp_path: Path, protocol: str) -> None:
    (tmp_path / "a.txt").write_text("kept", encoding="utf-8")
    reader = ControlledRead(tmp_path, ("a.txt", "missing.txt"))
    reader.name = "controlled_read"
    registry = create_default_registry(tmp_path)
    registry.register(reader)
    calls = (
        ("a", reader.name, ('{"path":"a.txt"}',)),
        ("missing", reader.name, ('{"path":"missing.txt"}',)),
        ("write", "write_file", ('{"path":"later.txt","content":"no"}',)),
        command_call("command", "printf no > commanded.txt"),
        read_call("after", "a.txt"),
    )
    final = ControlledSSE(reply_events(protocol), gate_after=0)
    transport = RecordingTransport([ControlledSSE(batch_events(protocol, calls)), final])
    app = RepluxApp(open_client(protocol, transport, registry), model="test-model")
    async with app.run_test(size=(90, 50)) as pilot:
        app.query_one("#prompt", TextArea).text = "read then modify"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(reader.entered["missing.txt"].wait(), timeout=2)
            reader.release["missing.txt"].set()
            await asyncio.wait_for(reader.stopped["missing.txt"].wait(), timeout=2)
            await pilot.pause()
            assert statuses(app) == ["Running", "Failed"]
            assert "controlled_read… a.txt" in widget_rows(app, "#activity")[0]
            views = list(app.query(ToolCallView).results(ToolCallView))
            assert views[0].query_one(".tool-dot", Static).has_class("running")
            assert views[1].query_one(".tool-dot", Static).has_class("error")
            assert "file_not_found" in str(views[1].query_one(".tool-metadata", Static).content)
            reader.release["a.txt"].set()
            await asyncio.wait_for(final.blocked.wait(), timeout=2)
            await pilot.pause()
            assert statuses(app) == ["Success", "Failed", "Skipped", "Skipped", "Skipped"]
            views = list(app.query(ToolCallView).results(ToolCallView))
            assert views[0].query_one(".tool-output", Static).content == "1\tkept"
            for view in views[2:]:
                assert not view.query_one(".tool-dot", Static).has_class("running")
                assert "Duration:" not in str(view.query_one(".tool-metadata", Static).content)
            assert app.query_one("#status", Static).content == "Working…"
            final.release.set()
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
            await pilot.pause()
            assert app.query_one("#status", Static).content == "Ready"
            assert visible_text(app).count("你好，世界") == 1
            assert len(app.query(".turn-outcome")) == 1
        finally:
            reader.release_all()
            final.release.set()
    assert not (tmp_path / "later.txt").exists() and not (tmp_path / "commanded.txt").exists()
    assert [payload["status"] for _, payload in result_pairs(protocol, transport.requests[1])] == [
        "success", "error", "skipped", "skipped", "skipped",
    ]
    assert transport.closed
