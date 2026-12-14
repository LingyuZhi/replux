"""Automatic extraction and scoped clearing through the application keyboard."""

import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest
from textual.pilot import Pilot
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_memories import extract, extraction
from tests.test_permission_acceptance import complete_turn, text_response
from tests.test_sessions_ui import submit
from tests.tui_support import screen_text


async def clear_selected_note(pilot: Pilot[None]) -> None:
    await pilot.press("enter", "down", "enter", "down", "enter")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_switch_extracts_one_turn_while_the_new_conversation_keeps_its_prefix(protocol: str) -> None:
    delayed = ControlledSSE(reply_events(protocol, text=extraction("Prefer examples.", "Run serially.")), gate_after=3)
    transport = RecordingTransport([
        text_response(protocol, "Agreed."), delayed, text_response(protocol, "Ready."),
        text_response(protocol, "Continuing."), text_response(protocol, extraction(None, None)),
        text_response(protocol, "Resumed."),
    ])
    config = provider_config(protocol)
    agent = create_agent(config, transport=transport)
    original = agent.session.path
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(104, 32)) as pilot:
        await submit(app, pilot, "Use examples and run these tests serially.")
        active = agent.session.meta.last_active_at
        await submit(app, pilot, "/session")
        assert len(transport.requests) == 1
        await pilot.press("enter")
        await asyncio.wait_for(delayed.blocked.wait(), 2)
        await submit(app, pilot, "Separate task")
        assert "Ready." in screen_text(app)
        await submit(app, pilot, "/session")
        await pilot.press("end", "tab", "down", "enter", *"Custom", "enter", "escape")
        await submit(app, pilot, "/memory")
        await pilot.press("enter")
        assert "No memories yet" in screen_text(app)
        delayed.release.set()
        await asyncio.wait_for(delayed.closing.wait(), 2)
        await pilot.pause()
        assert "Run serially." in screen_text(app)
        meta = json.loads((original / "meta.json").read_text())
        assert meta["title"] == "Custom" and meta["last_active_at"] == active
        assert meta["summary"] == "Discussed review style and tests."
        await pilot.press("escape", "escape")
        await submit(app, pilot, "Continue here")
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await submit(app, pilot, "Continue original")
    field = "messages" if protocol == "anthropic" else "input"
    _, first, separate, same, second, resumed = [json.loads(r.content)[field] for r in transport.requests]
    assert "Use examples" in str(first) and "Agreed." in str(first)
    assert "Prefer examples." not in str(separate) and "Run serially." not in str(same)
    assert "Separate task" in str(second) and "Continue here" in str(second)
    assert [m["content"] for m in resumed[1:3]] == ["Run serially.", "Prefer examples."]


async def test_exit_leaves_pending_work_for_startup_in_another_project(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    config = provider_config()
    abandoned = ControlledSSE(reply_events(text=extraction("Lost", "Lost")), gate_after=3)
    transport = RecordingTransport([ControlledSSE(), abandoned])
    agent = create_agent(config, transport=transport)
    original = agent.session.path
    project = agent.session.project_directory / "memories.md"
    project.write_text("Original project.")
    app = RepluxApp(agent, model=config.model)
    async with asyncio.timeout(6):
        async with app.run_test() as pilot:
            await submit(app, pilot, "Remember my preferences.")
            await submit(app, pilot, "/session")
            await pilot.press("enter")
            await abandoned.blocked.wait()
            await pilot.press("ctrl+c")
    assert abandoned.cancelled.is_set() and abandoned.closed and transport.closed
    assert project.read_text() == "Original project."
    assert json.loads((original / "meta.json").read_text())["last_extracted_seq"] == 0

    monkeypatch.chdir(tmp_path)
    delayed = ControlledSSE(reply_events(text=extraction("Shared preference.", "Original revised.")), gate_after=3)
    retry = RecordingTransport([delayed, ControlledSSE(), text_response("anthropic", extraction(None, None))])
    agent = create_agent(config, transport=retry)
    other = agent.session.project_directory / "memories.md"
    other.write_text("Different project.")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test() as pilot:
        await asyncio.wait_for(delayed.blocked.wait(), 2)
        assert retry.requests[0].content == transport.requests[1].content
        await submit(app, pilot, "New task")
        await submit(app, pilot, "/memory")
        assert "Extract memories now" in screen_text(app)
        delayed.release.set()
        await asyncio.wait_for(delayed.closing.wait(), 2)
        assert "No changes needed" in await extract(app, pilot)
        assert b"Shared preference." in retry.requests[2].content
        assert b"Different project." in retry.requests[2].content
        assert b"Original revised." not in retry.requests[2].content
    assert project.read_text() == "Original revised." and other.read_text() == "Different project."
    assert (Path.home() / ".replux/memories.md").read_text() == "Shared preference."
    assert json.loads((original / "meta.json").read_text())["last_extracted_seq"] == 3

    again = RecordingTransport([])
    app = RepluxApp(create_agent(config, transport=again), model=config.model)
    async with app.run_test() as pilot:
        await submit(app, pilot, "/memory")
        await pilot.press("down", "enter")
        assert "Shared preference." in screen_text(app) and not again.requests


@pytest.mark.parametrize("scope", ["Project memory", "User memory"])
async def test_clear_requires_confirmation_and_preserves_the_conversation_prefix(scope: str) -> None:
    Path("AGENTS.md").write_text("Handwritten rule.")
    transport = RecordingTransport([ControlledSSE(), ControlledSSE()])
    agent = create_agent(provider_config(), transport=transport)
    project = agent.session.project_directory / "memories.md"
    user = Path.home() / ".replux/memories.md"
    project.write_text("Project rule.")
    user.write_text("User rule.")
    selected, other = (project, user) if scope == "Project memory" else (user, project)
    old, kept = selected.read_text(), other.read_text()
    agent.switch_session()
    session = agent.session.path
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(94, 26)) as pilot:
        await submit(app, pilot, "First task")
        before = {p: p.read_bytes() for p in session.iterdir() if p.is_file()}
        await submit(app, pilot, "/memory")
        if selected == user:
            await pilot.press("down")
        await pilot.press("enter")
        assert old in screen_text(app) and "Clear memory" in screen_text(app)
        for cancel in ("escape", "enter"):
            await pilot.press("down", "enter")
            screen = screen_text(app)
            assert scope in screen and "Cancel" in screen and "Clear" in screen
            await pilot.press(cancel)
            assert old in screen_text(app) and selected.read_text() == old
            assert {p: p.read_bytes() for p in before} == before
        await pilot.press("down", "enter", "down", "enter")
        assert "No memories yet." in screen_text(app)
        assert not selected.read_text() and other.read_text() == kept
        await pilot.press("escape")
        assert f"{scope} · ~0 /" in screen_text(app)
        await pilot.press("escape")
        await submit(app, pilot, "Same conversation")
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        assert "First task" in screen_text(app)
        transport.enqueue(ControlledSSE())
        await submit(app, pilot, "Resumed")
    first, same, resumed = [json.loads(r.content)["messages"] for r in transport.requests]
    assert first[:4] == same[:4]
    assert [m["content"] for m in first[1:4]] == ["Handwritten rule.", "Project rule.", "User rule."]
    assert [m["content"] for m in resumed[1:3]] == ["Handwritten rule.", kept]
    assert old not in str(resumed)


@pytest.mark.parametrize("clear_user", [False, True])
async def test_clear_during_extraction_discards_only_that_scope_even_after_restart(clear_user: bool) -> None:
    pending = ControlledSSE(reply_events(text=extraction("Late user.", "Late project.")), gate_after=3)
    transport = RecordingTransport([ControlledSSE(), pending, ControlledSSE()])
    agent = create_agent(provider_config(), transport=transport)
    project = agent.session.project_directory / "memories.md"
    user = Path.home() / ".replux/memories.md"
    project.write_text("Old project.")
    user.write_text("Old user.")
    selected, other = (user, project) if clear_user else (project, user)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "In flight")
        history = agent.session.path / "messages.jsonl"
        original = history.read_bytes()
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        await asyncio.wait_for(pending.blocked.wait(), 2)
        await submit(app, pilot, "Still pending")
        await submit(app, pilot, "/memory")
        if clear_user:
            await pilot.press("down")
        await clear_selected_note(pilot)
        pending.release.set()
        await asyncio.wait_for(pending.closing.wait(), 2)
        await pilot.pause()
        assert "No memories yet." in screen_text(app)
        assert not selected.read_text()
        assert other.read_text() == ("Late project." if clear_user else "Late user.")

    retry = RecordingTransport([
        text_response("anthropic", extraction("Retry user.", "Retry project.")), ControlledSSE(),
        text_response("anthropic", extraction("Fresh user.", "Fresh project.")),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=retry), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "/memory")
        await pilot.press("enter")
        assert not selected.read_text()
        assert other.read_text() == ("Retry project." if clear_user else "Retry user.")
        await pilot.press("escape", "escape")
        await submit(app, pilot, "After clearing")
        await submit(app, pilot, "/memory")
        assert "Memories updated" in await extract(app, pilot)
    previous, fresh, manual = [r.content for r in retry.requests]
    assert b"Still pending" in previous and b"In flight" not in previous
    assert b"After clearing" in manual and b"Still pending" not in manual
    messages = json.loads(fresh)["messages"]
    assert messages[1]["content"] == ("Late project." if clear_user else "Late user.")
    assert "Old " not in str(messages)
    assert project.read_text() == "Fresh project." and user.read_text() == "Fresh user."
    assert history.read_bytes() == original


async def test_manual_extraction_splits_new_exchanges_at_each_clear_boundary() -> None:
    transport = RecordingTransport([
        ControlledSSE(), ControlledSSE(), ControlledSSE(),
        text_response("anthropic", extraction("Obsolete.", "After project clear.")),
        text_response("anthropic", extraction("New preference.", None)),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Before both")
        await submit(app, pilot, "/memory")
        await clear_selected_note(pilot)
        await pilot.press("escape", "escape")
        await submit(app, pilot, "Project only")
        await submit(app, pilot, "/memory")
        await pilot.press("down")
        await clear_selected_note(pilot)
        await pilot.press("escape", "escape")
        await submit(app, pilot, "Fresh evidence")
        await submit(app, pilot, "/memory")
        assert "Memories updated" in await extract(app, pilot)
        assert "No new exchanges" in await extract(app, pilot)
    earlier, current = [json.loads(json.loads(r.content)["messages"][0]["content"]) for r in transport.requests[3:]]
    assert [e["user"] for e in earlier["exchanges"] if "user" in e] == ["Project only"]
    assert [e["user"] for e in current["exchanges"] if "user" in e] == ["Fresh evidence"]
    assert current["project_memory"] == "After project clear." and current["user_memory"] == ""
    assert (agent.session.project_directory / "memories.md").read_text() == "After project clear."
    assert (Path.home() / ".replux/memories.md").read_text() == "New preference."


async def test_resuming_while_extraction_runs_preserves_both_the_new_turn_and_old_progress() -> None:
    pending = ControlledSSE(reply_events(text=extraction("Use examples.", None)), gate_after=3)
    follow_up = ControlledSSE(reply_events(text="Another reply."), gate_after=3)
    transport = RecordingTransport([
        ControlledSSE(), pending, follow_up, text_response("anthropic", extraction(None, None)),
    ])
    agent = create_agent(provider_config(), transport=transport)
    archive = agent.session.path
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "First request")
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        await asyncio.wait_for(pending.blocked.wait(), 2)
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        app.query_one("#prompt", TextArea).text = "Another request"
        await pilot.press("enter")
        await asyncio.wait_for(follow_up.blocked.wait(), 2)
        pending.release.set()
        await asyncio.wait_for(pending.closing.wait(), 2)
        follow_up.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await submit(app, pilot, "/memory")
        assert "No changes needed" in await extract(app, pilot)
    assert b"First request" not in transport.requests[-1].content
    assert b"Use examples." in transport.requests[-1].content and b"Another request" in transport.requests[-1].content
    meta = json.loads((archive / "meta.json").read_text())
    assert meta["last_extracted_seq"] == meta["last_seq"] == 6 and meta["message_count"] == 4


async def test_a_queued_session_only_extracts_turns_available_at_the_switch() -> None:
    first = ControlledSSE(reply_events(text=extraction("First note.", None)), gate_after=3)
    queued = ControlledSSE(reply_events(text=extraction("Combined note.", None)), gate_after=3)
    transport = RecordingTransport([
        ControlledSSE(), first, ControlledSSE(), ControlledSSE(), queued,
        text_response("anthropic", extraction(None, None)),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "First conversation")
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        await asyncio.wait_for(first.blocked.wait(), 2)
        await submit(app, pilot, "Queue this")
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        await submit(app, pilot, "/session")
        await pilot.press("down", "down", "enter")
        await submit(app, pilot, "After resuming")
        first.release.set()
        await asyncio.wait_for(queued.blocked.wait(), 2)
        assert b"First note." in transport.requests[-1].content and b"Queue this" in transport.requests[-1].content
        assert b"After resuming" not in transport.requests[-1].content
        await submit(app, pilot, "/memory")
        await pilot.press("end", "enter")
        queued.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
    assert b"After resuming" in transport.requests[-1].content and b"Queue this" not in transport.requests[-1].content
    assert b"Combined note." in transport.requests[-1].content


async def test_retry_after_a_crash_respects_user_clear_across_projects_and_keeps_attachments(tmp_path: Path) -> None:
    process = subprocess.run(
        [sys.executable, "-c", "import asyncio; from tests.test_session_recovery import interrupt_batch; "
         "asyncio.run(interrupt_batch('openai'))"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}, timeout=15,
    )
    assert process.returncode == -signal.SIGKILL
    [archive] = (Path.home() / ".replux/projects").glob("**/sessions/*")
    original = archive.parent.parent / "memories.md"
    original.write_text("Other repository.")
    history = (archive / "messages.jsonl").read_bytes()
    logs = {p: p.read_bytes() for p in (archive / "artifacts").iterdir()}
    assert logs
    failed = ControlledSSE(reply_events(text=extraction("文" * 2_001, "Invalid batch.")), gate_after=3)
    first = RecordingTransport(failed)
    agent = create_agent(provider_config(), transport=first)
    local = agent.session.project_directory / "memories.md"
    local.write_text("Local rule.")
    user = Path.home() / ".replux/memories.md"
    user.write_text("Obsolete preference.")
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await asyncio.wait_for(failed.blocked.wait(), 2)
        await submit(app, pilot, "/memory")
        await clear_selected_note(pilot)
        await pilot.press("escape", "down")
        await clear_selected_note(pilot)
        failed.release.set()
        await asyncio.wait_for(failed.closing.wait(), 2)
        await pilot.pause()
    assert original.read_text() == "Other repository."

    retry = RecordingTransport(text_response("anthropic", extraction("Obsolete preference.", "Other revised.")))
    app = RepluxApp(create_agent(provider_config(), transport=retry), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "/memory")
        assert "~0 / 2,000" in screen_text(app) and "~0 / 4,000" in screen_text(app)
    [request] = retry.requests
    payload = json.loads(json.loads(request.content)["messages"][0]["content"])
    assert payload["project_memory"] == "Other repository." and payload["user_memory"] is None
    assert [(e["call_id"], e["status"]) for e in payload["exchanges"] if "call_id" in e] == [
        ("append", "success"), ("check", "success"), ("last", "unknown"),
    ]
    assert original.read_text() == "Other revised." and not local.read_text() and not user.read_text()
    assert (archive / "messages.jsonl").read_bytes() == history
    assert {p: p.read_bytes() for p in logs} == logs and (tmp_path / "runs").read_text() == "once\n"


async def test_startup_recovers_the_last_input_when_the_log_is_ahead_of_the_overview() -> None:
    blocked = ControlledSSE(gate_after=1)
    async with create_agent(provider_config(), transport=RecordingTransport(blocked)) as previous:
        archive = previous.session.path
        meta = archive / "meta.json"
        log = archive / "messages.jsonl"
        before = meta.read_bytes()
        stream = previous.stream_reply("Keep tests serial.")
        await asyncio.wait_for(blocked.blocked.wait(), 2)
        saved = log.read_bytes()
        await stream.aclose()
    # Reproduce an exit between the append and the replacement of meta.json.
    meta.write_bytes(before)
    log.write_bytes(saved)
    previous.session.rename("Saved title")
    transport = RecordingTransport(text_response("anthropic", extraction(None, "Serial tests.")))
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "/memory")
        await pilot.press("enter")
        assert "Serial tests." in screen_text(app)
    [request] = transport.requests
    assert b"Keep tests serial." in request.content
    overview = json.loads(meta.read_text())
    assert overview["title"] == "Saved title" and overview["last_extracted_seq"] == 1


async def test_another_window_cannot_consume_half_a_live_turn() -> None:
    reply = ControlledSSE(reply_events(text="Final evidence."), gate_after=3)
    config = provider_config()
    async with create_agent(config, transport=RecordingTransport(reply)) as first:
        stream = first.stream_reply("Long task")
        await asyncio.wait_for(reply.blocked.wait(), 2)
        second = RecordingTransport(text_response("anthropic", extraction(None, None)))
        app = RepluxApp(create_agent(config, transport=second), model=config.model)
        async with app.run_test() as pilot:
            await submit(app, pilot, "/memory")
            assert not second.requests
            await pilot.press("escape")
            await submit(app, pilot, "/session")
            await pilot.press("end", "enter")
            await submit(app, pilot, "/memory")
            assert "active Turn" in await extract(app, pilot)
            await pilot.press("escape")
            await submit(app, pilot, "/session")
            await pilot.press("enter")
            assert not second.requests
        reply.release.set()
        _ = [event async for event in stream]
    next_start = RecordingTransport(text_response("anthropic", extraction(None, None)))
    app = RepluxApp(create_agent(config, transport=next_start), model=config.model)
    async with app.run_test() as pilot:
        await submit(app, pilot, "/memory")
    [request] = next_start.requests
    assert b"Long task" in request.content and b"Final evidence." in request.content


async def test_overlapping_startups_do_not_submit_the_same_increment_twice() -> None:
    config = provider_config()
    async with create_agent(config, transport=RecordingTransport(ControlledSSE())) as previous:
        await complete_turn(previous, "Only once")
    delayed = ControlledSSE(reply_events(text=extraction("First result.", None)), gate_after=3)
    async with create_agent(config, transport=RecordingTransport(delayed)) as first:
        complete = asyncio.Event()
        first.start_memory_updates(lambda _: complete.set())
        await asyncio.wait_for(delayed.blocked.wait(), 2)
        second = RecordingTransport(text_response("anthropic", extraction("Duplicate.", None)))
        app = RepluxApp(create_agent(config, transport=second), model=config.model)
        async with app.run_test() as pilot:
            await submit(app, pilot, "/memory")
            assert not second.requests
        delayed.release.set()
        await asyncio.wait_for(complete.wait(), 2)
        assert (Path.home() / ".replux/memories.md").read_text() == "First result."


async def test_an_unreadable_overview_is_reported_without_losing_other_pending_sessions() -> None:
    config = provider_config()
    async with create_agent(config, transport=RecordingTransport(ControlledSSE())) as previous:
        broken = previous.session.path / "meta.json"
        previous.switch_session()
        await complete_turn(previous, "Pending task")
    broken.write_text("{")
    transport = RecordingTransport(text_response("anthropic", extraction("Recovered.", None)))
    app = RepluxApp(create_agent(config, transport=transport), model=config.model)
    async with app.run_test(size=(115, 35), notifications=True) as pilot:
        await pilot.pause()
        assert "meta.json" in screen_text(app)
        await submit(app, pilot, "/memory")
        await pilot.press("down", "enter")
        assert "Recovered." in screen_text(app)
    assert transport.closed
