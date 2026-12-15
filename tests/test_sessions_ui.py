"""Session selection through the keyboard, screen and actual provider requests."""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from textual.pilot import Pilot
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.events import CompactionFinished, PermissionRequested, ToolFinished
from replux.tools import ToolRegistry
from replux.tools.write_file import WriteFileTool
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, thinking_events
from tests.test_manual_compaction import RESPONSE
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_parallel_reads import ControlledRead
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN, TAGGED_REPLY, plan_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_run_command import command_call
from tests.test_sessions import records
from tests.test_tool_batch import open_client, read_call, result_pairs
from tests.test_tool_ui import statuses
from tests.test_write_file import write_call
from tests.tui_support import screen_text, text_position


async def submit(app: RepluxApp, pilot: Pilot[None], text: str) -> None:
    app.query_one("#prompt", TextArea).text = text
    await pilot.press("enter")
    await asyncio.wait_for(app.workers.wait_for_complete(), 5)
    await pilot.pause()


def memory_response(protocol: str = "anthropic") -> ControlledSSE:
    return text_response(protocol, json.dumps({
        "title": "Reviewed task", "summary": "No changes.", "user_memory": None, "project_memory": None,
    }))


async def test_recovery_shows_unpaired_evidence_and_unknown_calls_without_replaying_them() -> None:
    Path("note").write_text("Evidence for the user.")
    transport = RecordingTransport([
        tool_response("anthropic", read_call("known", "note"), read_call("bad", "missing"),
                      write_call("later", "later", "no")),
        text_response("anthropic", "Unreliable conclusion."), memory_response(),
    ])
    config = provider_config()
    async with create_agent(config, transport=transport) as previous:
        await complete_turn(previous, "Read both files")
        await previous.extract_memories()
        directory = previous.session.path
    rows = records(directory)
    next(r for r in rows if r.get("tool_use_id") == "known")["tool_use_id"] = "orphan"
    (directory / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "{")
    resumed = RecordingTransport(text_response("anthropic", "Ready."))
    app = RepluxApp(create_agent(config, transport=resumed), model=config.model)
    async with app.run_test(size=(130, 54)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        assert not resumed.requests
        screen = screen_text(app)
        assert "Recovered 1 Turn" in screen and "2 invalid records" in screen and "1 unknown call" in screen
        assert "History gap" in screen and "orphan" in screen and "Evidence for the user." in screen
        assert statuses(app) == ["Unknown", "Failed", "Skipped"]
        await submit(app, pilot, "Continue.")
    [request] = resumed.requests
    assert b"Evidence for the user." not in request.content and b"Unreliable conclusion." not in request.content
    assert b"skipped" in request.content and b"Verify the actual state" in request.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_resume_two_mid_turn_compactions_shows_history_and_replays_latest_summary(protocol: str) -> None:
    Path("notes").write_text("Old evidence. " * 300)
    Path("AGENTS.md").write_text("Previous instructions.")
    config = provider_config(protocol)
    transport = RecordingTransport(plan_response(protocol))
    async with create_agent(config, transport=transport) as previous:
        previous.switch_mode("plan")
        await complete_turn(previous, "Prepare the plan.")
        previous.switch_mode("work")
        for label in ("First", "Second"):
            transport.enqueue(
                tool_response(protocol, read_call("read", "notes")),
                tool_response(protocol, call("compact", "compact_context", focus="Keep the plan.")),
                text_response(protocol, RESPONSE.replace("api.py", f"{label} summary")),
                text_response(protocol, f"{label} conclusion."),
            )
            await complete_turn(previous, f"{label} inspection.")
        transport.enqueue(memory_response(protocol))
        await previous.extract_memories()
    Path("AGENTS.md").write_text("Fresh instructions.")
    resumed = RecordingTransport([
        text_response(protocol, "New conclusion."), text_response(protocol, RESPONSE),
        text_response(protocol, "Ready."),
    ])
    agent = create_agent(config, transport=resumed)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(130, 72)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("Context compacted (model)") == 2 and "History gap" not in screen
        assert "First conclusion." in screen and "Second conclusion." in screen and "Update the notes." in screen
        assert screen.count("Copy plan") == 1 and "Pending review" not in screen and "Work Mode" in screen
        await pilot.click(offset=text_position(app, "Copy plan"))
        assert app.clipboard == PLAN
        app.query_one("#prompt", TextArea).focus()
        assert statuses(app) == ["Success"] * 4 and not resumed.requests
        await submit(app, pilot, "Continue.")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        await submit(app, pilot, "Next.")
    first, summary, following = resumed.requests
    for once in ("Fresh instructions.", "Second summary", "Second inspection.", "Second conclusion."):
        assert first.content.count(once.encode()) == 1
    for hidden in (b"Previous instructions.", b"First inspection.", b"Old evidence.", b"First summary",
                   b"First conclusion.", b"tool-signature", b"opaque-offline-data"):
        assert hidden not in first.content
    assert [key for key, _ in result_pairs(protocol, first)] == ["proposal", "compact"]
    assert result_pairs(protocol, first) == result_pairs(protocol, summary)
    assert [key for key, _ in result_pairs(protocol, following)] == ["proposal"]
    for request in (first, summary, following):
        assert native_calls(json.loads(request.content))[0] == ("proposal", "request_plan_approval", {"plan": PLAN})
    assert following.content.count(b"New conclusion.") == 1


async def test_session_menu_starts_fresh_or_resumes_only_this_directory(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = main_checkout / "src"
    other.mkdir()
    monkeypatch.chdir(other)
    config = provider_config()
    async with create_agent(config, transport=RecordingTransport([ControlledSSE(), memory_response()])) as previous:
        await complete_turn(previous, "Other directory")
        await previous.extract_memories()

    monkeypatch.chdir(main_checkout)
    rules = Path("AGENTS.md")
    rules.write_text("Initial instructions.")
    transport = RecordingTransport([
        ControlledSSE(thinking_events(("Look at tests.",), text="Original reply.")),
        memory_response(), ControlledSSE(reply_events(text="Separate reply.")),
        memory_response(), ControlledSSE(reply_events(text="Next reply.")),
    ])
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(110, 33)) as pilot:
        await submit(app, pilot, "Original task")
        first = agent.session.meta.id
        await submit(app, pilot, "/plan")
        await pilot.press(*"/session", "enter")
        screen = screen_text(app)
        assert "New session" in screen and "Original task" in screen and "Current" in screen
        assert "Last active" in screen and "Other directory" not in screen
        await pilot.press("escape")
        assert "Plan Mode" in screen_text(app) and "New session" not in screen_text(app)
        rules.write_text("New instructions.")
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        assert agent.session.meta.id != first and agent.mode == "work"
        assert "Original task" not in screen_text(app) and "Work Mode" in screen_text(app)
        await submit(app, pilot, "Separate task")
        assert b"New instructions." in transport.requests[-1].content and b"Original task" not in transport.requests[-1].content

        rules.write_text("Resumed instructions.")
        await submit(app, pilot, "/session")
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        assert agent.session.meta.id == first and len(transport.requests) == 4
        memory = json.loads(transport.requests[-1].content)
        assert "Separate task" in str(memory["messages"]) and "tools" not in memory
        screen = screen_text(app)
        assert "Original task" in screen and "Original reply." in screen and "Separate task" not in screen
        assert "Thoughts" in screen and "Finished in" in screen and "Look at tests." not in screen
        assert not app.query_one("#prompt", TextArea).text
        await submit(app, pilot, "Continue")
        request = json.loads(transport.requests[-1].content)
        assert request["messages"][1]["content"] == "Resumed instructions."
        assert b"Original task" in transport.requests[-1].content and b"Separate task" not in transport.requests[-1].content
        assert all(b"/session" not in r.content for r in transport.requests)


async def test_incompatible_history_is_read_only_and_fragments_stay_out_of_the_next_request() -> None:
    cancelled = ControlledSSE(thinking_events(("Visible thought",), text="First fragment"), gate_after=10)
    failed = ControlledSSE(reply_events(text="Second fragment")[:-1])
    config = provider_config()
    async with create_agent(config, transport=RecordingTransport([cancelled, failed])) as agent:
        stream = agent.stream_reply("Old conversation")
        await asyncio.wait_for(cancelled.blocked.wait(), 2)
        await stream.aclose()
        _ = [event async for event in agent.stream_reply("Retry")]
        path = agent.session.path
    saved = (path / "messages.jsonl").read_bytes()

    other = provider_config("openai")
    transport = RecordingTransport([memory_response("openai"), text_response("openai", "Unrelated.")])
    agent = create_agent(other, transport=transport)
    current = agent.session.meta.id
    app = RepluxApp(agent, model=other.model)
    async with app.run_test(size=(105, 36)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("down", "down")
        assert "Read-only" in screen_text(app)
        await pilot.press("tab")
        assert "View history" in screen_text(app) and "Resume" not in screen_text(app)
        assert "Rename" in screen_text(app) and "Delete" in screen_text(app)
        await pilot.press("escape")
        await pilot.press("enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Read-only" in screen and "Old conversation" in screen and "Thoughts" in screen
        assert "First fragment" in screen and "Cancelled after" in screen
        assert "Second fragment" in screen and "Failed after" in screen
        await pilot.press("t", "e", "s", "t", "enter")
        [memory] = transport.requests
        assert b"Old conversation" in memory.content and b"fragment" not in memory.content
        assert agent.session.meta.id == current
        await pilot.press("escape", "escape")
        assert "Old conversation" not in screen_text(app)
        await submit(app, pilot, "Separate work")
        assert b"Old conversation" not in transport.requests[-1].content
    assert (path / "messages.jsonl").read_bytes() == saved

    transport = RecordingTransport([memory_response(), ControlledSSE()])
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(105, 36)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        assert "First fragment" in screen_text(app) and "Second fragment" in screen_text(app)
        await submit(app, pilot, "Try again")
        [memory, request] = transport.requests
        assert b"Separate work" in memory.content
        assert b"fragment" not in request.content and b"Old conversation" not in request.content


async def test_live_and_resumed_transcripts_show_the_same_agent_duration() -> None:
    agent = create_agent(provider_config(), transport=RecordingTransport(ControlledSSE()))
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        with patch("replux.agent.time") as clock:
            clock.monotonic.side_effect = (100.0, 106.5)
            await submit(app, pilot, "Timed task")
        assert "Finished in 6.5s" in screen_text(app)
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        assert "Finished in 6.5s" in screen_text(app)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("has_tools", [True, False])
async def test_replaying_a_legacy_tagged_plan_keeps_the_body_copyable_without_review(
    protocol: str, has_tools: bool,
) -> None:
    config = provider_config(protocol)
    transport = RecordingTransport([text_response(protocol, TAGGED_REPLY), memory_response(protocol)])
    async with create_agent(config, transport=transport) as original:
        original.switch_mode("plan")
        await complete_turn(original, "Propose a change")
        path = original.session.path
        archive = records(path)
        # Before tool delivery, turn_end carried no explicit Plan field.
        archive[-1].pop("plan")
        if has_tools:
            archive[-1].pop("committed")
            archive[-1]["has_tools"] = True
        (path / "messages.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in archive))
        await original.extract_memories()
        evidence = json.loads(transport.requests[-1].content)["messages" if protocol == "anthropic" else "input"]
        exchanges = json.loads(evidence[0]["content"])["exchanges"]
        assert [item["plan"] for item in exchanges if "plan" in item] == [PLAN]
    resumed = RecordingTransport([])
    agent = create_agent(config, transport=resumed)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(95, 42)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert "Work Mode" in screen and "Pending review" not in screen and "Implement" not in screen
        assert screen.index("Review this proposal:") < screen.index("Update the notes.") < screen.index("Ready for review.")
        await pilot.click(offset=text_position(app, "Copy plan"))
        assert app.clipboard == PLAN and agent.pending_plan is None
        assert "<plan>" not in screen and "</plan>" not in screen and not resumed.requests


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["cancel", "consumer_close", "failed"])
async def test_resumed_tools_show_the_plan_and_interrupted_reply_without_repeating_a_write(
    protocol: str, ending: str,
) -> None:
    config = provider_config(protocol)
    fragment = reply_events(protocol, text="Unfinished report")
    partial = ControlledSSE(fragment[:-1], gate_after=None if ending == "failed" else 5)
    transport = RecordingTransport([
        tool_response(protocol, read_call("same", "missing"), write_call("skip", "notes.txt", "skipped")),
        plan_response(protocol),
        tool_response(protocol, command_call("same", "echo once >> runs")), partial,
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as previous:
        previous.switch_mode("plan")
        await complete_turn(previous, "Propose a change")
        previous.switch_mode("work")
        stream = previous.stream_reply("Run it once")
        if ending != "failed":
            await asyncio.wait_for(partial.blocked.wait(), 3)
            if ending == "consumer_close":
                await stream.aclose()
            else:
                previous.cancel()
        _ = [event async for event in stream]
        previous.switch_mode("plan")
        transport.enqueue(memory_response(protocol))
        await previous.extract_memories()
    assert Path("runs").read_text() == "once\n" and not Path("notes.txt").exists()

    resumed = RecordingTransport(text_response(protocol, "Checked."))
    app = RepluxApp(create_agent(config, transport=resumed), model=config.model)
    async with app.run_test(size=(120, 66)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        assert not resumed.requests
        assert statuses(app) == ["Failed", "Skipped", "Success"]
        screen = screen_text(app)
        assert "Work Mode" in screen and "Update the notes." in screen and "Unfinished report" in screen
        assert ("Failed after" if ending == "failed" else "Cancelled after") in screen
        await pilot.press("shift+tab", "enter")
        assert "echo once >> runs" in screen_text(app) and "exit code 0" in screen_text(app)
        app.query_one("#prompt", TextArea).focus()
        await submit(app, pilot, "Check progress")
    [request] = resumed.requests
    assert native_calls(json.loads(request.content))[2] == ("proposal", "request_plan_approval", {"plan": PLAN})
    assert b"Unfinished report" not in request.content and b"Run it once" in request.content
    assert [(key, result["status"]) for key, result in result_pairs(protocol, request)] == [
        ("same", "error"), ("skip", "skipped"), ("proposal", "success"), ("same", "success"),
    ]
    assert Path("runs").read_text() == "once\n"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_reopening_parallel_reads_keeps_each_outcome_and_requires_fresh_approval(protocol: str) -> None:
    reader = ControlledRead(Path.cwd(), ("waiting", "note"))
    registry = ToolRegistry()
    registry.register(WriteFileTool(Path.cwd()))
    registry.register(reader)
    transport = RecordingTransport([
        tool_response(
            protocol, write_call("save", "note", "original"), read_call("slow", "waiting"),
            read_call("fast", "note"), write_call("later", "note", "skipped"),
        ),
        tool_response(protocol, write_call("update", "note", "replacement")), text_response(protocol, "Kept."),
    ])
    agent = open_client(protocol, transport, registry, permission_mode="default")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 50)) as pilot:
        async with asyncio.timeout(5):
            reader.release["note"].set()
            async for event in agent.stream_reply("Save and check"):
                if isinstance(event, PermissionRequested):
                    assert event.call_id == "save"
                    agent.resolve_permission(event.request_id, "allow_session")
                if isinstance(event, ToolFinished) and event.call_id == "fast":
                    await reader.entered["waiting"].wait()
                    agent.cancel()
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        assert statuses(app) == ["Success", "Cancelled", "Success", "Skipped"]
        assert "Cancelled after" in screen_text(app) and "Target: note" not in screen_text(app)
        app.query_one("#prompt", TextArea).text = "Update the note"
        await pilot.press("enter")
        await pilot.pause()
        assert "Target: note" in screen_text(app) and Path("note").read_text() == "original"
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
    results = result_pairs(protocol, transport.requests[1])
    assert [(key, r["status"]) for key, r in results] == [
        ("save", "success"), ("slow", "cancelled"), ("fast", "success"), ("later", "skipped"),
    ]
    assert results[2][1]["output"] == "1\toriginal" and Path("note").read_text() == "original"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("seconds", [-1, 0, 1])
async def test_resume_gap_is_visible_and_sent_only_once_after_more_than_a_day(protocol: str, seconds: int) -> None:
    config = provider_config(protocol)
    if protocol == "anthropic":
        config = replace(config, model="claude-opus-5-5")
    earlier = RecordingTransport([ControlledSSE(reply_events(protocol)), memory_response(protocol)])
    async with create_agent(config, transport=earlier) as previous:
        await complete_turn(previous, "Old task")
        await previous.extract_memories()
        last_active = datetime.fromisoformat(previous.session.meta.last_active_at)
        path = previous.session.path

    first_reply = thinking_events() if protocol == "anthropic" else reply_events(protocol)
    transport = RecordingTransport([ControlledSSE(first_reply), ControlledSSE(reply_events(protocol))])
    app = RepluxApp(create_agent(config, transport=transport), model=config.model)
    async with app.run_test(size=(100, 30)) as pilot:
        await submit(app, pilot, "/session")
        with patch("replux.sessions.datetime", wraps=datetime) as clock:
            clock.now.return_value = last_active + timedelta(days=1, seconds=seconds)
            await pilot.press("end", "enter")
            await pilot.pause()
        assert not transport.requests
        assert ("Resumed session · Last active" in screen_text(app)) == (seconds > 0)
        await submit(app, pilot, "Continue now")
        await submit(app, pilot, "And again")
    field = "messages" if protocol == "anthropic" else "input"
    for index, request in enumerate(transport.requests):
        messages = json.loads(request.content)[field]
        reminders = [
            m["content"] for m in messages if isinstance(m.get("content"), str)
            and "repository state" in m["content"].lower() and "dependencies" in m["content"].lower()
        ]
        if seconds > 0 and index == 0:
            [reminder] = reminders
            assert "files" in reminder.lower() and "verify" in reminder.lower()
            assert "Continue now" not in reminder and "Old task" not in reminder
        else:
            assert not reminders
    assert "repository state" not in (path / "messages.jsonl").read_text()
    if protocol == "anthropic":
        assert (b"opaque-signature" in transport.requests[1].content) == (seconds <= 0)


async def test_actions_distinguish_same_titles_and_delete_only_the_confirmed_directory() -> None:
    config = provider_config()
    command = tool_response("anthropic", command_call("run", "printf evidence"))
    async with create_agent(config, transport=RecordingTransport([command, ControlledSSE()])) as previous:
        await complete_turn(previous, "Shared", run="allow_once")
        target = previous.session.path
    meta = json.loads((target / "meta.json").read_text())
    meta["summary"] = "First conversation summary"
    meta["last_extracted_seq"] = meta["last_seq"]
    (target / "meta.json").write_text(json.dumps(meta))
    entry = json.loads((target / "results.jsonl").read_text())
    assert Path(entry["log_path"]).read_text() == "evidence"
    notes = [target.parent.parent / "memories.md", Path.home() / ".replux/memories.md"]
    for path in notes:
        path.write_text("Keep this note.")
    before = {f: f.read_bytes() for f in target.rglob("*") if f.is_file()}

    transport = RecordingTransport([ControlledSSE(), ControlledSSE()])
    agent = create_agent(config, transport=transport)
    retained = agent.session.path
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(112, 36)) as pilot:
        await submit(app, pilot, "Original name")
        await submit(app, pilot, "/session")
        await pilot.press("down", "tab")
        screen = screen_text(app)
        assert all(label in screen for label in ("Actions", "Resume", "Rename", "Show file path", "Delete"))
        await pilot.press("down", "enter", *"Shared", "enter")
        await pilot.press("down")
        screen = screen_text(app)
        assert screen.count("Shared") == 2 and "First conversation summary" in screen
        await pilot.press("tab", "down", "down", "enter")
        assert str(target) in "".join(screen_text(app).replace("│", "").split())
        await pilot.press("escape", "end", "enter")
        screen = screen_text(app)
        assert "Delete" in screen and "Shared" in screen and target.name in screen and "Cancel" in screen
        await pilot.press("escape")
        assert {f: f.read_bytes() for f in target.rglob("*") if f.is_file()} == before
        await pilot.press("end", "enter", "down", "enter")
        assert not target.exists() and retained.is_dir()
        assert screen_text(app).count("Shared") == 1
        await pilot.press("down", "tab", "home", "enter")
        assert "Original name" in screen_text(app)
        await submit(app, pilot, "Continue after rename")
        assert len(transport.requests) == 2
        assert b"Original name" in transport.requests[-1].content and b"Shared" not in transport.requests[-1].content
    assert all(path.read_text() == "Keep this note." for path in notes)
    meta = json.loads((retained / "meta.json").read_text())
    assert meta["manual_title"] and meta["title"] == "Shared" and meta["message_count"] == 4

    app = RepluxApp(create_agent(config, transport=RecordingTransport(memory_response())), model=config.model)
    async with app.run_test(size=(105, 30)) as pilot:
        await submit(app, pilot, "/session")
        assert screen_text(app).count("Shared") == 1 and "First conversation summary" not in screen_text(app)


async def test_long_titles_leave_the_exact_target_visible_when_deleting_the_current_session() -> None:
    transport = RecordingTransport([ControlledSSE(), ControlledSSE()])
    agent = create_agent(provider_config(), transport=transport)
    path = agent.session.path
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await submit(app, pilot, "项目说明" * 250)
        await submit(app, pilot, "/session")
        await pilot.press("down", "tab", "end", "enter")
        screen = screen_text(app)
        assert path.name in screen and "Cancel" in screen and "Esc cancel" in screen
        await pilot.press("down", "enter")
        assert not path.exists() and agent.session.path != path
        assert "项目说明" not in screen_text(app)
        await submit(app, pilot, "Fresh")
        assert "项目说明" not in transport.requests[-1].content.decode()


async def test_an_outdated_session_prompts_for_resume_and_keeps_the_unsent_draft() -> None:
    config = provider_config()
    transport = RecordingTransport([ControlledSSE(), memory_response(), ControlledSSE()])
    async with create_agent(config, transport=transport) as first:
        await complete_turn(first, "Initial")
        app = RepluxApp(create_agent(config, transport=transport), model="test")
        async with app.run_test(size=(110, 28), notifications=True) as pilot:
            await submit(app, pilot, "/session")
            await pilot.press("end", "enter")
            await complete_turn(first, "Updated elsewhere")
            await submit(app, pilot, "Keep this draft")
            assert "Session changed elsewhere" in screen_text(app)
            assert app.query_one("#prompt", TextArea).text == "Keep this draft"
            assert len(transport.requests) == 3
            await submit(app, pilot, "/session")
            await pilot.press("down", "enter")
            assert "Updated elsewhere" in screen_text(app)
