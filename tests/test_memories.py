"""Long-term notes in native requests, session archives and the memory menu."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from textual.pilot import Pilot

from replux.agent import create_agent
from replux.events import CompactionFinished, TurnFinished
from replux.sessions import SessionChanged
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, thinking_events, turn_input
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN_RESPONSE
from tests.test_sessions_ui import submit
from tests.test_tool_batch import read_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_compaction_keeps_both_notes_once_and_resume_reads_the_latest_files(protocol: str) -> None:
    Path("AGENTS.md").write_text("Handwritten rule.")
    echoed = RESPONSE.replace("6. All User Messages\n", "6. All User Messages\nProject note.\nUser note.\n")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 3), text_response(protocol, "Recent."),
        text_response(protocol, echoed), text_response(protocol, "Done."), text_response(protocol, "Resumed."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        project = agent.session.path.parent.parent / "memories.md"
        user = Path.home() / ".replux/memories.md"
        before = agent.context_budget().input_tokens
        project.write_text("Project note.\n")
        user.write_text("User note.")
        agent.switch_session()
        assert agent.context_budget().input_tokens >= before + 9
        await complete_turn(agent, "Review.")
        project.write_text("Revised note.")
        user.write_text("  \n")
        await complete_turn(agent, "Check.")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        await complete_turn(agent, "Continue.")
        agent.switch_session(agent.session.meta.id)
        await complete_turn(agent, "Next.")

    field = "messages" if protocol == "anthropic" else "input"
    first, second, summary, compacted, resumed = [json.loads(r.content)[field] for r in transport.requests]
    assert [item["content"] for item in first[1:4]] == ["Handwritten rule.", "Project note.\n", "User note."]
    assert first[4:] == turn_input("Review.")
    assert first[:4] == second[:4] == summary[:4] == compacted[:4]
    assert compacted[4]["content"] == SUMMARY
    assert [item["content"] for item in resumed[1:4]] == ["Handwritten rule.", "Revised note.", SUMMARY]
    assert "User note." not in str(resumed) and "Project note." not in str(resumed)


async def test_menu_shows_disk_usage_markdown_and_full_paths_without_changing_the_prefix() -> None:
    config = provider_config()
    transport = RecordingTransport([text_response("anthropic", "OK."), text_response("anthropic", "Ready.")])
    agent = create_agent(config, transport=transport)
    project = agent.session.path.parent.parent / "memories.md"
    user = Path.home() / ".replux/memories.md"
    project.write_text("# Tests\n- Serial.")
    user.write_text("用中文。")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(92, 28)) as pilot:
        await submit(app, pilot, "/memory")
        screen = screen_text(app)
        assert "Project memory" in screen and "6 / 4,000 tokens" in screen
        assert "User memory" in screen and "4 / 2,000 tokens" in screen
        assert "Extract memories now" in screen and "Esc" in screen
        for path, sample in ((project, "- Serial."), (user, "用中文。")):
            await pilot.press("enter")
            screen = screen_text(app)
            assert sample in screen and "Show file path" in screen and "Back" in screen
            await pilot.press("enter")
            assert str(path) in "".join(screen_text(app).replace("│", "").split())
            await pilot.press("escape", "down", "enter")
            assert "Extract memories now" in screen_text(app)
            await pilot.press("down")
        await pilot.press("escape")
        revised = "Revised by hand.\n" + "- Detail\n" * 40 + "Last entry."
        project.write_text(revised)
        await submit(app, pilot, "/memory")
        await pilot.press("enter")
        assert "Revised by hand." in screen_text(app)
        await pilot.press("tab", "end")
        await pilot.pause()
        assert "Last entry." in screen_text(app)
        await pilot.press("escape", "escape")
        await submit(app, pilot, "Same session")
        user.write_text("文" * 2_001)
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        assert "User memory" in screen_text(app) and "2,000" in screen_text(app)
        await submit(app, pilot, "New task")
    same, fresh = [json.loads(r.content)["messages"] for r in transport.requests]
    assert same[1:] == turn_input("Same session")
    assert fresh[1]["content"] == revised and fresh[2:] == turn_input("New task")
    assert user.read_text() == "文" * 2_001


def extraction(user: str | None, project: str | None) -> str:
    return json.dumps({
        "title": "Review preferences", "summary": "Discussed review style and tests.",
        "user_memory": user, "project_memory": project,
    })


async def extract(app: RepluxApp, pilot: Pilot[None]) -> str:
    await pilot.press("end", "enter")
    await asyncio.wait_for(app.workers.wait_for_complete(), 5)
    await pilot.pause()
    return screen_text(app)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_manual_extraction_carries_only_notes_into_a_new_session(protocol: str) -> None:
    config = replace(provider_config(protocol), classifier_model="classifier-only")
    Path("AGENTS.md").write_text("Private handwritten instructions.")
    question = "Always be concise. Run tests serially here. Review ticket 73."
    reply = "Ticket 73 looks good."
    result = extraction("- Be concise.", "- Run tests serially.")
    transport = RecordingTransport([
        ControlledSSE(thinking_events(("Hidden thought.",), text=reply)) if protocol == "anthropic"
        else text_response(protocol, reply),
        text_response(protocol, result), text_response(protocol, "Next answer."),
    ])
    agent = create_agent(config, transport=transport)
    archive = agent.session.path
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(100, 30)) as pilot:
        await submit(app, pilot, question)
        history = (archive / "messages.jsonl").read_bytes()
        before = json.loads((archive / "meta.json").read_text())
        await submit(app, pilot, "/memory")
        screen = await extract(app, pilot)
        assert "Memories updated" in screen and "7 / 4,000" in screen and "5 / 2,000" in screen
        assert (archive.parent.parent / "memories.md").read_text() == "- Run tests serially."
        assert (Path.home() / ".replux/memories.md").read_text() == "- Be concise."
        assert not Path("memories.md").exists()
        meta = json.loads((archive / "meta.json").read_text())
        assert meta["title"] == "Review preferences" and meta["summary"] == "Discussed review style and tests."
        assert meta["last_active_at"] == before["last_active_at"]
        assert meta["last_extracted_seq"] == before["last_seq"] == 3
        assert (archive / "messages.jsonl").read_bytes() == history
        await pilot.press("home", "enter")
        assert "- Run tests serially." in screen_text(app)
        await pilot.press("escape", "escape")
        await submit(app, pilot, "/session")
        assert "Review preferences" in screen_text(app)
        await pilot.press("enter")
        assert "ticket 73" not in screen_text(app)
        await submit(app, pilot, "New task")

    _, request, fresh = [json.loads(r.content) for r in transport.requests]
    assert request["model"] == config.model and "tools" not in request
    field = "messages" if protocol == "anthropic" else "input"
    evidence = str(request[field])
    assert question in evidence and reply in evidence
    for excluded in ("Hidden thought.", "Private handwritten", "context-budget", "system-reminder", "Working directory"):
        assert excluded not in evidence
    assert [m["content"] for m in fresh[field][1:4]] == [
        "Private handwritten instructions.", "- Run tests serially.", "- Be concise.",
    ]
    assert fresh[field][4:] == turn_input("New task")


async def test_extract_only_new_exchanges_with_latest_notes_and_keep_a_manual_title() -> None:
    config = provider_config()
    transport = RecordingTransport([
        text_response("anthropic", "Initial reply."),
        text_response("anthropic", extraction(None, "- Use a separate test database.")),
        text_response("anthropic", "Follow-up reply."),
        text_response("anthropic", extraction(None, None)),
    ])
    agent = create_agent(config, transport=transport)
    archive = agent.session.path
    project = archive.parent.parent / "memories.md"
    project.write_text("Share one database.")
    user = Path.home() / ".replux/memories.md"
    user.write_text("Use short paragraphs.\n")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(100, 30)) as pilot:
        await submit(app, pilot, "/memory")
        assert "No new exchanges" in await extract(app, pilot)
        assert not transport.requests
        await pilot.press("escape")
        await submit(app, pilot, "Don't share a database here.")
        await submit(app, pilot, "/session")
        await pilot.press("down", "tab", "down", "enter", *"My title", "enter", "escape")
        await submit(app, pilot, "/memory")
        assert "Memories updated" in await extract(app, pilot)
        assert project.read_text() == "- Use a separate test database."
        assert user.read_text() == "Use short paragraphs.\n"
        assert "No new exchanges" in await extract(app, pilot)
        await pilot.press("escape")
        await submit(app, pilot, "One-off task")
        user.write_text("Hand-edited note.")
        await submit(app, pilot, "/memory")
        assert "No changes needed" in await extract(app, pilot)
        assert user.read_text() == "Hand-edited note."
        assert "No new exchanges" in await extract(app, pilot)
    meta = json.loads((archive / "meta.json").read_text())
    assert meta["title"] == "My title" and meta["manual_title"]
    assert meta["summary"] == "Discussed review style and tests."
    assert meta["last_extracted_seq"] == 6
    _, first, follow_up, second = [json.loads(r.content)["messages"] for r in transport.requests]
    assert "Share one database." in str(first) and "Use short paragraphs." in str(first)
    assert "Initial reply." in str(first)
    assert "Use a separate test database." not in str(follow_up)
    assert "Initial reply." not in str(second) and "Don't share" not in str(second)
    assert "Discussed review style and tests." in str(second) and "My title" not in str(second)
    assert "Hand-edited note." in str(second) and "Use a separate test database." in str(second)
    assert "One-off task" in str(second) and "Follow-up reply." in str(second)

    async with create_agent(config, transport=RecordingTransport([])) as reopened:
        reopened.switch_session(archive.name)
        assert await reopened.extract_memories() == "empty"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_failed_extractions_keep_both_notes_and_retry_the_same_increment(protocol: str) -> None:
    config = provider_config(protocol)
    transport = RecordingTransport([
        text_response(protocol, "Understood."), text_response(protocol, extraction(None, None)),
    ])
    agent = create_agent(config, transport=transport)
    archive = agent.session.path
    project = archive.parent.parent / "memories.md"
    user = Path.home() / ".replux/memories.md"
    project.write_text("Old project note.")
    user.write_text("Old user note.")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(100, 32)) as pilot:
        await submit(app, pilot, "Already processed")
        assert await agent.extract_memories() == "unchanged"
        transport.enqueue(text_response(protocol, "I will use the new rule."))
        await submit(app, pilot, "Apply this new rule")
        before = (archive / "meta.json").read_bytes()
        await submit(app, pilot, "/memory")
        invalid = [
            "broken JSON",
            '{"title":"New","summary":"Rule","project_memory":"Missing user field"}',
            '{"title":"New","summary":false,"user_memory":null,"project_memory":"New"}',
            extraction("New user note.", "文" * 4_001),
            extraction("a" * 6_001, "New project note."),
        ]
        failures = [text_response(protocol, text) for text in invalid]
        failures.append(ControlledSSE(reply_events(protocol, text=extraction("Lost", "Lost"))[:-1]))
        for failure in failures:
            transport.enqueue(failure)
            assert "Extraction failed" in await extract(app, pilot)
            assert project.read_text() == "Old project note." and user.read_text() == "Old user note."
            assert (archive / "meta.json").read_bytes() == before
        transport.enqueue(text_response(protocol, extraction("a" * 6_000, "文" * 4_000)))
        assert "Memories updated" in await extract(app, pilot)
        assert "No new exchanges" in await extract(app, pilot)
    assert len(transport.requests) == 3 + len(failures) + 1
    for request in transport.requests[3:]:
        assert b"Already processed" not in request.content and b"Apply this new rule" in request.content
        assert b"Old project note." in request.content and b"Old user note." in request.content
    assert project.read_text() == "文" * 4_000 and user.read_text() == "a" * 6_000
    assert json.loads((archive / "meta.json").read_text())["last_extracted_seq"] == 6


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_extraction_reads_original_input_and_complete_replies_even_after_compaction(protocol: str) -> None:
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent reply."),
        text_response(protocol, RESPONSE),
        ControlledSSE(reply_events(protocol, text="Unfinished answer.")[:-1]),
        text_response(protocol, PLAN_RESPONSE),
        text_response(protocol, extraction(None, None)),
        text_response(protocol, "Next answer."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Early request")
        await complete_turn(agent, "Another request")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        events = [e async for e in agent.stream_reply("Remember this correction")]
        assert events[-1] == TurnFinished("failed", turn_id=3, step=1)
        agent.switch_mode("plan")
        await complete_turn(agent, "Plan the work")
        assert await agent.extract_memories() == "unchanged"
        agent.switch_mode("work")
        events = await complete_turn(agent, "Continue.")
        assert events[-1] == TurnFinished("completed", turn_id=5, step=1)
    extraction_request, next_request = transport.requests[-2:]
    field = "messages" if protocol == "anthropic" else "input"
    [message] = json.loads(extraction_request.content)[field]
    exchanges = json.loads(message["content"])["exchanges"]
    assert exchanges == [
        {"user": "Early request", "replies": [OLD_REPLY]},
        {"user": "Another request", "replies": ["Recent reply."]},
        {"user": "Remember this correction", "replies": []},
        {"user": "Plan the work", "replies": []},
    ]
    assert b"Review preferences" not in next_request.content and b"Early request" not in next_request.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_extraction_preserves_replies_before_and_after_a_tool_call(protocol: str) -> None:
    Path("notes.txt").write_text("File contents.")
    transport = RecordingTransport([
        tool_response(protocol, read_call("read", "notes.txt")), text_response(protocol, "Read complete."),
        text_response(protocol, extraction(None, None)),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Read my notes")
        assert await agent.extract_memories() == "unchanged"
    field = "messages" if protocol == "anthropic" else "input"
    [message] = json.loads(transport.requests[-1].content)[field]
    text = message["content"]
    assert text.index("Read my notes") < text.index("我先读文件。") < text.index("Read complete.")
    assert "File contents." not in text and "先看文件" not in text and "offline reasoning summary" not in text


async def test_escape_during_extraction_keeps_the_batch_available() -> None:
    paused = ControlledSSE(reply_events(text=extraction("Stale", "Stale")), gate_after=3)
    transport = RecordingTransport([ControlledSSE(), paused, text_response("anthropic", extraction("Fresh", None))])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await submit(app, pilot, "Remember this")
        await submit(app, pilot, "/memory")
        await pilot.press("end", "enter")
        await asyncio.wait_for(paused.blocked.wait(), 2)
        assert "Esc cancel" in screen_text(app)
        await pilot.press("escape")
        await asyncio.wait_for(paused.cancelled.wait(), 2)
        assert not (Path.home() / ".replux/memories.md").exists()
        await submit(app, pilot, "/memory")
        assert "Memories updated" in await extract(app, pilot)
    assert (Path.home() / ".replux/memories.md").read_text() == "Fresh"
    assert b"Remember this" in transport.requests[-1].content


async def test_failed_file_replacement_leaves_the_increment_for_retry() -> None:
    result = extraction(None, "Revised.")
    transport = RecordingTransport([
        ControlledSSE(), text_response("anthropic", result), text_response("anthropic", result),
    ])
    agent = create_agent(provider_config(), transport=transport)
    project = agent.session.path.parent.parent / "memories.md"
    project.write_text("Original.")
    files = set(project.parent.iterdir())
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await submit(app, pilot, "Revise this note")
        await submit(app, pilot, "/memory")
        with patch("os.replace", side_effect=OSError("disk full")):
            assert "Extraction failed" in await extract(app, pilot)
        assert project.read_text() == "Original." and set(project.parent.iterdir()) == files
        assert "Memories updated" in await extract(app, pilot)
    assert project.read_text() == "Revised."
    assert b"Revise this note" in transport.requests[-1].content


async def test_late_extraction_cannot_overwrite_a_newer_batch_or_rewind_progress() -> None:
    paused = ControlledSSE(reply_events(text=extraction("Stale.", "Stale.")), gate_after=3)
    transport = RecordingTransport([
        ControlledSSE(), paused, ControlledSSE(), text_response("anthropic", extraction("Current.", "Current.")),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "First request")
        pending = asyncio.create_task(agent.extract_memories())
        await asyncio.wait_for(paused.blocked.wait(), 2)
        await complete_turn(agent, "Revised request")
        assert await agent.extract_memories() == "updated"
        paused.release.set()
        with pytest.raises(SessionChanged):
            await asyncio.wait_for(pending, 2)
        assert await agent.extract_memories() == "empty"
        assert (agent.session.path.parent.parent / "memories.md").read_text() == "Current."
        assert (Path.home() / ".replux/memories.md").read_text() == "Current."
        assert json.loads((agent.session.path / "meta.json").read_text())["last_extracted_seq"] == 6
