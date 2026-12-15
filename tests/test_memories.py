"""Long-term notes in native requests, session archives and the memory menu."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from textual.pilot import Pilot

from replux.agent import create_agent
from replux.config import ConfigError, load_config
from replux.events import CompactionFinished, PermissionRequested, TurnFinished
from replux.sessions import SessionChanged
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, thinking_events, turn_input
from tests.test_config import PROVIDERS_YAML, VALID_YAML
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_discovery import config_file, server
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN, TAGGED_REPLY, plan_response
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_tool_batch import read_call
from tests.test_write_file import write_call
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
    transport = RecordingTransport([
        text_response("anthropic", "OK."), text_response("anthropic", extraction(None, None)),
        text_response("anthropic", "Ready."),
    ])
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
            await pilot.press("escape", "end", "enter")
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
    same, memory, fresh = [json.loads(r.content)["messages"] for r in transport.requests]
    assert "Same session" in str(memory)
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
async def test_memory_model_only_changes_extraction_requests(protocol: str) -> None:
    path = Path("config.yaml")
    document, indent = (PROVIDERS_YAML, "    ") if protocol == "anthropic" else (VALID_YAML, "")
    document = document.replace("protocol: anthropic", f"protocol: {protocol}")
    for bad in ("null", "42", "'  '"):
        path.write_text(document + f"{indent}memory_model: {bad}\n")
        with pytest.raises(ConfigError, match="memory_model must be a non-empty string"):
            load_config(path)
    path.write_text(document + f"{indent}memory_model: note-model\n{indent}classifier_model: classifier\n")
    config = load_config(path)
    transport = RecordingTransport([
        text_response(protocol, "First."), text_response(protocol, extraction(None, None)),
        text_response(protocol, "Second."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "One")
        before = agent.context_budget()
        assert await agent.extract_memories() == "unchanged"
        assert agent.context_budget() == before
        assert (await complete_turn(agent, "Two"))[-1] == TurnFinished("completed", turn_id=2, step=1)
    first, memory, second = [json.loads(r.content) for r in transport.requests]
    assert first["model"] == second["model"] == config.model
    assert memory["model"] == "note-model" and "tools" not in memory


def metered_response(protocol: str, text: str, cost: float) -> ControlledSSE:
    events = reply_events(protocol, text=text)
    if protocol == "anthropic":
        events[0]["message"]["usage"].update(input_tokens=123, cache_read_input_tokens=45, cache_creation_input_tokens=6)
        events[-2]["usage"].update(output_tokens=17, cost=cost)
    else:
        events[-1]["response"]["usage"].update(
            input_tokens=123, output_tokens=17, input_tokens_details={"cached_tokens": 45, "cache_write_tokens": 6},
            cost=cost,
        )
    return ControlledSSE(events)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_menu_shows_only_reported_extraction_usage_including_failed_attempts(protocol: str) -> None:
    config = replace(provider_config(protocol), memory_model="note-model")
    transport = RecordingTransport([
        metered_response(protocol, "Chat.", 1.0), metered_response(protocol, "invalid", 0.125),
        metered_response(protocol, extraction(None, None), 0.0),
    ])
    agent = create_agent(config, transport=transport)
    archive = agent.session.path
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(100, 30)) as pilot:
        await submit(app, pilot, "Remember this.")
        await submit(app, pilot, "/memory")
        screen = await extract(app, pilot)
        assert "Extraction failed" in screen and "Cost 0.125" in screen
        screen = await extract(app, pilot)
        assert "No changes needed" in screen and "Cost 0.125" in screen
        assert "Input 246" in screen and "Output 34" in screen and "Cache read 90" in screen and "write 12" in screen
    usage = [json.loads(line) for line in (archive / "memory_usage.jsonl").read_text().splitlines()]
    assert [(r["model"], r["cost"]) for r in usage] == [("note-model", 0.125), ("note-model", 0.0)]
    assert all(r["input_tokens"] == 123 and r["output_tokens"] == 17 for r in usage)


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
        await submit(app, pilot, "/MeMoRy")
        assert "Extract memories now" in screen_text(app) and len(transport.requests) == 1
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
        await submit(app, pilot, "/SeSsIoNs")
        assert "Review preferences" in screen_text(app) and len(transport.requests) == 2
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
    full_plan = PLAN.replace("1. Edit notes.txt.", "1. Edit notes.txt.\n" + "   Keep this detail.\n" * 80)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent reply."),
        text_response(protocol, RESPONSE),
        ControlledSSE(reply_events(protocol, text="Unfinished answer.")[:-1]),
        text_response(protocol, TAGGED_REPLY), plan_response(protocol, full_plan),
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
        await complete_turn(agent, "Discuss these tags")
        await complete_turn(agent, "Plan the work")
        assert await agent.extract_memories() == "unchanged"
        agent.switch_mode("work")
        events = await complete_turn(agent, "Continue.")
        assert events[-1] == TurnFinished("completed", turn_id=6, step=1)
    extraction_request, next_request = transport.requests[-2:]
    field = "messages" if protocol == "anthropic" else "input"
    [message] = json.loads(extraction_request.content)[field]
    exchanges = json.loads(message["content"])["exchanges"]
    assert [e["user"] for e in exchanges if "user" in e] == [
        "Early request", "Another request", "Remember this correction", "Discuss these tags", "Plan the work",
    ]
    assert [e["reply"] for e in exchanges if "reply" in e] == [OLD_REPLY, "Recent reply.", TAGGED_REPLY]
    assert [e["plan"] for e in exchanges if "plan" in e] == [full_plan]
    assert all(e.get("tool") != "request_plan_approval" for e in exchanges)
    for excluded in ("Unfinished answer.", "private draft", "Keep the API stable."):
        assert excluded not in message["content"]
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
    assert text.index("Read my notes") < text.index("我先读文件。") < text.index("File contents.") < text.index("Read complete.")
    assert "先看文件" not in text and "offline reasoning summary" not in text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_extraction_uses_redacted_structured_tool_evidence(tmp_path: Path, protocol: str) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(tmp_path / "docs", "outcomes", env={"KEY": "private-key"}),
    }, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, call("bad", "mcp__docs__lookup", query="structured")),
        tool_response(protocol, call("fixed", "mcp__docs__lookup", query="replux/123")),
        text_response(protocol, "Found it."), text_response(protocol, extraction(None, None)),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Find the issue.", bad="allow_session")
        assert await agent.extract_memories() == "unchanged"
    [message] = json.loads(transport.requests[-1].content)["messages" if protocol == "anthropic" else "input"]
    evidence = json.loads(message["content"])["exchanges"]
    bad, fixed = [e for e in evidence if e.get("tool") == "mcp__docs__lookup"]
    assert bad["status"] == "error" and "Specify a repository." in bad["output"]
    assert fixed["status"] == "success" and "replux/123" in fixed["output"]
    assert "private-key" not in message["content"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_verified_fix_replaces_stale_project_advice_after_compaction(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    Path("check.sh").write_text(
        "echo log-only-value\n"
        "grep -q isolated db.conf || { echo 'Shared database conflict'; exit 7; }\n"
        "echo 'Parallel checks passed'\n"
    )
    Path("db.conf").write_text("shared")
    config = provider_config(protocol)
    old = "Parallel checks always fail. Disable them."
    corrected = "For parallel checks here, isolate the database. Verified by check.sh."
    check = command_call("check", "bash check.sh", tail_lines=1)
    transport = RecordingTransport([
        tool_response(protocol, check, write_call("skip", "unused", "unused")),
        text_response(protocol, "Perhaps parallel checks are broken. " + OLD_REPLY),
        tool_response(protocol, write_call("fix", "db.conf", "isolated")),
        tool_response(protocol, check), text_response(protocol, "Isolation fixed the conflict."),
        text_response(protocol, RESPONSE), text_response(protocol, extraction(None, corrected)),
        text_response(protocol, "New task."), text_response(protocol, "Other project."),
    ])
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    project = agent.session.project_directory / "memories.md"
    project.write_text(old)
    agent.switch_session()
    await complete_turn(agent, "Diagnose parallel checks.")
    await complete_turn(agent, "Check the database setting and verify.")
    assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(100, 30)) as pilot:
        await submit(app, pilot, "/memory")
        assert "Memories updated" in await extract(app, pilot)
        await pilot.press("home", "enter")
        assert corrected in screen_text(app) and old not in screen_text(app)
        await pilot.press("escape", "escape")
        await submit(app, pilot, "/session")
        await pilot.press("enter")
        await submit(app, pilot, "New task")
    monkeypatch.chdir(tmp_path)
    async with create_agent(config, transport=transport) as other:
        await complete_turn(other, "Other project")

    request, fresh, separate = [json.loads(r.content) for r in transport.requests[-3:]]
    field = "messages" if protocol == "anthropic" else "input"
    [message] = request[field]
    evidence = json.loads(message["content"])
    assert evidence["project_memory"] == old and message["content"].count(old) == 1
    assert "log-only-value" not in message["content"] and "Keep the API stable." not in message["content"]
    calls = [e for e in evidence["exchanges"] if "call_id" in e]
    assert [(e["turn"], e["step"], e["call_id"], e["status"]) for e in calls] == [
        (1, 1, "check", "error"), (1, 1, "skip", "skipped"),
        (2, 1, "fix", "success"), (2, 2, "check", "success"),
    ]
    assert calls[0]["tool"] == "run_command" and "bash check.sh" in calls[0]["arguments"]
    assert calls[0]["exit_code"] == 7 and "Shared database conflict" in calls[0]["output"]
    assert "isolated" in calls[2]["arguments"] and "Parallel checks passed" in calls[3]["output"]
    assert fresh[field][1]["content"] == corrected and fresh[field][2:] == turn_input("New task")
    assert separate[field][1:] == turn_input("Other project")


async def test_interrupted_turns_keep_known_actions_and_distinguish_unknown_from_skipped() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", write_call("cancel", "never", "unused")),
        tool_response("anthropic", write_call("saved", "data", "saved")),
        ControlledSSE(reply_events(text="Everything passed.")[:-1]),
        tool_response("anthropic", read_call("read", "data"), write_call("pending", "out", "pending"),
                      write_call("later", "later", "later")),
        text_response("anthropic", extraction(None, None)),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        async for event in agent.stream_reply("Cancel before writing."):
            if isinstance(event, PermissionRequested):
                agent.cancel()
        assert event == TurnFinished("cancelled", turn_id=1, step=1)
        async for event in agent.stream_reply("Save the data."):
            if isinstance(event, PermissionRequested):
                agent.resolve_permission(event.request_id, "allow_once")
        assert event == TurnFinished("failed", turn_id=2, step=2)
        path = agent.session.path
        stream = agent.stream_reply("Read, then write twice.")
        async for event in stream:
            if isinstance(event, PermissionRequested):
                assert event.call_id == "pending"
                snapshot = {file: file.read_bytes() for file in (path / "messages.jsonl", path / "meta.json")}
                break
        await stream.aclose()
        for file, data in snapshot.items():
            file.write_bytes(data)
        agent.switch_session(path.name)
        assert await agent.extract_memories() == "unchanged"
    [message] = json.loads(transport.requests[-1].content)["messages"]
    assert "Everything passed." not in message["content"]
    evidence = json.loads(message["content"])["exchanges"]
    assert [(e["call_id"], e["status"]) for e in evidence if "call_id" in e] == [
        ("cancel", "skipped"), ("saved", "success"), ("read", "success"),
        ("pending", "unknown"), ("later", "skipped"),
    ]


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


async def test_menu_only_reports_saved_batches_after_progress_is_durable() -> None:
    result = extraction(None, None)
    transport = RecordingTransport([
        ControlledSSE(), text_response("anthropic", result), text_response("anthropic", result),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(96, 26)) as pilot:
        await submit(app, pilot, "Remember my preference")
        await submit(app, pilot, "/memory")
        with patch("os.replace", side_effect=OSError("disk full")):
            screen = await extract(app, pilot)
        assert "Extraction failed" in screen and "Earlier batches saved" not in screen
        assert "No changes needed" in await extract(app, pilot)
    assert transport.requests[1].content == transport.requests[2].content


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
