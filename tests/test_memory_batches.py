"""Bounded extraction requests and progress across session restarts."""

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest

from replux.agent import create_agent
from replux.context_budget import message_tokens, text_tokens
from replux.llm import LLMError
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_memories import extract, extraction, metered_response
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_sessions_ui import submit
from tests.test_tool_batch import read_call


def payload(protocol: str, body: dict[str, Any], window: int) -> dict[str, Any]:
    anthropic = protocol == "anthropic"
    prompt = body["system" if anthropic else "instructions"]
    [message] = body["messages" if anthropic else "input"]
    reserve = body["max_tokens" if anthropic else "max_output_tokens"]
    assert 0 < reserve < window
    assert text_tokens(prompt) + message_tokens(message) + reserve <= window
    assert body["model"] == "note-model" and "tools" not in body
    return dict(json.loads(message["content"]))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_second_batch_interruption_reopens_at_the_first_unprocessed_turn(protocol: str) -> None:
    original = provider_config(protocol)
    first = "Earliest question " + "甲" * 2_800
    second = "Later question " + "乙" * 2_800
    replies = ["First answer " + "丙" * 650, "Second answer " + "丁" * 650]
    chat = RecordingTransport([text_response(protocol, reply) for reply in replies])
    async with create_agent(original, transport=chat) as agent:
        await complete_turn(agent, first)
        await complete_turn(agent, second)
        archive = agent.session.path
        project = agent.session.project_directory / "memories.md"
    project.write_text("旧" * 1_000)
    user = Path.home() / ".replux/memories.md"
    config = replace(original, memory_model="note-model", context_window=9_000)
    partial = reply_events(protocol, text=extraction("Lost.", "Lost."))[:-1]
    attempts = RecordingTransport([
        metered_response(protocol, extraction(None, "First note."), 0.25), ControlledSSE(partial),
    ])
    resumed = create_agent(config, transport=attempts)
    resumed.switch_session(archive.name)
    app = RepluxApp(resumed, model=config.model)
    async with app.run_test(size=(104, 32)) as pilot:
        await submit(app, pilot, "/memory")
        screen = await extract(app, pilot)
        assert "Extraction failed" in screen and "Earlier batches saved" in screen
        assert "Cost 0.25" in screen
    assert project.read_text() == "First note." and not user.exists()
    assert json.loads((archive / "meta.json").read_text())["last_extracted_seq"] == 3
    batch1, batch2 = [payload(protocol, json.loads(r.content), config.context_window) for r in attempts.requests]
    assert batch1["project_memory"] == "旧" * 1_000 and batch2["project_memory"] == "First note."
    assert batch2["previous_summary"] == "Discussed review style and tests."
    for batch, question, answer in zip((batch1, batch2), (first, second), replies, strict=True):
        question_item, reply_item = batch["exchanges"]
        assert question_item["user"] == question and reply_item["reply"] == answer

    retry = RecordingTransport(metered_response(protocol, extraction("User note.", None), 0.5))
    async with create_agent(config, transport=retry) as reopened:
        reopened.switch_session(archive.name)
        assert await reopened.extract_memories() == "updated"
        assert await reopened.extract_memories() == "empty"
        assert reopened.session.meta.last_extracted_seq == 6
    [request] = retry.requests
    assert payload(protocol, json.loads(request.content), config.context_window) == batch2
    assert project.read_text() == "First note." and user.read_text() == "User note."
    usage = [json.loads(line) for line in (archive / "memory_usage.jsonl").read_text().splitlines()]
    assert [row["cost"] for row in usage] == [0.25, None, 0.5]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_resume_inside_a_turn_keeps_the_next_complete_step_and_its_tool_pairs(protocol: str) -> None:
    Path("first").write_text("甲" * 870)
    Path("next").write_text("乙" * 430)
    transport = RecordingTransport([
        tool_response(protocol, read_call("same", "first")),
        tool_response(protocol, read_call("same", "next"), read_call("also", "next")),
        text_response(protocol, "Both reads matched."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Compare these files.")
        archive = agent.session.path
    config = replace(provider_config(protocol), memory_model="note-model", context_window=2_400)
    attempts = RecordingTransport([
        text_response(protocol, extraction(None, "Use this first.")), text_response(protocol, "bad response"),
    ])
    async with create_agent(config, transport=attempts) as resumed:
        resumed.switch_session(archive.name)
        with pytest.raises(LLMError, match="Invalid memory JSON"):
            await resumed.extract_memories()
    retry = RecordingTransport(text_response(protocol, extraction(None, None)))
    async with create_agent(config, transport=retry) as resumed:
        resumed.switch_session(archive.name)
        assert await resumed.extract_memories() == "unchanged"
        assert await resumed.extract_memories() == "empty"

    first, second, last = [
        payload(protocol, json.loads(r.content), config.context_window) for r in [*attempts.requests, *retry.requests]
    ]
    assert first["exchanges"][0]["user"] == "Compare these files."
    assert [e.get("step") for e in first["exchanges"]] == [None, 1, 1]
    assert "甲" * 870 in first["exchanges"][-1]["output"]
    assert second == last and second["project_memory"] == "Use this first."
    assert [e["step"] for e in second["exchanges"]] == [2, 2, 2, 3]
    assert [e["call_id"] for e in second["exchanges"] if "call_id" in e] == ["same", "also"]
    assert second["exchanges"][-1]["reply"] == "Both reads matched."


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_oversized_records_keep_tool_identity_and_allow_later_exchanges(protocol: str) -> None:
    Path("report").write_text("Report start\n" + "中" * 6_000 + "\nLast check passed.")
    chat = RecordingTransport([
        tool_response(protocol, read_call("report-id", "report")),
        text_response(protocol, "Report reviewed."), text_response(protocol, "Next reply."),
    ])
    async with create_agent(provider_config(protocol), transport=chat) as agent:
        await complete_turn(agent, 'First request "' + '长"\n' * 3_000 + "end of request.")
        await complete_turn(agent, "Next request.")
        archive = agent.session.path
    config = replace(provider_config(protocol), memory_model="note-model", context_window=1_600)
    transport = RecordingTransport([
        text_response(protocol, extraction("Keep this.", None)),
        *[text_response(protocol, extraction(None, None)) for _ in range(5)],
    ])
    async with create_agent(config, transport=transport) as resumed:
        resumed.switch_session(archive.name)
        assert await resumed.extract_memories() == "updated"
        assert await resumed.extract_memories() == "empty"
    batches = [payload(protocol, json.loads(r.content), config.context_window) for r in transport.requests]
    assert all(batch["user_memory"] == "Keep this." for batch in batches[1:])
    question, before, tool, after, later, answer = [e for batch in batches for e in batch["exchanges"]]
    assert question["user"].startswith("First request") and question["user"].endswith("end of request.")
    assert "omitted" in question["user"] and "omitted" in tool["output"]
    assert tool["call_id"] == "report-id" and tool["tool"] == "read_file" and tool["status"] == "success"
    assert "report" in tool["arguments"]
    assert "Report start" in tool["output"] and "Last check passed." in tool["output"]
    assert before["reply"] == "我先读文件。" and after["reply"] == "Report reviewed."
    assert later["user"] == "Next request." and answer["reply"] == "Next reply."
