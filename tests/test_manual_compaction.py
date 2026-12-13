"""Idle compaction through public events and the next native model request."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import CompactionFinished, CompactionStarted, CompactionUsage, TurnFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, thinking_events
from tests.test_context_budget import budgets
from tests.test_mcp_discovery import config_file, records, server
from tests.test_mcp_tool_calls import call, load, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call


SUMMARY = """1. Primary Request and Intent
Keep the API stable.
2. Key Technical Concepts
None
3. Files and Code Sections
api.py
4. Errors and Fixes
None
5. Problem Solving
Confirmed the public interface.
6. All User Messages
"Translate <summary>Details</summary>."
7. Pending Tasks
Check callers.
8. Current Work
Review complete.
9. Next Step
Read the tests."""
RESPONSE = f"<analysis>private draft</analysis>\n<summary>\n{SUMMARY}\n</summary>"
OLD_REPLY = "Old details. " * 600


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("focus", ["", "Keep API names and 中文注释."])
async def test_manual_compaction_reuses_the_prefix_and_only_commits_the_summary(
    protocol: str, focus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    config = replace(provider_config(protocol), thinking_effort="high", max_output_tokens=4096)
    if protocol == "anthropic":
        config = replace(config, base_url="https://api.anthropic.com", thinking={"type": "adaptive"})
        summary = thinking_events(text=RESPONSE)
        summary[0]["message"]["usage"].update(input_tokens=67, cache_read_input_tokens=0, cache_creation_input_tokens=48)
    else:
        summary = reply_events(protocol, text=RESPONSE)
        summary[-1]["response"]["usage"].update(input_tokens=67, input_tokens_details={"cached_tokens": 0})
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent answer."),
        ControlledSSE(summary), text_response(protocol, "Continued."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Translate <summary>Details</summary>.")
        await complete_turn(agent, "Recent request.")
        started, usage, result = [event async for event in agent.compact(focus)]
        assert started == CompactionStarted()
        assert usage == CompactionUsage(67, 5, 0, 48 if protocol == "anthropic" else None)
        assert isinstance(result, CompactionFinished) and result.reason == "completed"
        assert not list(tmp_path.rglob("*"))
        assert result.before_tokens is not None and result.after_tokens is not None
        assert result.after_tokens == agent.context_budget().input_tokens < result.before_tokens < 102_400
        assert (await complete_turn(agent, "Continue."))[-1] == TurnFinished("completed", turn_id=3, step=1)

    _, recent, compact, resumed = [json.loads(r.content) for r in transport.requests]
    field = "messages" if protocol == "anthropic" else "input"
    prefix = recent[field][:-3]
    assert compact[field][:-1] == prefix
    assert compact[field][-1]["role"] == "user"
    prompt = compact[field][-1]["content"]
    assert prompt.startswith("Do not call tools.") and prompt.endswith("Do not call tools.")
    assert prompt.index("<analysis>") < prompt.index("<summary>")
    assert ("Focus:" in prompt) == bool(focus) and focus in prompt
    for phrase in ("verbatim", "environment", "Mode Reminder", "tool results", "internal instructions"):
        assert phrase in prompt
    headings = [line for line in SUMMARY.splitlines() if line[0].isdigit()]
    assert [line for line in prompt.splitlines() if line in headings] == headings
    if protocol == "openai":
        assert compact.pop("tool_choice") == "none"
    assert {**compact, field: recent[field]} == recent
    items = resumed[field]
    assert items[0] == recent[field][0]
    assert SUMMARY in items[1]["content"] and "re-read" in items[2]["content"]
    assert items[3:6] == recent[field][-3:] and "Recent answer." in str(items[6])
    assert items[-1]["content"] == "Continue."
    assert sum(SUMMARY in str(item.get("content")) for item in items) == 1
    assert budgets(resumed)[-1][0] > result.after_tokens
    for hidden in (OLD_REPLY, "private draft", "Do not call tools.", "Keep API names"):
        assert hidden not in str(items)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_no_older_step_skips_without_a_request_or_turn(protocol: str) -> None:
    transport = RecordingTransport([text_response(protocol, "First."), text_response(protocol, "Second.")])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        for count in range(2):
            [result] = [event async for event in agent.compact()]
            assert isinstance(result, CompactionFinished) and result.reason == "skipped"
            assert "no older" in result.detail.lower()
            assert len(transport.requests) == count
            events = await complete_turn(agent, f"Task {count}")
            assert events[-1] == TurnFinished("completed", turn_id=count + 1, step=1)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_summary_containing_tool_calls_is_rejected_before_permissions_or_execution(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "docs.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log)}, protocol))
    calls = batch_events(protocol, (
        write_call("write", "unexpected.txt", "unexpected"), call("query", "mcp__docs__lookup", key="query"),
    ))
    if protocol == "anthropic":
        calls[6]["delta"]["text"] = RESPONSE
    else:
        calls[-1]["response"]["output"][1]["content"][0]["text"] = RESPONSE
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")), text_response(protocol, OLD_REPLY),
        text_response(protocol, "Recent answer."), ControlledSSE(calls), text_response(protocol, "Still here."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Load the lookup tool.")
        await complete_turn(agent, "Recent request.")
        started, usage, result = [event async for event in agent.compact()]
        assert isinstance(started, CompactionStarted) and isinstance(usage, CompactionUsage)
        assert isinstance(result, CompactionFinished) and result.reason == "failed" and "tool" in result.detail
        await complete_turn(agent, "Continue.")
    assert "mcp__docs__lookup" in [tool["name"] for tool in json.loads(transport.requests[-2].content)["tools"]]
    assert not any(m.get("method") == "tools/call" for m in records(log))
    assert not (tmp_path / "unexpected.txt").exists()
    assert OLD_REPLY in transport.requests[-1].content.decode()
    assert b"private draft" not in transport.requests[-1].content


async def test_openai_rejects_a_streamed_call_even_when_the_final_output_only_contains_text() -> None:
    events = batch_events("openai", (read_call("read", "notes"),))
    events[-1]["response"]["output"] = reply_events("openai", text=RESPONSE)[-1]["response"]["output"]
    transport = RecordingTransport([
        text_response("openai", OLD_REPLY), text_response("openai", "Recent."), ControlledSSE(events),
    ])
    async with create_agent(provider_config("openai"), transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Recent request.")
        result = [event async for event in agent.compact()][-1]
        assert isinstance(result, CompactionFinished) and result.reason == "failed" and "tool" in result.detail


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_rejected_plan_mode_summary_does_not_change_work_mode_replay(
    protocol: str, tmp_path: Path,
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(tmp_path / "docs")}, protocol))
    if protocol == "anthropic":
        config = replace(config, model="claude-opus-5-5")
        first = thinking_events(text=OLD_REPLY)
        signature = "opaque-signature"
    else:
        first = reply_events(protocol, text=OLD_REPLY)
        signature = "opaque-offline-data"
        first[-1]["response"]["output"].insert(0, {
            "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": signature,
        })
    transport = RecordingTransport([
        ControlledSSE(first), text_response(protocol, "Recent answer."), text_response(protocol, "No summary."),
        text_response(protocol, "Continued."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Recent request.")
        agent.switch_mode("plan")
        result = [event async for event in agent.compact()][-1]
        assert isinstance(result, CompactionFinished) and result.reason == "failed"
        agent.switch_mode("work")
        await complete_turn(agent, "Continue.")

    _, work, compact, resumed = [json.loads(request.content) for request in transport.requests]
    field = "messages" if protocol == "anthropic" else "input"
    assert signature in str(work[field])
    assert "write_file" not in [tool["name"] for tool in compact["tools"]]
    assert resumed["tools"] == work["tools"] and resumed[field][:-4] == work[field]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("failure", [
    "refusal", "truncated", "empty", "missing", "empty_section", "nested_draft", "draft_only", "unclosed", "long",
])
async def test_failed_summary_preserves_original_history_and_usage_calibration(
    protocol: str, failure: str,
) -> None:
    text = {
        "empty": "", "missing": RESPONSE.replace("4. Errors and Fixes", ""),
        "empty_section": RESPONSE.replace("Check callers.", " "),
        "nested_draft": RESPONSE.replace("Check callers.", "<analysis>private draft</analysis>"),
        "draft_only": f"<analysis>\n<summary>\n{SUMMARY}\n</summary>\n</analysis>",
        "unclosed": RESPONSE.removesuffix("</summary>"), "long": RESPONSE.replace("api.py", OLD_REPLY * 2),
    }.get(failure, RESPONSE)
    invalid = reply_events(protocol, refusal=failure == "refusal", text=text)
    recent = reply_events(protocol, text="Recent answer.")
    if protocol == "anthropic":
        recent[0]["message"]["usage"].update(input_tokens=9500, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        if failure == "truncated":
            invalid[-2]["delta"]["stop_reason"] = "max_tokens"
        elif failure == "empty":
            del invalid[0]["message"]["usage"], invalid[-2]["usage"]
    else:
        recent[-1]["response"]["usage"]["input_tokens"] = 9500
        if failure == "truncated":
            invalid[-1]["type"] = "response.incomplete"
            invalid[-1]["response"]["status"] = "incomplete"
        elif failure == "empty":
            del invalid[-1]["response"]["usage"]
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), ControlledSSE(recent), ControlledSSE(invalid),
        text_response(protocol, "Continued."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Recent request.")
        before = agent.context_budget("Next.")
        _, usage, result = [event async for event in agent.compact()]
        assert isinstance(result, CompactionFinished) and result.reason == "failed" and result.detail
        assert isinstance(usage, CompactionUsage)
        if failure == "empty":
            assert usage == CompactionUsage()
        elif failure == "truncated":
            assert (usage.input_tokens, usage.output_tokens) == (11, 5)
        assert before == agent.context_budget("Next.")
        await complete_turn(agent, "Next.")
    _, previous, _, resumed = [json.loads(r.content) for r in transport.requests]
    field = "messages" if protocol == "anthropic" else "input"
    assert resumed[field][:-4] == previous[field]
    assert "Recent answer." in str(resumed[field][-4])
    assert budgets(resumed)[-1][0] == before.input_tokens


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_recent_complete_steps_keep_the_batch_but_drop_prefix_bound_reasoning(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "one").write_text("First fact.", encoding="utf-8")
    (tmp_path / "two").write_text("Second fact.", encoding="utf-8")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 3),
        tool_response(protocol, read_call("a", "one"), read_call("b", "two")),
        text_response(protocol, "Read both."), text_response(protocol, RESPONSE),
        text_response(protocol, "Continued."),
    ])
    config = replace(provider_config(protocol), context_window=32_000)
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review the API.")
        await complete_turn(agent, "Compare the two files.")
        result = [event async for event in agent.compact()][-1]
        assert isinstance(result, CompactionFinished) and result.reason == "completed"
        repeat = [event async for event in agent.compact()][-1]
        assert isinstance(repeat, CompactionFinished) and repeat.reason == "skipped"
        await complete_turn(agent, "Continue.")

    _, _, previous, compact, resumed = transport.requests
    signature = b"tool-signature" if protocol == "anthropic" else b"opaque-offline-data"
    assert signature in previous.content and signature not in resumed.content
    assert not native_calls(json.loads(compact.content)) and b"Compare the two files." not in compact.content
    assert native_calls(json.loads(resumed.content)) == native_calls(json.loads(previous.content))
    assert result_pairs(protocol, resumed) == result_pairs(protocol, previous)
    assert b"Compare the two files." in resumed.content and b"Read both." in resumed.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelling_before_start_or_during_the_stream_keeps_the_last_turn(protocol: str) -> None:
    pending = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=2)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent answer."), pending,
        text_response(protocol, "Continued."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        empty = agent.compact()
        agent.cancel()
        [skipped] = [event async for event in empty]
        assert isinstance(skipped, CompactionFinished) and skipped.reason == "skipped"
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Recent request.")
        early = agent.compact()
        agent.cancel()
        assert [event async for event in early] == [CompactionStarted(), CompactionFinished("cancelled")]
        assert len(transport.requests) == 2
        before = agent.context_budget()
        stream = agent.compact()
        await asyncio.wait_for(pending.blocked.wait(), 2)
        agent.cancel()
        await asyncio.wait_for(agent.wait_idle(), 2)
        assert pending.closed and agent.is_idle
        assert [event async for event in stream] == [
            CompactionStarted(), CompactionUsage(11 if protocol == "anthropic" else None),
            CompactionFinished("cancelled"),
        ]
        assert agent.context_budget() == before
        await complete_turn(agent, "Continue.")
    assert OLD_REPLY in transport.requests[-1].content.decode()
