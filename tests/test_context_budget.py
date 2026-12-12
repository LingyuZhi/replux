"""Context budgets through the Agent's public API and native requests."""

from dataclasses import replace
import json
from pathlib import Path
import re
from typing import Any

import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import ReplyCompleted, StepCacheUsage, ToolFinished, TurnFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_mcp_discovery import catalog, config_file
from tests.test_mcp_results import LOOKUP, native_results, result_config, screenshot
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import batch_events, read_call


def budgets(body: dict[str, Any]) -> list[tuple[int, int]]:
    items = body["messages"] if "messages" in body else body["input"]
    return [
        (int(match[1]), int(match[2]))
        for item in items if item.get("role") == "user" and isinstance(item["content"], str)
        if (match := re.fullmatch(r"<context-budget>Context ~(\d+) / (\d+) tokens</context-budget>", item["content"]))
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_draft_and_missing_usage_count_the_full_native_input(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    first = reply_events(protocol, text="文" * 3000)
    del (first[0]["message"] if protocol == "anthropic" else first[-1]["response"])["usage"]
    transport = RecordingTransport([ControlledSSE(first), ControlledSSE(reply_events(protocol))])
    config = replace(provider_config(protocol), context_window=32_000, max_output_tokens=2048)
    async with create_agent(config, transport=transport) as agent:
        empty = agent.context_budget()
        question = "查找" * 1500 + "return x + 1\n" * 300
        draft = agent.context_budget(question)
        assert not transport.requests
        assert draft.context_window == 32_000
        assert 4299 <= draft.input_tokens - empty.input_tokens <= 4301
        events = [event async for event in agent.stream_reply(question)]
        assert [e.input_tokens for e in events if isinstance(e, ReplyCompleted)] == [None]
        follow_up = agent.context_budget("next")
        assert 3100 < follow_up.input_tokens - draft.input_tokens < 3400
        assert [e async for e in agent.stream_reply("next")][-1] == TurnFinished("completed", turn_id=2, step=1)

    one, two = [json.loads(request.content) for request in transport.requests]
    field, system, limit = ("messages", "system", "max_tokens") if protocol == "anthropic" else (
        "input", "instructions", "max_output_tokens",
    )
    assert one[limit] == 2048 and "context_window" not in one
    assert one[system] == two[system] and one["tools"] == two["tools"]
    assert two[field][:len(one[field])] == one[field]
    assert one[field][-1] == {"role": "user", "content": question}
    assert budgets(one) == [(draft.input_tokens, 32_000)]
    assert budgets(two) == [*budgets(one), (follow_up.input_tokens, 32_000)]
    # Only the system prompt, tools and conversation carry input tokens.
    text_bytes = len(one[system].encode()) + sum(len(item["content"].encode()) for item in one[field])
    tools_bytes = len(json.dumps(one["tools"], ensure_ascii=False, separators=(",", ":")).encode())
    assert 20 < draft.input_tokens - (text_bytes + tools_bytes) / 3 < 80


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_same_prefix_adds_only_replayed_response_and_new_input_to_reported_usage(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("文" * 3000, encoding="utf-8")
    tool = batch_events(protocol, (read_call("read", "notes"),))
    reply = reply_events(protocol, text="def f(): pass\n" * 300)
    if protocol == "anthropic":
        tool[0]["message"]["usage"].update(input_tokens=2000, cache_read_input_tokens=36_000, cache_creation_input_tokens=2000)
        reply[0]["message"]["usage"].update(input_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    else:
        tool[-1]["response"]["usage"].update(input_tokens=40_000, input_tokens_details={"cached_tokens": 36_000})
        reply[-1]["response"]["usage"]["input_tokens"] = 0
    transport = RecordingTransport([ControlledSSE(tool), ControlledSSE(reply), ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = [event async for event in agent.stream_reply("read notes")]
        assert [event.result.status for event in events if isinstance(event, ToolFinished)] == ["success"]
        assert [event.input_tokens for event in events if isinstance(event, ReplyCompleted)] == [0]
        # A zero count still calibrates the prefix. The 4200-byte Reply is new.
        assert 1500 < agent.context_budget().input_tokens < 1800
        agent.switch_mode("plan")
        plan = agent.context_budget("check")
        assert plan.input_tokens > 6000
        _ = [event async for event in agent.stream_reply("check")]

    first, second, third = [json.loads(request.content) for request in transport.requests]
    assert budgets(second)[:-1] == budgets(first)
    assert 43_100 < budgets(second)[-1][0] < 43_500
    assert budgets(third) == [*budgets(second), (plan.input_tokens, 128_000)]
    assert first["tools"] == second["tools"] != third["tools"]


@pytest.mark.parametrize("missing", ["input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"])
async def test_partial_anthropic_usage_cannot_replace_a_known_prefix_estimate(missing: str) -> None:
    reply = reply_events()
    usage = {"input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    del usage[missing]
    reply[0]["message"]["usage"] = usage
    transport = RecordingTransport(ControlledSSE(reply))
    async with create_agent(provider_config(), transport=transport) as agent:
        question = "文" * 6000
        draft = agent.context_budget(question)
        events = await complete_turn(agent, question)
        assert agent.context_budget().input_tokens > draft.input_tokens
    assert [event for event in events if isinstance(event, StepCacheUsage)] == [
        StepCacheUsage(usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"), turn_id=1, step=1),
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_loading_a_large_mcp_schema_recounts_the_visible_tools_and_replayed_thinking(
    protocol: str, tmp_path: Path,
) -> None:
    schema = {"type": "object", "properties": {"query": {"type": "string", "description": "说明" * 3000}}}
    docs = catalog(tmp_path / "docs", {"name": "search", "inputSchema": schema})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}, protocol))
    select = batch_events(protocol, (load("load", "docs/search"),))
    if protocol == "anthropic":
        config = replace(config, model="claude-opus-5-5")
        select[0]["message"]["usage"].update(input_tokens=85_000, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        select[2]["delta"]["thinking"] = "推理" * 5000
    else:
        select[-1]["response"]["usage"]["input_tokens"] = 85_000
        select[-1]["response"]["output"][0]["encrypted_content"] = "opaque" * 5000
    transport = RecordingTransport([ControlledSSE(select), ControlledSSE(reply_events(protocol))])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Load search.")
    first, second = [json.loads(request.content) for request in transport.requests]
    assert len(second["tools"]) == len(first["tools"]) + 1
    assert "推理" not in str(second)
    assert 6100 < budgets(second)[-1][0] - budgets(first)[0][0] < 6500


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("image_input", [True, False])
async def test_budget_counts_sent_pixels_and_excludes_opaque_reasoning(
    tmp_path: Path, protocol: str, image_input: bool,
) -> None:
    config = result_config(tmp_path, protocol, image_input=image_input, page={
        "content": [screenshot(4096, 1024, "blue")],
    })
    page = batch_events(protocol, (call("page", LOOKUP, key="page"),))
    if protocol == "anthropic":
        page[0]["message"]["usage"].update(cache_read_input_tokens=0, cache_creation_input_tokens=0)
        page[3]["delta"]["signature"] = "opaque" * 6000
    else:
        page[-1]["response"]["output"][0]["encrypted_content"] = "opaque" * 6000
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")), ControlledSSE(page), text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Show the page.", page="allow_once")
    last = transport.requests[-1]
    assert b"opaqueopaque" in last.content
    assert isinstance(native_results(last)["page"], list) == image_input
    used, _ = budgets(json.loads(last.content))[-1]
    if image_input:
        # The 2048 x 512 model image occupies 1024 patches of 32 x 32 pixels.
        assert 1150 < used < 1550
    else:
        assert 150 < used < 500


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_removing_older_images_invalidates_usage_for_the_previous_prefix(tmp_path: Path, protocol: str) -> None:
    picture = screenshot(512, 512, "green")
    config = result_config(tmp_path, protocol, first={"content": [picture] * 5}, second={"content": [picture] * 4})
    more = batch_events(protocol, (call("second", LOOKUP, key="second"),))
    response = more[0]["message"] if protocol == "anthropic" else more[-1]["response"]
    response["usage"]["input_tokens"] = 85_000
    if protocol == "anthropic":
        response["usage"].update(cache_read_input_tokens=0, cache_creation_input_tokens=0)
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")), tool_response(protocol, call("first", LOOKUP, key="first")),
        ControlledSSE(more), text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Compare both.", first="allow_session")
    first, _, before_trim, after_trim = transport.requests
    assert len(native_results(before_trim)["first"]) == 10
    assert len(native_results(after_trim)["first"]) == 5
    initial, _ = budgets(json.loads(first.content))[0]
    used, _ = budgets(json.loads(after_trim.content))[-1]
    # Four images remain alongside the call records, paths and text for all nine.
    assert 1800 < used - initial < 3000
