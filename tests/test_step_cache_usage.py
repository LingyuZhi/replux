"""Per-Step cache reads through the Agent and the outgoing HTTP requests."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import PlanCompleted, ReplyCompleted, StepCacheUsage, ToolFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_plan_delivery import plan_events
from tests.test_tool_batch import batch_events, read_call, result_pairs


@pytest.mark.parametrize(
    ("protocol", "base_url", "auto_cache_control"),
    [
        ("anthropic", "https://api.anthropic.com", True),
        ("anthropic", "https://gateway.example/anthropic/v2", False),
        ("openai", "https://api.openai.com/v1", False),
    ],
)
async def test_each_request_reports_cache_reads_for_its_tool_reply_or_plan_step(
    protocol: str, base_url: str, auto_cache_control: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("cached example\n", encoding="utf-8")
    tool = batch_events(protocol, (read_call("read", "notes.txt"),))
    reply = reply_events(protocol, text="Read the notes.")
    plan = plan_events(protocol)
    if protocol == "anthropic":
        tool[0]["message"]["usage"]["cache_read_input_tokens"] = 0
        reply[0]["message"]["usage"].update(cache_read_input_tokens=3, cache_creation_input_tokens=4)
        reply.insert(-2, {
            "type": "message_delta", "delta": {"stop_reason": None},
            "usage": {"cache_read_input_tokens": 7, "output_tokens": 2},
        })
        plan[0]["message"]["usage"]["cache_creation_input_tokens"] = 8
        plan[-2]["usage"]["cache_creation_input_tokens"] = 0
    else:
        tool[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] = 0
        reply[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] = 7
        plan[0]["response"]["usage"] = {"input_tokens_details": {"cached_tokens": 4}}
        plan[-1]["response"]["usage"]["input_tokens_details"] = {"cache_write_tokens": 8}
    transport = RecordingTransport([ControlledSSE(tool), ControlledSSE(reply), ControlledSSE(plan)])
    config = replace(provider_config(protocol), base_url=base_url)
    async with create_agent(config, transport=transport) as agent:
        events = [event async for event in agent.stream_reply("read notes.txt")]
        agent.switch_mode("plan")
        events.extend([event async for event in agent.stream_reply("plan an update")])

    assert [(e.turn_id, e.step, e.cache_read_input_tokens) for e in events if isinstance(e, StepCacheUsage)] == [
        (1, 1, 0), (1, 2, 7), (2, 1, None),
    ]
    assert [(e.turn_id, e.step, type(e)) for e in events if isinstance(e, (ToolFinished, ReplyCompleted, PlanCompleted))] == [
        (1, 1, ToolFinished), (1, 2, ReplyCompleted), (2, 1, ToolFinished), (2, 1, PlanCompleted),
    ]
    assert [e.cache_creation_input_tokens for e in events if isinstance(e, StepCacheUsage)] == (
        [None, 4, 0] if protocol == "anthropic" else [0, 0, 8]
    )
    assert [(e.input_tokens, e.output_tokens) for e in events if isinstance(e, (ReplyCompleted, PlanCompleted))] == [
        (11, 5), (11, 20 if protocol == "anthropic" else 5),
    ]
    first, second, third = transport.requests
    assert result_pairs(protocol, second)[0][1]["output"] == "1\tcached example"
    for request in (first, second, third):
        body = json.loads(request.content)
        if auto_cache_control:
            assert body["cache_control"] == {"type": "ephemeral"}
        else:
            assert "cache_control" not in body
        assert "prompt_cache_key" not in body and "prompt_cache_retention" not in body


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cache_reads_survive_a_response_cleanup_error(protocol: str) -> None:
    response = reply_events(protocol)
    if protocol == "anthropic":
        response[0]["message"]["usage"]["cache_read_input_tokens"] = 5
    else:
        response[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] = 5
    transport = RecordingTransport(ControlledSSE(response, close_error=RuntimeError("cleanup defect")))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        records = []
        with pytest.raises(RuntimeError, match="cleanup defect"):
            async for event in agent.stream_reply("read"):
                if isinstance(event, StepCacheUsage):
                    records.append(event)
    assert records == [StepCacheUsage(5, 0 if protocol == "openai" else None, turn_id=1, step=1)]
