"""MCP failures and interrupted Turns through native requests, events and stdio."""

import asyncio
import json
from pathlib import Path

from mcp import ClientSession
import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import (
    AgentFailed, PermissionRequested, StepCacheUsage, ToolFinished, ToolStarted, TurnFinished, UserMessageAccepted,
)
from tests.support import EXPECTED_STEP_LIMIT, RecordingTransport
from tests.test_mcp_discovery import catalog, config_file, records, server, wait_blocked
from tests.test_mcp_tool_calls import call, load, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import read_call, result_pairs


LOOKUP = "mcp__docs__lookup"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("query,code,reason", [
    ("ambiguous", "mcp_tool_error", "Specify the project name."),
    ("structured", "mcp_tool_error", "Specify a repository."),
    ("explanation", "mcp_tool_error", "Lookup failed."),
    ("parse", "mcp_protocol_error", "Invalid escape in query."),
    ("limit", "mcp_protocol_error", "Request quota exceeded."),
    ("quota", "mcp_protocol_error", "Request quota exceeded."),
    ("invalid", "mcp_protocol_error", "Use a numeric issue ID."),
])
async def test_model_corrects_a_rejected_call_in_the_same_turn(
    tmp_path: Path, protocol: str, query: str, code: str, reason: str,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(log, "outcomes", env={"KEY": 'private-key"quoted'}, tool_timeout_seconds=0.5),
    }, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(
            protocol, call("bad", LOOKUP, query=query), call("later", LOOKUP), read_call("after", "notes"),
        ),
        tool_response(protocol, call("fixed", LOOKUP, query="replux/123")),
        text_response(protocol, "Found the issue."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Find the issue.", bad="allow_session")
    assert events[-1] == TurnFinished("completed", turn_id=1, step=4)
    assert not any(isinstance(e, AgentFailed) for e in events)
    assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["load", "bad", "fixed"]
    _, _, repair, final = transport.requests
    pairs = result_pairs(protocol, repair)
    assert [(key, result["status"]) for key, result in pairs] == [
        ("load", "success"), ("bad", "error"), ("later", "skipped"), ("after", "skipped"),
    ]
    error = dict(pairs)["bad"]
    assert error["error_code"] == code
    if query == "structured":
        assert error["details"]["data"] == {"message": reason, "key": "[redacted]"}
        assert reason not in error["output"]
    else:
        assert reason in error["output"]
    if query == "invalid":
        assert "Supply the number without a prefix." in str(error["details"])
    if query == "explanation":
        assert "Add a project ID." in str(error["details"])
    assert all("earlier" in result["output"] for _, result in pairs[-2:])
    assert "private-key" not in repr(events) and b"private-key" not in final.content
    assert [key for key, _, _ in native_calls(json.loads(final.content))] == ["load", "bad", "later", "after", "fixed"]
    assert result_pairs(protocol, final) == [
        (e.call_id, json.loads(e.result.to_json())) for e in events if isinstance(e, ToolFinished)
    ]
    assert json.loads(dict(result_pairs(protocol, final))["fixed"]["output"]) == {"query": "replux/123"}
    messages = records(log)
    assert sum("pid" in m for m in messages) == 1
    assert [m["params"]["arguments"] for m in messages if m.get("method") == "tools/call"] == [
        {"query": query}, {"query": "replux/123"},
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_failure_keeps_sibling_results_and_skips_the_remote_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("replux/123", encoding="utf-8")
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log)}, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(
            protocol, read_call("missing", "absent"), read_call("found", "notes"),
            call("skip", LOOKUP, query="guess"), read_call("after", "notes"),
        ),
        tool_response(protocol, call("fixed", LOOKUP, query="replux/123")),
        text_response(protocol, "Found the issue."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Look up the issue from the notes.", fixed="allow_once")
    pairs = result_pairs(protocol, transport.requests[2])
    assert [(key, result["status"]) for key, result in pairs] == [
        ("load", "success"), ("missing", "error"), ("found", "success"), ("skip", "skipped"), ("after", "skipped"),
    ]
    assert dict(pairs)["found"]["output"] == "1\treplux/123"
    assert [m["params"]["arguments"] for m in records(log) if m.get("method") == "tools/call"] == [
        {"query": "replux/123"},
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_step_limit_keeps_the_last_mcp_failure_and_skipped_call_without_a_summary(
    tmp_path: Path, protocol: str,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "outcomes")}, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        *(tool_response(protocol, call(f"lookup_{step}", LOOKUP, query=step)) for step in range(2, EXPECTED_STEP_LIMIT)),
        tool_response(protocol, call("last", LOOKUP, query="ambiguous"), call("skip", LOOKUP)),
        text_response(protocol, "The last lookup failed."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        events = [e async for e in agent.stream_reply("Find all issues.")]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        assert events[-1] == TurnFinished("step_limit", turn_id=1, step=EXPECTED_STEP_LIMIT)
        assert not any(isinstance(e, AgentFailed) for e in events)
        last = [e for e in events if isinstance(e, ToolFinished) and e.step == EXPECTED_STEP_LIMIT]
        assert [(e.call_id, e.result.status) for e in last] == [("last", "error"), ("skip", "skipped")]
        assert last[0].result.error_code == "mcp_tool_error"
        await complete_turn(agent, "What happened?")
    assert result_pairs(protocol, transport.requests[EXPECTED_STEP_LIMIT])[-2:] == [
        (e.call_id, json.loads(e.result.to_json())) for e in last
    ]
    assert sum(m.get("method") == "tools/call" for m in records(log)) == EXPECTED_STEP_LIMIT - 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("query,code", [
    ("malformed", "mcp_protocol_error"),
    ("bad-envelope", "mcp_protocol_error"),
    ("bad-json", "mcp_protocol_error"),
    ("missing-output", "mcp_protocol_error"),
    ("disconnect", "mcp_connection_error"),
])
async def test_an_unconfirmed_call_is_reported_once_without_retry(
    tmp_path: Path, protocol: str, query: str, code: str,
) -> None:
    log = tmp_path / "docs"
    docs = server(log, "outcomes")
    if query == "missing-output":
        docs = catalog(log, {"name": "lookup", "inputSchema": {"type": "object"}, "outputSchema": {"type": "object"}})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, call("create", LOOKUP, query=query)),
        text_response(protocol, "The result is unknown."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Create an issue.", create="allow_once")
    result, = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "create"]
    assert result.status == "error" and result.error_code == code
    assert result.details["outcome_unknown"] is True and "unknown" in result.output.lower()
    assert result_pairs(protocol, transport.requests[-1])[-1] == ("create", json.loads(result.to_json()))
    assert sum(m.get("method") == "tools/call" for m in records(log)) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_unexpected_sdk_failure_propagates_and_closes_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log)}, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, call("broken", LOOKUP)),
    ])

    async def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("unexpected SDK defect")

    monkeypatch.setattr(ClientSession, "call_tool", fail)
    events = []
    with pytest.raises(RuntimeError, match="unexpected SDK defect"):
        async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
            async for event in agent.stream_reply("Look up the issue."):
                events.append(event)
    assert not any(isinstance(e, (AgentFailed, TurnFinished)) for e in events)
    assert [e.call_id for e in events if isinstance(e, ToolFinished)] == ["load"]
    assert transport.closed and records(log)[-1] == {"eof": True}


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_timeout_starts_after_approval_and_only_cancels_the_pending_request(
    tmp_path: Path, protocol: str,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(log, "outcomes", tool_timeout_seconds=0.2),
    }, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, call("first", LOOKUP, query="approved"), call("slow", LOOKUP, query="pending")),
        tool_response(protocol, call("check", LOOKUP, query="status")),
        text_response(protocol, "Checked."),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        async for event in agent.stream_reply("Check the slow request."):
            if isinstance(event, PermissionRequested):
                assert event.call_id == "first"
                await asyncio.sleep(0.3)
                assert not any(m.get("method") == "tools/call" for m in records(log))
                agent.resolve_permission(event.request_id, "allow_session")
        assert event == TurnFinished("completed", turn_id=1, step=4)
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["first"]["status"] == "success"
    slow = results["slow"]
    assert slow["error_code"] == "timeout" and slow["details"]["outcome_unknown"] is True
    assert "unknown" in slow["output"].lower()
    assert json.loads(results["check"]["output"]) == {"query": "status"}
    assert_cancelled_request(log)


async def test_call_timeout_includes_waiting_for_the_server_to_read_stdin(tmp_path: Path) -> None:
    log = tmp_path / "docs"
    # Replaying the 512 KiB argument alone takes about 175k tokens.
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(log, "pause-input", tool_timeout_seconds=0.2),
    }, context_window=256_000))
    transport = RecordingTransport([
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("send", LOOKUP, query="x" * (512 * 1024))),
        text_response("anthropic", "The result is unknown."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        try:
            async with asyncio.timeout(5):
                async for event in agent.stream_reply("Send a large query."):
                    if isinstance(event, ToolStarted) and event.call_id == "send":
                        await asyncio.sleep(0.4)
                        log.with_suffix(".release").touch()
        finally:
            log.with_suffix(".release").touch()
    result = dict(result_pairs("anthropic", transport.requests[-1]))["send"]
    assert result["status"] == "error" and result["error_code"] == "timeout"
    assert result["details"]["outcome_unknown"] is True


def assert_cancelled_request(log: Path) -> None:
    messages = records(log)
    assert sum("pid" in m for m in messages) == sum(m.get("method") == "tools/list" for m in messages) == 1
    _, pending, _ = [m for m in messages if m.get("method") == "tools/call"]
    assert pending["params"]["arguments"] == {"query": "pending"}
    assert [m["params"]["requestId"] for m in messages if m.get("method") == "notifications/cancelled"] == [
        pending["id"],
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelling_before_any_execution_leaves_the_turn_only_in_the_transcript(
    tmp_path: Path, protocol: str,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log)}, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        text_response(protocol, "Ready."),
        tool_response(protocol, call("invalid", "read_file", path=123)),
        tool_response(protocol, call("waiting", LOOKUP), call("later", LOOKUP)),
        tool_response(protocol, call("retry", LOOKUP, query="new")),
        text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        await complete_turn(agent, "Load lookup.")
        events = []
        async for event in agent.stream_reply("Discard this question."):
            events.append(event)
            if isinstance(event, PermissionRequested):
                assert event.call_id == "waiting"
                agent.cancel()
        assert events[0] == UserMessageAccepted("Discard this question.", turn_id=2)
        assert events[-1] == TurnFinished("cancelled", turn_id=2, step=2)
        assert not any(isinstance(e, ToolStarted) for e in events)
        assert [(e.call_id, e.result.status) for e in events if isinstance(e, ToolFinished)] == [
            ("invalid", "error"), ("waiting", "skipped"), ("later", "skipped"),
        ]
        assert not any(m.get("method") == "tools/call" for m in records(log))
        await complete_turn(agent, "Try a new question.", retry="allow_once")
    assert len(transport.requests) == 6
    replay = transport.requests[4]
    assert b"Discard this question." not in replay.content and b"Load lookup." in replay.content
    assert [key for key, _, _ in native_calls(json.loads(replay.content))] == ["load"]
    assert [key for key, _ in result_pairs(protocol, replay)] == ["load"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("close", [False, True], ids=["cancel", "close-consumer"])
async def test_cancellation_with_a_full_queue_preserves_facts_and_keeps_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, close: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("saved", encoding="utf-8")
    # 127 read pairs and one confirmed MCP call fill the 256 event slots before the pending call.
    reads = [read_call(f"read_{index}", "notes") for index in range(127)]
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "outcomes")}, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(
            protocol, *reads, call("first", LOOKUP, query="confirmed"), call("current", LOOKUP, query="pending"),
            call("later", LOOKUP, query="unstarted"),
        ),
        tool_response(protocol, call("check", LOOKUP, query="status")),
        text_response(protocol, "Checked."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        stream = agent.stream_reply("Check two issues.")
        async for event in stream:
            if isinstance(event, StepCacheUsage) and event.step == 2:
                break
        await wait_blocked(log)
        if close:
            await asyncio.wait_for(stream.aclose(), 3)
        else:
            agent.cancel()
            await asyncio.wait_for(agent.wait_idle(), 3)
        assert agent.is_idle and len(transport.requests) == 2
        await complete_turn(agent, "Check the status.")
        events = [event async for event in stream]
    pairs = result_pairs(protocol, transport.requests[2])
    assert [(key, result["status"]) for key, result in pairs] == [
        ("load", "success"), *((key, "success") for key, _, _ in reads),
        ("first", "success"), ("current", "cancelled"), ("later", "skipped"),
    ]
    results = dict(pairs)
    assert json.loads(results["first"]["output"]) == {"query": "confirmed"}
    current = results["current"]
    assert "unknown" in current["output"].lower() and current["details"]["outcome_unknown"] is True
    assert "cancelled" in results["later"]["output"]
    if close:
        assert not events
    else:
        assert events[-1] == TurnFinished("cancelled", turn_id=1, step=2)
        started = [e.call_id for e in events if isinstance(e, ToolStarted)]
        assert len(started) == 129 and started[-2:] == ["first", "current"]
        finished = [(e.call_id, json.loads(e.result.to_json())) for e in events if isinstance(e, ToolFinished)]
        assert len(finished) == 130 and finished[-3:] == pairs[-3:]
    assert json.loads(dict(result_pairs(protocol, transport.requests[-1]))["check"]["output"]) == {"query": "status"}
    assert_cancelled_request(log)
