"""Observe MCP reconnection through the Agent, the model and the server."""

import asyncio
import json
import os
from pathlib import Path
import signal
from typing import Any

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import PermissionRequested, ToolFinished
from replux.llm import LLMClient
from tests.support import RecordingTransport
from tests.test_mcp_discovery import catalog, config_file, records, server, wait_blocked
from tests.test_mcp_http import MODERN, ServerEvents, context7_response
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_tool_batch import result_pairs


async def wait_for_state(agent: LLMClient, name: str, state: str) -> None:
    async with asyncio.timeout(4):
        while agent.mcp_servers[name].state != state:
            await asyncio.sleep(0.01)


def assert_processes_reaped(log: Path, *, starts: int) -> None:
    pids = [entry["pid"] for entry in records(log) if "pid" in entry]
    assert len(pids) == starts
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_manual_reconnect_replaces_only_one_catalog_and_requires_a_new_load(
    tmp_path: Path, protocol: str,
) -> None:
    docs, archive = tmp_path / "docs.log", tmp_path / "archive.log"
    schema = {"type": "object"}
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": catalog(docs, {"name": "lookup", "inputSchema": schema}, {"name": "old", "inputSchema": schema}),
        "archive": server(archive),
    }, protocol))
    lookup = "mcp__docs__lookup"
    other = "mcp__archive__lookup"
    transport = RecordingTransport([
        tool_response(protocol, load("select", "docs/lookup", "docs/old", "archive/lookup")),
        tool_response(protocol, call("known", lookup, query="before")),
        text_response(protocol, "Found the first issue."),
        tool_response(protocol, call("other", other), call("stale", lookup)),
        tool_response(protocol, load("reload", "docs/lookup")),
        tool_response(protocol, call("current", lookup, issue=42)),
        text_response(protocol, "Checked."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Find the first issue.", known="allow_once")
        new_schema = {"type": "object", "properties": {"issue": {"type": "integer"}}, "required": ["issue"]}
        catalog(docs, {"name": "lookup", "inputSchema": new_schema}, {"name": "new", "inputSchema": schema})
        agent.reconnect_mcp("docs")
        await wait_for_state(agent, "docs", "ready")
        assert agent.mcp_servers["docs"].tools == ("lookup", "new")
        assert agent.mcp_servers["docs"].loaded == ()
        assert agent.mcp_servers["archive"].loaded == ("lookup",)
        assert len(transport.requests) == 3
        await complete_turn(agent, "Check both.", other="allow_once", current="allow_once")

    replay = json.loads(transport.requests[3].content)
    tools = {t["name"]: t for t in replay["tools"]}
    assert lookup not in tools and other in tools
    assert "docs/new" in tools["load_mcp_tools"]["description"] and "docs/old" not in str(tools)
    assert "Found the first issue." in str(replay)
    current = next(t for t in json.loads(transport.requests[5].content)["tools"] if t["name"] == lookup)
    assert current["input_schema" if protocol == "anthropic" else "parameters"] == new_schema
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert json.loads(results["known"]["output"]) == {"query": "before"}
    assert results["other"]["status"] == "success" and results["stale"]["error_code"] == "unknown_tool"
    assert [r["params"]["arguments"] for r in records(docs) if r.get("method") == "tools/call"] == [
        {"query": "before"}, {"issue": 42},
    ]
    assert sum("pid" in r for r in records(archive)) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_process_exit_after_creation_recovers_all_pages_without_replaying_the_call(
    tmp_path: Path, protocol: str,
) -> None:
    log = tmp_path / "tracker"
    config = load_config(config_file(tmp_path / "config.yaml", {"tracker": server(log, "issues", "pages")}, protocol))
    listing = "mcp__tracker__list_issues"
    create = "mcp__tracker__create_issue"
    transport = RecordingTransport([
        tool_response(protocol, load("select", "tracker/create_issue", "tracker/list_issues")),
        tool_response(protocol, call("before", listing), call("create", create, title="Bug"), call("later", listing)),
        text_response(protocol, "Creation is unconfirmed."),
        tool_response(protocol, load("reload", "tracker/list_issues")),
        tool_response(protocol, call("check", listing)),
        text_response(protocol, "Found it."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "List issues and create one.", before="allow_once", create="allow_once")
        results = dict(result_pairs(protocol, transport.requests[2]))
        assert results["before"]["output"] == "No issues." and results["later"]["status"] == "skipped"
        assert results["create"]["error_code"] == "mcp_connection_error"
        assert results["create"]["details"]["outcome_unknown"] and "unknown" in results["create"]["output"]
        assert create not in str(json.loads(transport.requests[2].content)["tools"])
        await wait_for_state(agent, "tracker", "ready")
        assert agent.mcp_servers["tracker"].tools == ("create_issue", "list_issues")
        assert not agent.mcp_servers["tracker"].loaded
        await complete_turn(agent, "Check for the issue.", check="allow_once")
    final = dict(result_pairs(protocol, transport.requests[-1]))
    assert all(final[key] == value for key, value in results.items())
    assert final["check"]["output"] == "Bug\n"
    assert log.with_suffix(".issues").read_text(encoding="utf-8") == "Bug\n"
    messages = records(log)
    assert [m["params"]["name"] for m in messages if m.get("method") == "tools/call"] == [
        "list_issues", "create_issue", "list_issues",
    ]
    assert sum(m.get("method") == "tools/list" for m in messages) == 4
    assert_processes_reaped(log, starts=2)


@pytest.mark.parametrize("during", ["model", "approval", "plan-approval"])
async def test_a_replacement_cannot_execute_a_call_from_the_previous_connection(tmp_path: Path, during: str) -> None:
    log = tmp_path / "docs"
    docs = catalog(log, {"name": "search", "inputSchema": {"type": "object"}})
    docs.update(tool_aliases={"search": "lookup"}, plan_tools=["search"])
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    pending = tool_response("anthropic", call("stale", "mcp__docs__lookup"))
    if during == "model":
        pending.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "docs/search")), pending, text_response("anthropic", "Reload."),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        if during == "plan-approval":
            agent.switch_mode("plan")
        stream = agent.stream_reply("Look up the issue.")
        if during == "model":
            await pending.blocked.wait()
        else:
            async for event in stream:
                if isinstance(event, PermissionRequested):
                    request = event
                    break
        catalog(log, {"name": "lookup", "inputSchema": {"type": "object"}})
        os.kill(records(log)[0]["pid"], signal.SIGTERM)
        while agent.mcp_servers["docs"].loaded:
            await asyncio.sleep(0.01)
        await wait_for_state(agent, "docs", "ready")
        if during == "model":
            pending.release.set()
        else:
            agent.resolve_permission(request.request_id, "allow_once")
        async for event in stream:
            assert not isinstance(event, PermissionRequested)
    stale = dict(result_pairs("anthropic", transport.requests[-1]))["stale"]
    if during == "plan-approval":
        assert stale["error_code"] == "plan_mode_denied" and "docs/lookup" not in stale["output"]
    else:
        assert stale["error_code"] == "unknown_tool" and "load_mcp_tools" in stale["output"]
    assert "outcome_unknown" not in stale.get("details", {})
    assert not any(m.get("method") == "tools/call" for m in records(log))


@pytest.mark.parametrize("failure", ["sse", "read", "expired", "expired-json"])
async def test_lost_http_response_leaves_one_issue_and_a_fresh_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    issues: list[str] = []
    requests: list[httpx.Request] = []
    legacy = failure.startswith("expired")
    interrupted = ServerEvents({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})

    async def respond(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method != "POST":
            return httpx.Response(204 if request.method == "DELETE" else 405)
        message = json.loads(request.content)
        method = message["method"]
        if legacy and method not in ("tools/list", "tools/call"):
            return context7_response(method, message)
        rpc = {"jsonrpc": "2.0", "id": message["id"]}
        result: dict[str, Any] = {} if legacy else MODERN.copy()
        if method == "server/discover":
            result.update(supportedVersions=["2026-07-28"], capabilities={"tools": {}})
        elif method == "tools/list":
            result["tools"] = [
                {"name": name, "inputSchema": {"type": "object"}} for name in ("create_issue", "list_issues")
            ]
        elif message["params"]["name"] == "create_issue":
            issues.append(message["params"]["arguments"]["title"])
            if failure == "sse":
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=interrupted)
            if failure == "read":
                raise httpx.ReadError("Lost response", request=request)
            assert request.headers["Mcp-Session-Id"] == "docs-session"
            if failure == "expired-json":
                return httpx.Response(404, json={**rpc, "error": {"code": -32600, "message": "Session not found"}})
            return httpx.Response(404)
        else:
            result["content"] = [{"type": "text", "text": ", ".join(issues)}]
        return httpx.Response(200, json={**rpc, "result": result})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    config = load_config(config_file(tmp_path / "config.yaml", {"tracker": {"url": "https://tracker.example/mcp"}}))
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "tracker/create_issue")),
        tool_response("anthropic", call("create", "mcp__tracker__create_issue", title="Bug")),
        text_response("anthropic", "Creation is unconfirmed."),
        tool_response("anthropic", load("reload", "tracker/list_issues")),
        tool_response("anthropic", call("check", "mcp__tracker__list_issues")),
        text_response("anthropic", "Found it."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Create an issue.", create="allow_once")
        error = dict(result_pairs("anthropic", transport.requests[-1]))["create"]
        assert error["error_code"] == "mcp_connection_error"
        assert error["details"]["outcome_unknown"] and "unknown" in error["output"]
        await wait_for_state(agent, "tracker", "ready")
        assert not agent.mcp_servers["tracker"].loaded
        await complete_turn(agent, "Find the issue.", check="allow_once")
    results = dict(result_pairs("anthropic", transport.requests[-1]))
    assert results["create"] == error and results["check"]["output"] == "Bug"
    assert issues == ["Bug"]
    methods = [json.loads(r.content)["method"] for r in requests if r.method == "POST"]
    assert methods.count("server/discover") == methods.count("tools/list") == methods.count("tools/call") == 2
    if legacy:
        assert methods.count("initialize") == 2 and requests[-1].method == "DELETE"
    if failure == "sse":
        assert interrupted.closed


@pytest.mark.parametrize("blocked", [False, True], ids=["failed", "discovering"])
async def test_idle_disconnect_retries_once_without_blocking_other_servers_and_stops_on_exit(
    tmp_path: Path, blocked: bool,
) -> None:
    docs, archive = tmp_path / "docs", tmp_path / "archive"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(docs, "pages"), "archive": server(archive),
    }))
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "docs/lookup", "archive/lookup")),
        text_response("anthropic", "Loaded."),
        tool_response("anthropic", call("other", "mcp__archive__lookup"), call("offline", "mcp__docs__lookup")),
        text_response("anthropic", "Only archive is available."),
    ])
    agent = create_agent(config, transport=transport)
    try:
        await complete_turn(agent, "Load both.")
        docs.with_suffix(".gate" if blocked else ".offline").touch()
        os.kill(records(docs)[0]["pid"], signal.SIGTERM)
        if blocked:
            await wait_blocked(docs)
        else:
            await wait_for_state(agent, "docs", "failed")
            assert "protocol" in (agent.mcp_servers["docs"].error or "")
        assert not agent.mcp_servers["docs"].tools and agent.mcp_servers["archive"].loaded == ("lookup",)
        await complete_turn(agent, "Query the archive.", other="allow_once")
        assert "docs/lookup" not in str(json.loads(transport.requests[2].content)["tools"])
        results = dict(result_pairs("anthropic", transport.requests[-1]))
        assert results["offline"]["error_code"] == "unknown_tool" and results["other"]["status"] == "success"
    finally:
        async with asyncio.timeout(3):
            await agent.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        agent.reconnect_mcp("docs")
    assert transport.closed
    messages = records(docs)
    assert sum(m.get("method") == "server/discover" for m in messages) == 2
    assert not any(m.get("method") == "tools/call" for m in messages)
    assert messages[-1] == {"eof": True}
    assert_processes_reaped(docs, starts=2)
    assert_processes_reaped(archive, starts=1)


async def test_close_joins_the_inflight_call_before_reaping_the_process_and_removing_session_files(
    tmp_path: Path,
) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "outcomes", "linger")}))
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "docs/lookup"), command_call("log", "printf 'line %s\\n' {1..2001}")),
        tool_response("anthropic", call("pending", "mcp__docs__lookup", query="pending")),
    ])
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    try:
        async with asyncio.timeout(5):
            stream = agent.stream_reply("Save a log and look up the issue.")
            async for event in stream:
                if isinstance(event, ToolFinished) and event.call_id == "log":
                    path = Path(str(event.result.details["log_path"]))
                    break
            await wait_blocked(log)
            closing = asyncio.create_task(agent.aclose())
            while records(log)[-1] != {"eof": True}:
                await asyncio.sleep(0.01)
            assert path.exists() and not transport.closed
            await closing
    finally:
        await agent.aclose()
    assert not path.parent.exists() and transport.closed and len(transport.requests) == 2
    assert [event async for event in stream] == []
    messages = records(log)
    sent, = [m for m in messages if m.get("method") == "tools/call"]
    assert [m["params"]["requestId"] for m in messages if m.get("method") == "notifications/cancelled"] == [sent["id"]]
    assert_processes_reaped(log, starts=1)


async def test_repeated_exit_immediately_after_discovery_stops_until_manual_recovery(tmp_path: Path) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log)}))
    log.with_suffix(".exit").touch()
    transport = RecordingTransport(text_response("anthropic", "Ready."))
    async with create_agent(config, transport=transport) as agent:
        async with asyncio.timeout(4):
            while agent.mcp_servers["docs"].state != "failed":
                await asyncio.sleep(0.01)
                if log.exists():
                    assert sum("pid" in m for m in records(log)) <= 2
        assert "closed" in (agent.mcp_servers["docs"].error or "").lower()
        log.with_suffix(".exit").unlink()
        agent.reconnect_mcp("docs")
        await complete_turn(agent, "What is available?")
        assert agent.mcp_servers["docs"].tools == ("lookup",)
    assert_processes_reaped(log, starts=3)


async def test_a_server_dropping_during_a_step_does_not_invalidate_a_load_for_another_server(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(docs), "archive": server(tmp_path / "archive"),
    }))
    pending = tool_response("anthropic", load("load", "archive/lookup"))
    pending.gate_after = 0
    transport = RecordingTransport([pending, text_response("anthropic", "Loaded.")])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        turn = asyncio.create_task(complete_turn(agent, "Load archive."))
        await pending.blocked.wait()
        docs.with_suffix(".offline").touch()
        os.kill(records(docs)[0]["pid"], signal.SIGTERM)
        await wait_for_state(agent, "docs", "failed")
        pending.release.set()
        await turn
        assert agent.mcp_servers["archive"].loaded == ("lookup",)
    assert "mcp__archive__lookup" in {t["name"] for t in json.loads(transport.requests[-1].content)["tools"]}
