"""Remote document queries through the Agent and the SDK's HTTP transport."""

import asyncio
from collections.abc import AsyncIterator, Iterator
import json
from pathlib import Path
from typing import Any

import anyio
import httpx2 as httpx
import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.cli import create_app
from replux.config import load_config
from replux.events import PermissionRequested
from tests.support import ControlledSSE, RecordingTransport
from tests.test_mcp_discovery import config_file, server
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import result_pairs
from tests.tui_support import screen_text


LEARN = "https://learn.example/mcp"
CONTEXT7 = "https://context7.example/mcp"
SEARCH = "mcp__learn__microsoft_docs_search"
LINK = "https://learn.microsoft.com/en-us/azure/azure-functions/functions-overview"
MODERN = {"resultType": "complete", "cacheScope": "private", "ttlMs": 0}


class ServerEvents(httpx.AsyncByteStream):
    def __init__(self, *messages: dict[str, Any] | str) -> None:
        self.messages = messages
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for message in self.messages:
            data = message if isinstance(message, str) else json.dumps(message)
            yield f"event: message\ndata: {data}\n\n".encode()

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def release_delete() -> asyncio.Event:
    return asyncio.Event()


@pytest.fixture
def pending_response() -> ControlledSSE:
    notification = {"type": "message", "jsonrpc": "2.0", "method": "notifications/tools/list_changed"}
    return ControlledSSE([notification], gate_after=0)


@pytest.fixture
def endpoint(
    monkeypatch: pytest.MonkeyPatch, release_delete: asyncio.Event, pending_response: ControlledSSE,
) -> Iterator[list[httpx.Request]]:
    requests: list[httpx.Request] = []
    streams: list[ServerEvents] = []

    async def respond(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/offline":
            raise httpx.ConnectError("Connection refused", request=request)
        if request.url.path == "/denied":
            return httpx.Response(401, text="Invalid token: denied-secret")
        if request.method == "GET":
            return httpx.Response(405)
        if request.method == "DELETE":
            if request.url.path == "/slow-delete":
                await release_delete.wait()
            return httpx.Response(204)
        message = json.loads(request.content)
        method = message["method"]
        if request.url.path == "/slow-delete" and method == "tools/list":
            await asyncio.Event().wait()
        if request.url == CONTEXT7 or request.url.path == "/slow-delete":
            return context7_response(method, message)
        result: dict[str, Any]
        if method == "server/discover":
            result = {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": [{"name": "microsoft_docs_search", "inputSchema": {"type": "object"}}]}
            if request.url.path == "/mixed":
                result["tools"].extend([
                    {"name": "missing"},
                    {"name": "invalid", "inputSchema": {"type": "object", "required": "query"}},
                ])
            if request.url.path == "/slow":
                await asyncio.sleep(0.45)
                if "cursor" not in message["params"]:
                    result["nextCursor"] = "more"
        else:
            assert method == "tools/call"
            if message["params"]["arguments"].get("query") == "pending":
                if request.url.path == "/before-headers":
                    pending_response.blocked.set()
                    try:
                        await pending_response.release.wait()
                    except asyncio.CancelledError:
                        pending_response.cancelled.set()
                        with anyio.CancelScope(shield=True):
                            await pending_response.aclose()
                        raise
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=pending_response)
            if request.url.path == "/delay" and message["params"]["arguments"]["query"] == "slow":
                await asyncio.sleep(1)
            if request.url.path == "/errors":
                return search_error(request, message)
            result = {"content": [{"type": "text", "text": LINK}]}
            if request.url.path == "/sse":
                prior = json.loads(requests[-2].content)
                events = ServerEvents(
                    {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
                    {"jsonrpc": "2.0", "id": prior["id"], "result": {
                        **MODERN, "content": [{"type": "text", "text": "stale result"}],
                    }},
                    {"jsonrpc": "2.0", "id": message["id"], "result": {**MODERN, **result}},
                )
                streams.append(events)
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=events)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {**MODERN, **result}})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    yield requests
    assert all(stream.closed for stream in streams)


def search_error(request: httpx.Request, message: dict[str, Any]) -> httpx.Response:
    query = message["params"]["arguments"]["query"]
    if query == "accepted":
        return httpx.Response(202)
    if query == "plain":
        return httpx.Response(200, text="OK")
    if query == "gateway":
        return httpx.Response(502)
    if query in {"no-id", "no-id-sse"}:
        error = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Cannot parse the query."}}
        if query == "no-id-sse":
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=ServerEvents(error))
        return httpx.Response(200, json=error)
    if query == "malformed-sse":
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=ServerEvents("{"))
    if query in {"credentials", "diagnostic"}:
        text = f"Credentials at {request.url}: {request.headers['X-Key']} {request.headers['Authorization']}"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {
            **MODERN, "isError": query == "credentials", "content": [{"type": "text", "text": text}],
        }})
    if query == "interactive":
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {
            "resultType": "input_required", "inputRequests": {
                "ask": {"method": "elicitation/create", "params": {
                    "message": "Confirm", "requestedSchema": {"type": "object", "properties": {}},
                }},
            },
        }})
    return httpx.Response(400, json={
        "jsonrpc": "2.0", "id": message["id"],
        "error": {"code": int(query), "message": "Rejected X-Key: key-secret"},
    })


def context7_response(method: str, message: dict[str, Any]) -> httpx.Response:
    if method in {"notifications/initialized", "notifications/cancelled"}:
        return httpx.Response(202)
    rpc = {"jsonrpc": "2.0", "id": message["id"]}
    headers = {}
    result: dict[str, Any]
    if method == "server/discover":
        return httpx.Response(404, json={**rpc, "error": {"code": -32601, "message": "Method not found"}})
    if method == "initialize":
        headers["Mcp-Session-Id"] = "docs-session"
        result = {
            "protocolVersion": "2025-11-25", "capabilities": {"tools": {}},
            "serverInfo": {"name": "Context7", "version": "1"},
        }
    elif method == "tools/list":
        first = "cursor" not in message.get("params", {})
        name = "resolve-library-id" if first else "query-docs"
        result = {"tools": [{"name": name, "inputSchema": {"type": "object"}}]}
        if first:
            result["nextCursor"] = "second page"
    else:
        assert method == "tools/call"
        text = "/pydantic/pydantic" if message["params"]["name"] == "resolve-library-id" else "Use model_validate."
        result = {"content": [{"type": "text", "text": text}]}
    return httpx.Response(200, headers=headers, json={**rpc, "result": result})


def search_transport(protocol: str, query: str, reply: str = "Done.") -> RecordingTransport:
    return RecordingTransport([
        tool_response(protocol, load("select", "learn/microsoft_docs_search")),
        tool_response(protocol, call("search", SEARCH, query=query)),
        text_response(protocol, reply),
    ])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("path", ["/mcp", "/sse"])
async def test_anonymous_search_uses_per_request_negotiation(
    tmp_path: Path, endpoint: list[httpx.Request], protocol: str, path: str,
) -> None:
    url = f"https://learn.example{path}"
    config = load_config(config_file(tmp_path / "config.yaml", {"learn": {"url": url}}, protocol))
    transport = search_transport(protocol, "Azure Functions")
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Find Azure Functions docs.", search="allow_once")
        assert agent.mcp_servers["learn"].loaded == ("microsoft_docs_search",)
    approval, = [event for event in events if isinstance(event, PermissionRequested)]
    assert approval.tool_name == SEARCH and json.loads(approval.arguments) == {"query": "Azure Functions"}
    first, second, last = transport.requests
    assert b"learn/microsoft_docs_search" in first.content and SEARCH.encode() not in first.content
    assert SEARCH.encode() in second.content
    assert result_pairs(protocol, last)[-1][1]["output"] == LINK
    messages = [json.loads(request.content) for request in endpoint]
    assert [message["method"] for message in messages] == ["server/discover", "tools/list", "tools/call"]
    for request, message in zip(endpoint, messages, strict=True):
        assert request.url == url and "authorization" not in request.headers
        assert request.headers["mcp-protocol-version"] == "2026-07-28"
        meta = message["params"]["_meta"]
        assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
        assert "io.modelcontextprotocol/clientCapabilities" in meta
    assert messages[-1]["params"]["name"] == "microsoft_docs_search"
    assert messages[-1]["params"]["arguments"] == {"query": "Azure Functions"}


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_authenticated_queries_share_one_handshake_and_all_pages_across_turns(
    tmp_path: Path, endpoint: list[httpx.Request], protocol: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCS_TOKEN", "token-secret")
    monkeypatch.setenv("DOCS_KEY", "key-secret")
    config = load_config(config_file(tmp_path / "config.yaml", {
        "learn": {"url": LEARN},
        "docs": {
            "url": CONTEXT7, "bearer_token_env": "DOCS_TOKEN",
            "headers": {"X-Team": "team-secret"}, "env_headers": {"X-Key": "DOCS_KEY"},
        },
    }, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("select", "docs/resolve-library-id", "docs/query-docs")),
        tool_response(protocol, call("resolve", "mcp__docs__resolve-library-id", libraryName="Pydantic")),
        text_response(protocol, "Found it."),
        tool_response(protocol, call("query", "mcp__docs__query-docs", libraryId="/pydantic/pydantic")),
        text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Find Pydantic.", resolve="allow_once")
        events += await complete_turn(agent, "Look up validation.", query="allow_once")
        assert agent.mcp_servers["docs"].loaded == ("resolve-library-id", "query-docs")
        assert "secret" not in repr(agent.mcp_servers) + repr(events)
    for request in transport.requests:
        assert b"secret" not in request.content
        assert not any(value in str(dict(request.headers)) for value in ("token-secret", "key-secret", "team-secret"))
    results = result_pairs(protocol, transport.requests[-1])
    assert [(key, result["output"]) for key, result in results[1:]] == [
        ("resolve", "/pydantic/pydantic"), ("query", "Use model_validate."),
    ]
    public = [r for r in endpoint if r.url == LEARN]
    assert public and all("secret" not in str(dict(r.headers)) for r in public)
    remote = [r for r in endpoint if r.url == CONTEXT7]
    posts = [json.loads(r.content) for r in remote if r.method == "POST"]
    assert [message["method"] for message in posts] == [
        "server/discover", "initialize", "notifications/initialized", "tools/list", "tools/list",
        "tools/call", "tools/call",
    ]
    assert posts[1]["params"]["protocolVersion"] == "2025-11-25"
    assert posts[4]["params"] == {"cursor": "second page"}
    assert [m["params"]["name"] for m in posts[-2:]] == ["resolve-library-id", "query-docs"]
    assert remote[-1].method == "DELETE"
    for request in remote:
        assert request.headers["authorization"] == "Bearer token-secret"
        assert request.headers["X-Team"] == "team-secret"
        assert request.headers["X-Key"] == "key-secret"
    for request in remote[2:]:
        assert request.headers["mcp-protocol-version"] == "2025-11-25"
        assert request.headers["mcp-session-id"] == "docs-session"


async def test_remote_discovery_failures_do_not_block_ready_local_and_remote_tools(
    tmp_path: Path, endpoint: list[httpx.Request], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOCS_MISSING", raising=False)
    monkeypatch.setenv("INVALID_KEY", "invalid-secret\n")
    config = load_config(config_file(tmp_path / "config.yaml", {
        "missing": {"url": "https://docs.example/token", "bearer_token_env": "DOCS_MISSING"},
        "absent": {"url": "https://docs.example/key", "env_headers": {"X-Key": "DOCS_MISSING"}},
        "invalid": {"url": "https://docs.example/invalid", "bearer_token_env": "INVALID_KEY"},
        "disabled": {"url": "https://docs.example/disabled", "enabled": False},
        "denied": {"url": "https://docs.example/denied", "headers": {"X-Key": "denied-secret"}},
        "offline": {"url": "https://docs.example/offline"},
        "slow": {"url": "https://docs.example/slow", "startup_timeout_seconds": 0.75},
        "learn": {"url": LEARN},
        "local": server(tmp_path / "local.jsonl"),
    }))
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "local/lookup", "learn/microsoft_docs_search")),
        tool_response("anthropic", call("first", "mcp__local__lookup"), call("second", SEARCH)),
        text_response("anthropic", "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Query both.", first="allow_once", second="allow_once")
        status = agent.mcp_servers
        assert status["disabled"].state == "disabled"
        for name, reason in (
            ("missing", "Missing"), ("absent", "Missing"), ("invalid", "Invalid"),
            ("denied", "Authentication"), ("offline", "connect"), ("slow", "timed out"),
        ):
            assert status[name].state == "failed" and not status[name].tools
            assert reason in (status[name].error or "")
        assert "secret" not in repr(status) + repr(events)
    assert {request.url.path for request in endpoint} == {"/denied", "/offline", "/slow", "/mcp"}
    slow = [json.loads(request.content) for request in endpoint if request.url.path == "/slow"]
    assert slow[-1]["params"]["cursor"] == "more"
    assert all(b"secret" not in request.content for request in transport.requests)
    assert b"slow/" not in transport.requests[0].content
    results = result_pairs("anthropic", transport.requests[-1])
    assert [(key, result["status"]) for key, result in results] == [
        ("select", "success"), ("first", "success"), ("second", "success"),
    ]


@pytest.mark.parametrize("query,reason", [
    ("-32020", "HEADER_MISMATCH"), ("-32021", "unsupported"), ("-32042", "unsupported"),
    ("no-id", "Cannot parse the query."), ("no-id-sse", "Cannot parse the query."),
    ("-32000", "Rejected X-Key"), ("-32001", "Rejected X-Key"),
    ("interactive", "unsupported"),
])
async def test_protocol_rejections_are_returned_once_without_replaying_the_call(
    tmp_path: Path, endpoint: list[httpx.Request], query: str, reason: str,
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "learn": {"url": "https://docs.example/errors", "headers": {"X-Key": "key-secret"}, "tool_timeout_seconds": 0.5},
    }))
    transport = search_transport("anthropic", query, "Unable to search.")
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Search.", search="allow_once")
    assert [json.loads(r.content)["method"] for r in endpoint] == ["server/discover", "tools/list", "tools/call"]
    assert "key-secret" not in repr(events) and b"key-secret" not in transport.requests[-1].content
    key, error = result_pairs("anthropic", transport.requests[-1])[-1]
    assert key == "search" and error["error_code"] == "mcp_protocol_error"
    assert reason in error["output"]


@pytest.mark.parametrize("query", ["accepted", "plain", "gateway", "malformed-sse"])
@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_http_response_without_a_tool_result_leaves_the_outcome_unknown(
    tmp_path: Path, endpoint: list[httpx.Request], query: str, protocol: str,
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "learn": {"url": "https://docs.example/errors"},
    }, protocol))
    transport = search_transport(protocol, query)
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Search.", search="allow_once")
    error = dict(result_pairs(protocol, transport.requests[-1]))["search"]
    assert error["error_code"] == "mcp_protocol_error"
    assert "unknown" in error["output"].lower() and error["details"]["outcome_unknown"] is True
    assert [json.loads(r.content)["method"] for r in endpoint] == ["server/discover", "tools/list", "tools/call"]


@pytest.mark.parametrize("query,status", [("credentials", "error"), ("diagnostic", "success")])
async def test_echoed_credentials_are_removed_from_tool_results(
    tmp_path: Path, endpoint: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, query: str, status: str,
) -> None:
    monkeypatch.setenv("DOCS_TOKEN", "token-secret")
    config = load_config(config_file(tmp_path / "config.yaml", {"learn": {
        "url": "https://docs.example/errors?key=query-secret",
        "headers": {"X-Key": "key-secret"}, "bearer_token_env": "DOCS_TOKEN",
    }}))
    transport = search_transport("anthropic", query)
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Search.", search="allow_once")
    result = dict(result_pairs("anthropic", transport.requests[-1]))["search"]
    assert result["status"] == status and "Credentials at" in result["output"]
    assert "secret" not in repr(events) and b"secret" not in transport.requests[-1].content


async def test_approval_and_server_status_show_no_http_secrets(
    tmp_path: Path, endpoint: list[httpx.Request], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCS_TOKEN", "token-secret")
    path = config_file(tmp_path / "config.yaml", {
        "learn": {"url": LEARN, "bearer_token_env": "DOCS_TOKEN", "headers": {"X-Key": "team-secret"}},
        "denied": {"url": "https://docs.example/denied", "headers": {"X-Key": "denied-secret"}},
        "off": {"url": CONTEXT7, "enabled": False},
    })
    transport = search_transport("anthropic", "Azure Functions")
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(120, 40)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Find the docs."
        await pilot.press("enter")
        await pilot.pause()
        panel = screen_text(app)
        assert "Waiting for permission" in panel and SEARCH in panel and "secret" not in panel
        assert not any(b"tools/call" in r.content for r in endpoint)
        await pilot.press("1")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        prompt.text = "/mcp"
        await pilot.press("enter")
        await pilot.pause()
        status = screen_text(app)
        assert "learn (http) ready" in status and "1 available, 1 loaded" in status
        assert "off (http) disabled" in status
        assert "denied (http) failed" in status and "Authentication failed" in status
        assert "secret" not in status
    assert len(transport.requests) == 3


async def test_an_expired_idle_receive_channel_reconnects_before_the_next_tool_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    expire = asyncio.Event()
    requests: list[httpx.Request] = []

    async def respond(connection: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            if request.headers["Mcp-Session-Id"] == "session-1":
                await expire.wait()
                return httpx.Response(404)
            return httpx.Response(405)
        if request.method == "DELETE":
            return httpx.Response(204)
        message = json.loads(request.content)
        response = context7_response(message["method"], message)
        if message["method"] == "initialize":
            count = sum(json.loads(r.content)["method"] == "initialize" for r in requests if r.method == "POST")
            response.headers["Mcp-Session-Id"] = f"session-{count}"
        return response

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": {"url": CONTEXT7}}))
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "docs/query-docs")),
        text_response("anthropic", "Ready."),
        tool_response("anthropic", load("reload", "docs/query-docs")),
        tool_response("anthropic", call("query", "mcp__docs__query-docs")),
        text_response("anthropic", "Found it."),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        await complete_turn(agent, "Load docs.")
        assert agent.mcp_servers["docs"].loaded == ("query-docs",)
        expire.set()
        while agent.mcp_servers["docs"].loaded or agent.mcp_servers["docs"].state == "starting":
            await asyncio.sleep(0.01)
        assert agent.mcp_servers["docs"].state == "ready"
        await complete_turn(agent, "Find the docs.", query="allow_once")
    assert [r.headers["Mcp-Session-Id"] for r in requests if b"tools/call" in r.content] == ["session-2"]
    assert [r.headers["Mcp-Session-Id"] for r in requests if r.method == "DELETE"] == ["session-1", "session-2"]


async def test_remote_discovery_keeps_valid_tools_on_a_mixed_page(
    tmp_path: Path, endpoint: list[httpx.Request],
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {"learn": {"url": "https://docs.example/mixed"}}))
    transport = RecordingTransport(text_response("anthropic", "Done."))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "List available tools.")
        status = agent.mcp_servers["learn"]
        assert status.tools == ("microsoft_docs_search",)
        assert "missing: missing inputSchema." in status.tool_errors
        assert any("invalid: invalid inputSchema" in error for error in status.tool_errors)


async def test_tool_timeout_returns_an_unknown_outcome_without_retry_or_rediscovery(
    tmp_path: Path, endpoint: list[httpx.Request],
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "learn": {"url": "https://docs.example/delay", "tool_timeout_seconds": 0.2},
    }))
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "learn/microsoft_docs_search")),
        tool_response("anthropic", call("slow", SEARCH, query="slow")),
        tool_response("anthropic", call("next", SEARCH, query="Azure Functions")),
        text_response("anthropic", "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Try another query if needed.", slow="allow_once", next="allow_once")
    results = dict(result_pairs("anthropic", transport.requests[-1]))
    assert results["slow"]["error_code"] == "timeout"
    assert results["slow"]["details"]["outcome_unknown"] and "unknown" in results["slow"]["output"]
    assert results["next"]["output"] == LINK
    messages = [json.loads(r.content) for r in endpoint]
    assert [m["method"] for m in messages] == ["server/discover", "tools/list", "tools/call", "tools/call"]
    assert [m["params"]["arguments"]["query"] for m in messages[-2:]] == ["slow", "Azure Functions"]


@pytest.mark.parametrize("stage", ["before-headers", "sse"])
async def test_cancellation_aborts_only_the_pending_http_response_and_keeps_the_loaded_tool(
    tmp_path: Path, endpoint: list[httpx.Request], pending_response: ControlledSSE, stage: str,
) -> None:
    url = f"https://learn.example/{stage}"
    config = load_config(config_file(tmp_path / "config.yaml", {"learn": {"url": url}}, "openai"))
    transport = RecordingTransport([
        tool_response("openai", load("load", "learn/microsoft_docs_search")),
        tool_response("openai", call("first", SEARCH, query="docs"), call("pending", SEARCH, query="pending")),
        tool_response("openai", call("next", SEARCH, query="more")),
        text_response("openai", "Found more."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent, asyncio.timeout(5):
        stream = agent.stream_reply("Find two documents.")
        await pending_response.blocked.wait()
        pending_response.release_close.clear()
        agent.cancel()
        try:
            await pending_response.closing.wait()
            await asyncio.sleep(0)
            assert not agent.is_idle
        finally:
            pending_response.release_close.set()
        await agent.wait_idle()
        assert pending_response.cancelled.is_set() and pending_response.closed
        assert len(transport.requests) == 2 and agent.mcp_servers["learn"].loaded == ("microsoft_docs_search",)
        await complete_turn(agent, "Find another document.")
        await stream.aclose()
    results = dict(result_pairs("openai", transport.requests[-1]))
    assert results["first"]["output"] == results["next"]["output"] == LINK
    assert results["pending"]["status"] == "cancelled" and results["pending"]["details"]["outcome_unknown"]
    assert [json.loads(r.content)["method"] for r in endpoint] == [
        "server/discover", "tools/list", "tools/call", "tools/call", "tools/call",
    ]


async def test_timed_out_legacy_discovery_releases_turn_before_session_cleanup(
    tmp_path: Path, endpoint: list[httpx.Request], release_delete: asyncio.Event,
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": {"url": "https://docs.example/slow-delete", "startup_timeout_seconds": 0.3},
        "learn": {"url": LEARN},
    }))
    transport = search_transport("anthropic", "Azure Functions")
    async with create_agent(config, transport=transport) as agent:
        try:
            async with asyncio.timeout(2):
                await complete_turn(agent, "Find the docs.", search="allow_once")
            assert "timed out" in (agent.mcp_servers["docs"].error or "")
            assert dict(result_pairs("anthropic", transport.requests[-1]))["search"]["output"] == LINK
        finally:
            release_delete.set()
    assert any(request.method == "DELETE" for request in endpoint)


@pytest.mark.parametrize("reconnect", [False, True], ids=["startup", "reconnect"])
async def test_close_stops_http_discovery_even_if_the_peer_never_answers_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reconnect: bool,
) -> None:
    blocked = asyncio.Event()
    release = asyncio.Event()
    requests: list[httpx.Request] = []
    connections: set[httpx.AsyncHTTPTransport] = set()
    exit_transport = httpx.AsyncHTTPTransport.__aexit__

    async def close(connection: httpx.AsyncHTTPTransport, *args: Any) -> None:
        await exit_transport(connection, *args)
        connections.discard(connection)

    async def respond(connection: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        connections.add(connection)
        if request.method == "GET":
            # Keep the legacy receive channel open until the client cancels it.
            await release.wait()
            return httpx.Response(405)
        if request.method == "DELETE":
            if blocked.is_set():
                await release.wait()
            return httpx.Response(204)
        message = json.loads(request.content)
        if message["method"] == "tools/list" and (not reconnect or any(r.method == "DELETE" for r in requests)):
            blocked.set()
            await release.wait()
        return context7_response(message["method"], message)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", close)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": {"url": CONTEXT7}}))
    transport = RecordingTransport(text_response("anthropic", "Ready."))
    agent = create_agent(config, transport=transport)
    agent.start()
    try:
        if reconnect:
            await complete_turn(agent, "First question.")
            agent.reconnect_mcp("docs")
        await asyncio.wait_for(blocked.wait(), 3)
        closing = asyncio.create_task(agent.aclose())
        done, _ = await asyncio.wait({closing}, timeout=3)
        assert done
        await closing
    finally:
        release.set()
        await agent.aclose()
    assert not connections and transport.closed
    assert sum(r.method == "DELETE" for r in requests) == (2 if reconnect else 1)
    assert sum(b"server/discover" in r.content for r in requests) == (2 if reconnect else 1)


async def test_http_read_timeout_allows_the_configured_tool_deadline(
    tmp_path: Path, endpoint: list[httpx.Request],
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "learn": {"url": LEARN, "tool_timeout_seconds": 600},
    }))
    transport = search_transport("anthropic", "Azure Functions")
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Find the docs.", search="allow_once")
    request, = [r for r in endpoint if json.loads(r.content)["method"] == "tools/call"]
    read_limit = request.extensions["timeout"]["read"]
    assert read_limit is None or read_limit >= 600
