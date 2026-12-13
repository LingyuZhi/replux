"""Create a separate HTTP client for each remote MCP server."""

import asyncio
from collections.abc import AsyncIterator, Callable
import json
import os
from typing import Any

import anyio
import httpx2 as httpx
from mcp.types import RequestId
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from replux.config import MCPServerConfig, MissingEnvironmentVariable, valid_header_value


class InvalidHeaderValue(Exception):
    """A configured environment value cannot be sent in an HTTP header."""


class SessionExpired(Exception):
    """The server no longer recognizes an established MCP session."""


def _header_from_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise MissingEnvironmentVariable(name)
    if not valid_header_value(value):
        raise InvalidHeaderValue
    return value


class _PostEvents(httpx.AsyncByteStream):
    """Keep notifications and only the response belonging to this POST."""

    def __init__(self, response: httpx.Response, request_id: RequestId) -> None:
        self.request_id = request_id
        self.source = httpx.Response(
            response.status_code, headers=response.headers, stream=response.stream, request=response.request,
        )

    async def __aiter__(self) -> AsyncIterator[bytes]:
        # The SDK replaces the first response's id with the POST id, even for a late reply.
        async for event in httpx.EventSource(self.source):
            if event.event == "message" and event.data:
                try:
                    message = event.json()
                except json.JSONDecodeError:
                    # Let the SDK return a parse error for the active POST.
                    message = None
                if isinstance(message, dict) and ("result" in message or "error" in message) and (
                    message.get("id") not in (None, self.request_id)
                ):
                    continue
            lines = [f"event: {event.event}", f"id: {event.id}"]
            if event.retry is not None:
                lines.append(f"retry: {event.retry}")
            lines.extend(f"data: {line}" for line in event.data.split("\n"))
            yield ("\n".join(lines) + "\n\n").encode()

    async def aclose(self) -> None:
        await self.source.aclose()


class _ToolResponse(httpx.AsyncByteStream):
    """Finish releasing the response even inside the SDK's cancelled POST scope."""

    def __init__(self, stream: httpx.AsyncByteStream, closed: asyncio.Event) -> None:
        self.stream = stream
        self.closed = closed

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.stream.__aiter__()

    async def aclose(self) -> None:
        try:
            with anyio.CancelScope(shield=True):
                await self.stream.aclose()
        finally:
            self.closed.set()


async def _prepare_response(response: httpx.Response) -> None:
    if response.request.method != "POST":
        return
    # The SDK would otherwise treat a rejected discovery probe as a legacy server.
    if response.status_code in (401, 403):
        response.raise_for_status()
    # The SDK would replace the HTTP status with the server's JSON-RPC error.
    if response.status_code == 404 and "Mcp-Session-Id" in response.request.headers:
        raise SessionExpired


class MCPHTTPClient(httpx.AsyncClient):
    def __init__(self, config: MCPServerConfig, disconnected: Callable[[], None]) -> None:
        headers = config.headers.copy()
        for key, name in config.env_headers.items():
            headers[key] = _header_from_env(name)
        if config.bearer_token_env:
            headers["Authorization"] = "Bearer " + _header_from_env(config.bearer_token_env)
        assert config.url is not None
        credentials = {value.removeprefix("Bearer ") for value in headers.values() if value}
        if query := httpx.URL(config.url).query:
            credentials.add(query.decode("ascii"))
        self.credentials = credentials
        self.disconnected = disconnected
        self.session_expired = False
        # Replux issues one tool call at a time on each connection.
        self.response_closed = asyncio.Event()
        self.response_closed.set()
        # Preserve the SDK's long-lived receive channel and let MCP enforce longer deadlines.
        read_timeout = max(300, config.startup_timeout_seconds, config.tool_timeout_seconds)
        super().__init__(
            headers=headers, timeout=httpx.Timeout(30, read=read_timeout),
            event_hooks={"response": [_prepare_response]},
        )

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if request.method == "DELETE":
            # A stalled best-effort session DELETE must not hold up shutdown or reconnect.
            kwargs["stream"] = False
            async with asyncio.timeout(1):
                return await super().send(request, **kwargs)
        if request.method != "POST":
            response = await super().send(request, **kwargs)
            if response.status_code == 404 and "Mcp-Session-Id" in request.headers:
                # The SDK otherwise retries the receive channel with the expired session.
                self.session_expired = True
                self.disconnected()
            return response
        message = json.loads(request.content)
        if message.get("method") == "tools/call" and request.headers.get("Mcp-Protocol-Version") in MODERN_PROTOCOL_VERSIONS:
            response = await self._send_tool_call(request, **kwargs)
        else:
            response = await super().send(request, **kwargs)
        request_id = message.get("id")
        if request_id is not None and response.headers.get("content-type", "").lower().startswith("text/event-stream"):
            response.stream = _PostEvents(response, request_id)
            # EventSource already decodes the original body.
            response.headers.pop("content-encoding", None)
            response.headers.pop("content-length", None)
        return response

    async def _send_tool_call(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        # Modern HTTP cancellation closes the POST. Legacy peers receive a notification instead.
        self.response_closed.clear()
        try:
            response = await super().send(request, **kwargs)
        except BaseException:
            self.response_closed.set()
            raise
        if response.is_closed:
            self.response_closed.set()
        else:
            assert isinstance(response.stream, httpx.AsyncByteStream)
            response.stream = _ToolResponse(response.stream, self.response_closed)
        return response
