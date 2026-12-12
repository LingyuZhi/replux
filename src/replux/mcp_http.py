"""Create a separate HTTP client for each remote MCP server."""

from collections.abc import AsyncIterator
import json
import os

import httpx2 as httpx
from mcp.types import RequestId

from replux.config import MCPServerConfig, MissingEnvironmentVariable, valid_header_value


class InvalidHeaderValue(Exception):
    """A configured environment value cannot be sent in an HTTP header."""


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


async def _prepare_response(response: httpx.Response) -> None:
    if response.request.method != "POST":
        return
    # The SDK would otherwise treat a rejected discovery probe as a legacy server.
    if response.status_code in (401, 403):
        response.raise_for_status()
    if response.headers.get("content-type", "").lower().startswith("text/event-stream"):
        request_id = json.loads(response.request.content).get("id")
        if request_id is None:
            return
        response.stream = _PostEvents(response, request_id)
        # EventSource already decodes the original body.
        response.headers.pop("content-encoding", None)
        response.headers.pop("content-length", None)


class MCPHTTPClient(httpx.AsyncClient):
    def __init__(self, config: MCPServerConfig) -> None:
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
        # Preserve the SDK's long-lived receive channel and let MCP enforce longer deadlines.
        read_timeout = max(300, config.startup_timeout_seconds, config.tool_timeout_seconds)
        super().__init__(
            headers=headers, timeout=httpx.Timeout(30, read=read_timeout),
            event_hooks={"response": [_prepare_response]},
        )
