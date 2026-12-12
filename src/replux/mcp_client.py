"""Conversation-scoped MCP clients and their discovered tool catalogs."""

import asyncio
from collections import Counter
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx2 as httpx
from mcp import Client, MCPError, Tool
from mcp.client import Transport
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError

from replux.config import MCPServerConfig, MissingEnvironmentVariable
from replux.mcp_http import InvalidHeaderValue, MCPHTTPClient
from replux.mcp_schema import validate_catalog
from replux.mcp_stdio import server_environment, stdio_transport
from replux.tools import ToolRegistry
from replux.tools.mcp import LoadMCPTools, MCPToolWrapper


def _registration_error(tool: MCPToolWrapper, reason: str) -> str:
    return f"{tool.selection}: {reason} Change the server key or set a unique alias in tool_aliases."


@dataclass(frozen=True)
class MCPServerStatus:
    state: Literal["starting", "ready", "failed", "disabled"]
    transport: Literal["stdio", "http"]
    tools: tuple[str, ...] = ()
    error: str | None = None
    tool_errors: tuple[str, ...] = ()
    loaded: tuple[str, ...] = ()


class MCPClient:
    def __init__(self, name: str, config: MCPServerConfig, root: Path, names: Counter[str]) -> None:
        self.name = name
        self._names = names
        self.summary = "Remote MCP server" if config.url else "Local MCP server"
        self.config = config
        self.root = root
        self.timeout = config.startup_timeout_seconds
        self._tools: list[MCPToolWrapper] = []
        self.tool_errors: list[str] = []
        self.error: str | None = None
        self.discovery_done = asyncio.Event()
        self.stop = asyncio.Event()

    @property
    def tools(self) -> tuple[MCPToolWrapper, ...]:
        return tuple(tool for tool in self._tools if self._names[tool.name] == 1)

    def status(self, *, read_only: bool) -> MCPServerStatus:
        if self.error:
            return MCPServerStatus("failed", self.config.transport, error=self.error)
        if not self.discovery_done.is_set():
            return MCPServerStatus("starting", self.config.transport)
        tools = tuple(tool for tool in self.tools if not read_only or tool.plan_allowed)
        conflicts = [tool for tool in self._tools if self._names[tool.name] > 1]
        occurrences = Counter(tool.original_name for tool in conflicts)
        errors = self.tool_errors.copy()
        for tool in conflicts:
            if occurrences[tool.original_name] > 1:
                errors.append(f"{tool.selection}: Remove duplicate definitions on the server.")
            else:
                errors.append(_registration_error(tool, f"Duplicate tool name: {tool.name}."))
        return MCPServerStatus(
            "ready", self.config.transport, tuple(tool.original_name for tool in tools),
            tool_errors=tuple(errors),
            loaded=tuple(tool.original_name for tool in tools if tool.loaded),
        )

    def on_task_done(self, _: asyncio.Task[None]) -> None:
        # Wake any Turn waiting for a task that exited with an unexpected error.
        self.discovery_done.set()

    @staticmethod
    async def _list_tools(client: Client) -> tuple[Tool, ...]:
        if client.server_capabilities.tools is None:
            return ()
        page = await client.list_tools()
        tools = list(page.tools)
        while page.next_cursor is not None:
            page = await client.list_tools(cursor=page.next_cursor)
            tools.extend(page.tools)
        return tuple(tools)

    async def run(self, registry: ToolRegistry) -> None:
        # Transport shutdown (session DELETE or child exit) can outlast discovery.
        try:
            async with AsyncExitStack() as cleanup:
                await self._serve(registry, cleanup)
        except* httpx.HTTPStatusError:
            self.error = "Authentication failed for MCP server."
        except* (httpx.TransportError, httpx.InvalidURL):
            self.error = "Could not connect to the HTTP server."

    async def _serve(self, registry: ToolRegistry, cleanup: AsyncExitStack) -> None:
        try:
            async with asyncio.timeout(self.timeout) as deadline:
                transport: Transport
                if self.config.url:
                    http = await cleanup.enter_async_context(MCPHTTPClient(self.config))
                    credentials = http.credentials
                    transport = streamable_http_client(self.config.url, http_client=http)
                else:
                    env = server_environment(self.config)
                    credentials = set(env.values())
                    transport = stdio_transport(self.config, self.root, env)
                secrets = sorted(credentials - {""}, key=len, reverse=True)

                def redact(text: str) -> str:
                    for value in secrets:
                        text = text.replace(value, "[redacted]")
                    return text

                streams = await cleanup.enter_async_context(transport)
                async with Client(nullcontext(validate_catalog(streams, self.tool_errors)), mode="auto") as client:
                    if info := client.server_info:
                        self.summary = redact(info.description or info.title or info.name)
                    tools = await self._list_tools(client)
                    enabled = self.config.enabled_tools
                    for definition in tools:
                        if enabled is not None and definition.name not in enabled:
                            continue
                        tool = MCPToolWrapper(
                            self.name, definition, client.session, registry.session,
                            self.config.tool_timeout_seconds, redact,
                            alias=self.config.tool_aliases.get(definition.name, definition.name),
                            plan_allowed=definition.name in self.config.plan_tools,
                        )
                        if error := registry.name_error(tool.name):
                            self.tool_errors.append(_registration_error(tool, error))
                        else:
                            self._tools.append(tool)
                            self._names[tool.name] += 1
                    deadline.reschedule(None)
                    self.discovery_done.set()
                    await self.stop.wait()
        except* TimeoutError:
            self.error = f"Startup timed out after {self.timeout:g}s."
        except* MissingEnvironmentVariable:
            self.error = "Missing required environment variable."
        except* InvalidHeaderValue:
            self.error = "Invalid HTTP header value in environment variable."
        except* FileNotFoundError:
            self.error = "Program or working directory not found."
        except* OSError:
            self.error = "Could not start or communicate with the process."
        except* (MCPError, ValidationError):
            self.error = "MCP protocol error during discovery."
        except* RuntimeError as errors:
            # The SDK reports a rejected initialize version as a plain RuntimeError.
            if not all(str(exc).startswith("Unsupported protocol version from the server:") for exc in errors.exceptions):
                raise
            self.error = "Unsupported MCP protocol version."
        self.discovery_done.set()


class MCPManager:
    def __init__(self, servers: dict[str, MCPServerConfig], root: Path, registry: ToolRegistry) -> None:
        self._servers = servers
        self._registry = registry
        names: Counter[str] = Counter()
        self._clients = {
            name: MCPClient(name, config, root, names) for name, config in servers.items() if config.enabled
        }
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._registered = False

    def start(self) -> None:
        if not self._tasks:
            for name, client in self._clients.items():
                task = asyncio.create_task(client.run(self._registry), name=f"mcp-{name}")
                task.add_done_callback(client.on_task_done)
                self._tasks[name] = task

    def statuses(self, *, read_only: bool) -> dict[str, MCPServerStatus]:
        return {
            name: self._clients[name].status(read_only=read_only) if config.enabled
            else MCPServerStatus("disabled", config.transport)
            for name, config in self._servers.items()
        }

    @property
    def discovering(self) -> bool:
        return any(not client.discovery_done.is_set() for client in self._clients.values())

    async def wait_discovery(self) -> None:
        for name, client in self._clients.items():
            await client.discovery_done.wait()
            task = self._tasks[name]
            if task.done() and not task.cancelled():
                task.result()
        if self._registered:
            return
        servers = {
            name: (client.summary, tools) for name, client in self._clients.items() if (tools := client.tools)
        }
        if servers:
            loader = LoadMCPTools(servers)
            self._registry.register(loader)
            for tool in loader.tools.values():
                self._registry.register(tool)
        self._registered = True

    async def aclose(self) -> None:
        for name, task in self._tasks.items():
            client = self._clients[name]
            if client.discovery_done.is_set():
                client.stop.set()
            else:
                task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks.values())
            for task in self._tasks.values():
                if not task.cancelled():
                    task.result()
