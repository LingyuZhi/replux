"""Conversation-scoped MCP clients and their discovered tool catalogs."""

import asyncio
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AsyncExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx2 as httpx
from mcp import Client, MCPError, Tool
from mcp.client import Transport
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError

from replux.config import MCPServerConfig, MissingEnvironmentVariable
from replux.mcp_http import InvalidHeaderValue, MCPHTTPClient, SessionExpired
from replux.mcp_schema import validate_catalog
from replux.mcp_stdio import server_environment, stdio_transport
from replux.tools import ToolDefinition, ToolRegistry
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
    def __init__(
        self, name: str, config: MCPServerConfig, root: Path, names: Counter[str], refresh: Callable[[], None],
    ) -> None:
        self.name = name
        self._names = names
        self._refresh = refresh
        self.summary = ""
        self.config = config
        self.root = root
        self.timeout = config.startup_timeout_seconds
        self._tools: list[MCPToolWrapper] = []
        self.tool_errors: list[str] = []
        self.error: str | None = None
        # Only initial discovery and an explicit reconnect delay a new Turn.
        self.discovery_done = asyncio.Event()
        self.stop = asyncio.Event()
        self.state: Literal["starting", "ready", "failed"] = "starting"
        self.closed = False
        self._can_retry = True

    def tool_loaded(self) -> None:
        """A fresh selection in any task permits another automatic reconnect."""
        self._can_retry = True

    def reconnect(self, *, manual: bool = False) -> None:
        if self.closed or self.state == "starting" or (self.state == "failed" and not manual):
            return
        if manual:
            self.discovery_done.clear()
        # A peer can answer tools/list and exit on every launch. Only rearm
        # automatic recovery after a fresh load or an explicit user request.
        if not self._can_retry and not manual:
            self.state = "failed"
            self.error = "Connection closed again after reconnect."
        else:
            self.state = "starting"
            self.error = None
        self._can_retry = manual
        self.tool_errors.clear()
        self._names.subtract(tool.name for tool in self._tools)
        self._tools.clear()
        self._refresh()
        self.stop.set()

    def close(self, task: asyncio.Task[None]) -> None:
        self.closed = True
        # A requested restart may still be unwinding the previous transport.
        if self.state == "starting" and not self.stop.is_set():
            task.cancel()
        self.stop.set()

    @property
    def tools(self) -> tuple[MCPToolWrapper, ...]:
        return tuple(tool for tool in self._tools if self._names[tool.name] == 1)

    def status(self, *, read_only: bool) -> MCPServerStatus:
        if self.state != "ready":
            return MCPServerStatus(self.state, self.config.transport, error=self.error)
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

    def _failed(self, reason: str) -> None:
        if self.state == "ready":
            self.reconnect()
        elif not self.stop.is_set():
            # Session DELETE or child exit can outlast the discovery budget.
            self.state = "failed"
            self.error = reason
            self.discovery_done.set()
            self._refresh()

    async def run(self, registry: ToolRegistry) -> None:
        while not self.closed:
            self.stop.clear()
            self.summary = "Remote MCP server" if self.config.url else "Local MCP server"
            try:
                async with AsyncExitStack() as cleanup:
                    await self._serve(registry, cleanup)
            except* httpx.HTTPStatusError:
                self._failed("Authentication failed for MCP server.")
            except* SessionExpired:
                self._failed("MCP session expired.")
            except* (httpx.TransportError, httpx.InvalidURL):
                self._failed("Could not connect to the HTTP server.")
            if self.state == "failed" and not self.closed:
                self.stop.clear()
                await self.stop.wait()

    async def _serve(self, registry: ToolRegistry, cleanup: AsyncExitStack) -> None:
        try:
            async with asyncio.timeout(self.timeout) as deadline:
                transport: Transport
                http = None
                if self.config.url:
                    http = await cleanup.enter_async_context(MCPHTTPClient(self.config, self.reconnect))
                    credentials = http.credentials
                    transport = streamable_http_client(self.config.url, http_client=http)
                else:
                    env = server_environment(self.config)
                    credentials = set(env.values())
                    transport = stdio_transport(self.config, self.root, env, self.reconnect)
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
                    if http and http.session_expired:
                        raise SessionExpired
                    enabled = self.config.enabled_tools
                    for definition in tools:
                        if enabled is not None and definition.name not in enabled:
                            continue
                        tool = MCPToolWrapper(
                            self.name, definition, client.session, registry.session,
                            self.config.tool_timeout_seconds, redact,
                            alias=self.config.tool_aliases.get(definition.name, definition.name),
                            plan_allowed=definition.name in self.config.plan_tools,
                            disconnected=self.reconnect, on_load=self.tool_loaded,
                            response_closed=http.response_closed if http else None,
                        )
                        if not self._names[tool.name] and (error := registry.name_error(tool.name)):
                            self.tool_errors.append(_registration_error(tool, error))
                        else:
                            self._tools.append(tool)
                            self._names[tool.name] += 1
                    deadline.reschedule(None)
                    self.state = "ready"
                    self.discovery_done.set()
                    self._refresh()
                    await self.stop.wait()
        except* TimeoutError:
            self._failed(f"Startup timed out after {self.timeout:g}s.")
        except* MissingEnvironmentVariable:
            self._failed("Missing required environment variable.")
        except* InvalidHeaderValue:
            self._failed("Invalid HTTP header value in environment variable.")
        except* FileNotFoundError:
            self._failed("Program or working directory not found.")
        except* OSError:
            self._failed("Could not start or communicate with the process.")
        except* (MCPError, ValidationError):
            self._failed("MCP protocol error during discovery.")
        except* RuntimeError as errors:
            # The SDK reports a rejected initialize version as a plain RuntimeError.
            if not all(str(exc).startswith("Unsupported protocol version from the server:") for exc in errors.exceptions):
                raise
            self._failed("Unsupported MCP protocol version.")


class MCPManager:
    def __init__(
        self, servers: dict[str, MCPServerConfig], root: Path, registry: ToolRegistry, on_discovery: Callable[[], None],
    ) -> None:
        self._servers = servers
        self._registry = registry
        self._on_discovery = on_discovery
        names: Counter[str] = Counter()
        self._clients = {
            name: MCPClient(name, config, root, names, self._refresh) for name, config in servers.items() if config.enabled
        }
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._loader = LoadMCPTools()
        self._allowed_tools: set[str] | None = None
        self._task_catalogs: dict[ToolRegistry, Callable[[], None]] = {}

    def reconnect(self, name: str) -> None:
        if name not in self._servers:
            raise ValueError(f"Unknown MCP server: {name}")
        if name not in self._clients:
            raise ValueError(f"MCP server is disabled: {name}")
        self.start()
        self._clients[name].reconnect(manual=True)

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

    @property
    def discovered_names(self) -> frozenset[str]:
        """All discovered MCP tool names, even while an active Skill narrows the visible catalog."""
        tools = {tool.name for client in self._clients.values() for tool in client.tools}
        return frozenset(tools | {self._loader.name}) if tools else frozenset()

    def limit_tools(self, registry: ToolRegistry, allowed: set[str] | None) -> None:
        """Keep the loader's catalog and selections within the active Turn's limits."""
        if registry is not self._registry:
            self._task_catalogs[registry]()
        elif self._allowed_tools != allowed:
            self._allowed_tools = allowed
            self._refresh(notify=False)

    @contextmanager
    def task_selection(
        self, registry: ToolRegistry, restrict: Callable[[set[str]], set[str]], *,
        selected: dict[str, ToolDefinition] | None = None,
    ) -> Iterator[None]:
        """Share connections, but keep each task's selections local across catalog refreshes."""
        loader = LoadMCPTools()
        local: dict[MCPToolWrapper, MCPToolWrapper] = {}

        def refresh() -> None:
            allowed = restrict(set(self.discovered_names))
            servers = {}
            for name, client in self._clients.items():
                tools = []
                for source in client.tools:
                    if source.name not in allowed:
                        continue
                    if source not in local:
                        local[source] = copy(source)
                        if selected is not None:
                            # Reconnection replaces the definition even if the name and schema are unchanged.
                            local[source].loaded = selected.get(source.name) is source.definition()
                    tools.append(local[source])
                servers[name] = (client.summary, tuple(tools))
            self._register(registry, loader, servers)

        refresh()
        self._task_catalogs[registry] = refresh
        try:
            yield
        finally:
            del self._task_catalogs[registry]

    @contextmanager
    def fork_selection(self) -> Iterator[None]:
        """Only restore selections on tools that survived any reconnect."""
        loaded = {tool for client in self._clients.values() for tool in client.tools if tool.loaded}
        try:
            yield
        finally:
            for client in self._clients.values():
                for tool in client.tools:
                    tool.loaded = tool in loaded

    @staticmethod
    def _register(
        registry: ToolRegistry, loader: LoadMCPTools, servers: dict[str, tuple[str, tuple[MCPToolWrapper, ...]]],
    ) -> None:
        if loader.tools:
            registry.unregister(loader.name)
            for tool in loader.tools.values():
                registry.unregister(tool.name)
        loader.replace_catalog(servers)
        if loader.tools:
            registry.register(loader)
            for tool in loader.tools.values():
                registry.register(tool)

    def _refresh(self, *, notify: bool = True) -> None:
        servers = {
            name: (client.summary, tools) for name, client in self._clients.items() if (tools := client.tools)
        }
        if self._allowed_tools is not None:
            servers = {
                name: (summary, tuple(tool for tool in tools if tool.name in self._allowed_tools))
                for name, (summary, tools) in servers.items()
            }
        self._register(self._registry, self._loader, servers)
        for refresh in self._task_catalogs.values():
            refresh()
        if notify and all(client.state != "starting" for client in self._clients.values()):
            self._on_discovery()

    async def aclose(self) -> None:
        for name, task in self._tasks.items():
            self._clients[name].close(task)
        if self._tasks:
            await asyncio.wait(self._tasks.values())
            for task in self._tasks.values():
                if not task.cancelled():
                    task.result()
