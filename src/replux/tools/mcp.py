"""Conversation-scoped MCP tools and the local tool that exposes them to the model."""

from collections.abc import Awaitable, Callable
from functools import partial
import json
from typing import Any

from jsonschema import ValidationError  # type: ignore[import-untyped]
from mcp import ClientSession, MCPError, Tool as MCPTool
from mcp.types import (
    CONNECTION_CLOSED, HEADER_MISMATCH, MISSING_REQUIRED_CLIENT_CAPABILITY, REQUEST_TIMEOUT, URL_ELICITATION_REQUIRED,
    InputRequiredResult,
)
from pydantic import Field
from referencing import Registry
from referencing.exceptions import Unresolvable

from replux.mcp_schema import input_validator_class
from replux.tools.base import (
    PreparedToolCall, RegisteredTool, Tool, ToolCategory, ToolDefinition, ToolParams, ToolResult, error_result,
)


class MCPToolWrapper(RegisteredTool):
    category: ToolCategory = "execute"
    loaded = False

    def __init__(
        self, server: str, tool: MCPTool, session: ClientSession,
        timeout_seconds: float, redact: Callable[[str], str], *, alias: str, plan_allowed: bool,
    ) -> None:
        self.name = f"mcp__{server}__{alias}"
        self.selection = f"{server}/{tool.name}"
        self.load_hint = f"Use load_mcp_tools with {self.selection} and call it in a later Step."
        self.original_name = tool.name
        self._plan_allowed = plan_allowed
        description = (tool.description or "").strip() or f"Call {tool.name} on {server}."
        self._definition = ToolDefinition(self.name, redact(description), tool.input_schema)
        self.session = session
        self.timeout_seconds = timeout_seconds
        self.redact = redact
        validator = input_validator_class(tool.input_schema)
        self.validator = validator(tool.input_schema, registry=Registry())

    def definition(self) -> ToolDefinition:
        return self._definition

    @property
    def plan_allowed(self) -> bool:
        return self._plan_allowed

    async def prepare(self, arguments: str, *, read_only: bool) -> PreparedToolCall | ToolResult:
        if read_only and not self.plan_allowed:
            return self.plan_denied()
        try:
            params = json.loads(arguments)
            self.validator.validate(params)
        except json.JSONDecodeError as error:
            return error_result("invalid_arguments", f"Invalid JSON for {self.name}: {error.msg}.")
        except ValidationError as error:
            return error_result("invalid_arguments", f"Invalid arguments at {error.json_path}: {error.message}.")
        except Unresolvable:
            return error_result("invalid_arguments", f"Unresolved inputSchema reference for {self.name}.")
        return PreparedToolCall(
            self.name, params, self.category, partial(self.execute, params), mcp_selection=self.selection,
        )

    async def execute(self, params: dict[str, Any]) -> ToolResult:
        # Only the model can decide to issue another Tool Call.
        try:
            result = await self.session.call_tool(
                self.original_name, arguments=params, read_timeout_seconds=self.timeout_seconds, allow_input_required=True,
            )
        except MCPError as error:
            if error.code == REQUEST_TIMEOUT:
                return error_result("timeout", "MCP call timed out. Outcome unknown.", outcome_unknown=True)
            if error.code == CONNECTION_CLOSED:
                return error_result("mcp_connection_error", "MCP connection closed. Outcome unknown.", outcome_unknown=True)
            if error.code == HEADER_MISMATCH:
                reason = "HEADER_MISMATCH: the server rejected the request headers."
            elif error.code in (MISSING_REQUIRED_CLIENT_CAPABILITY, URL_ELICITATION_REQUIRED):
                reason = "The MCP server requires an unsupported client capability."
            else:
                reason = f"MCP request failed with JSON-RPC error {error.code}."
            return error_result("mcp_protocol_error", reason)
        if isinstance(result, InputRequiredResult):
            return error_result("mcp_protocol_error", "The MCP server requires an unsupported client interaction.")
        text = self.redact("\n".join(item.text for item in result.content if item.type == "text"))
        if result.is_error:
            return error_result("mcp_tool_error", text)
        return ToolResult("success", text)


class LoadMCPToolsParams(ToolParams):
    tools: list[str] = Field(min_length=1, description="Exact server/tool names from the catalog.")


def _catalog(
    servers: dict[str, tuple[str, tuple[MCPToolWrapper, ...]]], *, read_only: bool,
) -> tuple[str, dict[str, MCPToolWrapper]]:
    lines = ["Load MCP tool definitions locally. Call the returned names starting in the next Step."]
    available = {}
    for name, (summary, tools) in servers.items():
        selections = {tool.selection: tool for tool in tools if not read_only or tool.plan_allowed}
        if selections:
            lines.append(f"{name} ({summary}): " + ", ".join(selections))
            available.update(selections)
    return "\n".join(lines), available


class LoadMCPTools(Tool[LoadMCPToolsParams]):
    name = "load_mcp_tools"
    category = "read"
    params_model = LoadMCPToolsParams

    def __init__(self, servers: dict[str, tuple[str, tuple[MCPToolWrapper, ...]]]) -> None:
        self.description, self.tools = _catalog(servers, read_only=False)
        self.plan_description, self._plan_tools = _catalog(servers, read_only=True)

    @property
    def plan_allowed(self) -> bool:
        return bool(self._plan_tools)

    async def prepare_plan(self, params: LoadMCPToolsParams) -> Callable[[], Awaitable[ToolResult]] | ToolResult:
        if not self.plan_allowed:
            return self.plan_denied()
        return partial(self.execute, params, read_only=True)

    async def execute(self, params: LoadMCPToolsParams, *, read_only: bool = False) -> ToolResult:
        tools = self._plan_tools if read_only else self.tools
        loaded = {}
        unavailable = []
        for selection in params.tools:
            tool = tools.get(selection)
            if tool is None:
                unavailable.append(selection)
            else:
                tool.loaded = True
                loaded[selection] = tool.name
        if unavailable:
            return error_result("unknown_tool", "Some tools are unavailable.", loaded=loaded, unavailable=unavailable)
        return ToolResult("success", "Tools available from the next Step.", details={"loaded": loaded})
