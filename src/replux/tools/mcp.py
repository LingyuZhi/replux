"""Conversation-scoped MCP tools and the local tool that exposes them to the model."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from functools import partial
import json
from typing import Any

from jsonschema import ValidationError  # type: ignore[import-untyped]
from mcp import ClientSession, MCPError, Tool as MCPTool
from mcp.types import (
    CONNECTION_CLOSED, HEADER_MISMATCH, INTERNAL_ERROR, INVALID_REQUEST, MISSING_REQUIRED_CLIENT_CAPABILITY, PARSE_ERROR,
    URL_ELICITATION_REQUIRED, CallToolResult, InputRequiredResult, TextResourceContents,
)
from pydantic import Field, ValidationError as ResponseValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from replux.mcp_schema import input_validator_class
from replux.tools.base import (
    FILE_OPERATION_TIMEOUT_SECONDS, OUTPUT_LIMIT_BYTES, PreparedToolCall, RegisteredTool, Tool, ToolCategory,
    ToolDefinition, ToolParams, ToolResult, ToolScope, error_result, run_file_operation,
)
from replux.tools.image import ToolImage
from replux.tools.session import SessionDirectory


def _unknown_outcome(code: str, reason: str) -> ToolResult:
    return error_result(code, f"{reason} Outcome unknown.", outcome_unknown=True)


def _duplicates_data(text: str, data: object) -> bool:
    if data is None:
        return False
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False
    # JSON booleans and numbers are distinct even though True == 1 in Python.
    return json.dumps(parsed, sort_keys=True) == json.dumps(data, sort_keys=True)


def _file_text(part: str | ToolImage) -> str:
    if isinstance(part, ToolImage):
        return part.description
    if not part.lstrip().startswith(("{", "[")):
        return part
    try:
        value = json.loads(part)
    except json.JSONDecodeError:
        return part
    return json.dumps(value, ensure_ascii=False, indent=2)


def _save_text(text: str, directory: SessionDirectory) -> dict[str, object]:
    details: dict[str, object] = {"truncated_by": "bytes", "hint": "Use read_file for the full result."}
    # read_file needs space for the line number. Keep long JSON strings intact
    # in the original and wrap just the lines that would prevent paging.
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if len(line.encode()) <= OUTPUT_LIMIT_BYTES - 32:
            continue
        if "original_path" not in details:
            details["original_path"] = str(directory.save_result(text.encode(), ".txt"))
            details["hint"] = "Use read_file on path for wrapped lines. original_path has the unwrapped result."
        width = 12 * 1024  # At most 48 KiB in UTF-8.
        lines[index] = "\n".join(line[start:start + width] for start in range(0, len(line), width))
    details["path"] = str(directory.save_result("\n".join(lines).encode(), ".txt"))
    return details


def _limit_result(result: ToolResult, directory: SessionDirectory) -> ToolResult:
    # The text-only form also includes the notice about omitted images.
    if len(result.to_json(text_only=True).encode()) <= OUTPUT_LIMIT_BYTES:
        return result

    parts = result.content
    if not parts and result.output:
        parts = (result.output,)
    full = [_file_text(part) for part in parts]
    if "data" in result.details:
        full.append(json.dumps(result.details["data"], ensure_ascii=False, indent=2))
    details = {key: value for key, value in result.details.items() if key != "data"}
    details.update(_save_text("\n".join(full), directory))
    # Reserve the labels and paths. Each preview character costs at most
    # six bytes after JSON escaping.
    images: list[str | ToolImage] = [part for part in parts if isinstance(part, ToolImage)]
    labels = ToolResult.from_content(result.status, images, result.error_code, details)
    remaining = (OUTPUT_LIMIT_BYTES - len(labels.to_json(text_only=True).encode())) // 6
    preview: list[str | ToolImage] = []
    for part in parts:
        if isinstance(part, ToolImage):
            preview.append(part)
        elif remaining > 1:
            preview.append(part[:remaining - 1])
            remaining -= len(part) + 1
    if remaining > 1 and "data" in result.details:
        preview.append(full[-1][:remaining - 1])
    return ToolResult.from_content(result.status, preview, result.error_code, details)


class MCPToolWrapper(RegisteredTool):
    category: ToolCategory = "execute"
    loaded = False

    def __init__(
        self, server: str, tool: MCPTool, session: ClientSession, directory: SessionDirectory,
        timeout_seconds: float, redact: Callable[[str], str], *, alias: str, plan_allowed: bool,
        disconnected: Callable[[], None], response_closed: asyncio.Event | None,
    ) -> None:
        self.name = f"mcp__{server}__{alias}"
        self.directory = directory
        self.selection = f"{server}/{tool.name}"
        self.load_hint = f"Use load_mcp_tools with {self.selection} and call it in a later Step."
        self.original_name = tool.name
        self._plan_allowed = plan_allowed
        description = (tool.description or "").strip() or f"Call {tool.name} on {server}."
        self._definition = ToolDefinition(self.name, redact(description), tool.input_schema)
        self.session = session
        self.disconnected = disconnected
        self.response_closed = response_closed
        self.timeout_seconds = timeout_seconds
        self.redact = redact
        validator = input_validator_class(tool.input_schema)
        self.validator = validator(tool.input_schema, registry=Registry())

    def definition(self) -> ToolDefinition:
        return self._definition

    @property
    def plan_allowed(self) -> bool:
        return self._plan_allowed

    async def prepare(self, arguments: str, *, scope: ToolScope) -> PreparedToolCall | ToolResult:
        if scope == "plan" and not self.plan_allowed:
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

    def _redact_data(self, value: object) -> object:
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, dict):
            return {self.redact(key): self._redact_data(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact_data(item) for item in value]
        return value

    def _details(self, data: object) -> dict[str, object]:
        return {"data": self._redact_data(data)} if data is not None else {}

    def _rpc_error(self, error: MCPError) -> ToolResult:
        # The SDK uses ordinary JSON-RPC codes for both transport failures and
        # server errors. Preserve explicit rejections, including custom -320xx codes.
        message = error.message
        if error.code == CONNECTION_CLOSED and (message == "Connection closed" or message.startswith("SSE stream ")):
            self.disconnected()
            return _unknown_outcome("mcp_connection_error", "MCP connection closed.")
        if error.code == PARSE_ERROR and message.startswith((
            "Invalid JSON-RPC response.", "Failed to parse JSON response:", "Failed to parse SSE message:",
        )):
            return _unknown_outcome("mcp_protocol_error", "Invalid JSON-RPC response.")
        if error.code == INVALID_REQUEST and message.startswith((
            "server answered a request with 202 Accepted", "Unexpected content type:",
        )):
            return _unknown_outcome("mcp_protocol_error", self.redact(message))
        if error.code == INTERNAL_ERROR and message == "Server returned an error response":
            return _unknown_outcome("mcp_protocol_error", "The HTTP server did not return an MCP result.")
        if error.code == HEADER_MISMATCH:
            reason = "HEADER_MISMATCH: the server rejected the request headers."
        elif error.code in (MISSING_REQUIRED_CLIENT_CAPABILITY, URL_ELICITATION_REQUIRED):
            reason = "The MCP server requires an unsupported client capability."
        else:
            reason = f"MCP request failed with JSON-RPC error {error.code}."
        return error_result(
            "mcp_protocol_error", self.redact(f"{reason} {message}".strip()), **self._details(error.data),
        )

    async def execute(self, params: dict[str, Any]) -> ToolResult:
        # The SDK read timeout starts after the write. The call budget includes both.
        deadline = asyncio.timeout(self.timeout_seconds)
        try:
            async with deadline:
                result = await self.session.call_tool(self.original_name, arguments=params, allow_input_required=True)
        except (TimeoutError, asyncio.CancelledError) as error:
            if isinstance(error, TimeoutError) and not deadline.expired():
                raise
            if self.response_closed is not None:
                await self.response_closed.wait()
            if isinstance(error, TimeoutError):
                return _unknown_outcome("timeout", "MCP call timed out.")
            return ToolResult("cancelled", "MCP call cancelled. Outcome unknown.", details={"outcome_unknown": True})
        except ResponseValidationError:
            return _unknown_outcome("mcp_protocol_error", "Invalid MCP tool response.")
        except RuntimeError as error:
            # The SDK reports outputSchema validation failures as plain RuntimeError.
            if not str(error).startswith((
                f"Tool {self.original_name} has an output schema but did not return structured content",
                f"Invalid structured content returned by tool {self.original_name}:",
                f"Invalid schema for tool {self.original_name}:",
            )):
                raise
            return _unknown_outcome("mcp_protocol_error", "MCP tool response violates its output schema.")
        except MCPError as error:
            return _limit_result(self._rpc_error(error), self.directory)
        if isinstance(result, InputRequiredResult):
            return error_result("mcp_protocol_error", "The MCP server requires an unsupported client interaction.")
        # Once the server has answered, finish saving its result even on cancellation.
        return await run_file_operation(
            lambda _: self._tool_result(result), timeout_seconds=FILE_OPERATION_TIMEOUT_SECONDS,
        )

    def _tool_result(self, result: CallToolResult) -> ToolResult:
        data = result.structured_content
        parts: list[str | ToolImage] = []
        for item in result.content:
            if item.type == "text" and not _duplicates_data(item.text, data):
                parts.append(self.redact(item.text))
            elif item.type == "resource_link":
                parts.append(self.redact(f"{item.name}: {item.uri}"))
            elif item.type == "resource" and isinstance(item.resource, TextResourceContents):
                parts.append(self.redact(item.resource.text))
            elif item.type == "image":
                image = ToolImage.save(item.data, self.directory)
                if image is None:
                    saved = [str(part.path) for part in parts if isinstance(part, ToolImage)]
                    return ToolResult(
                        "error", "Invalid MCP image content.", "mcp_protocol_error",
                        {"image_paths": saved} if saved else {},
                    )
                parts.append(image)
        if result.is_error and not parts:
            parts.append("The MCP tool reported an error.")
        outcome = ToolResult.from_content(
            "error" if result.is_error else "success", parts,
            "mcp_tool_error" if result.is_error else None, self._details(data),
        )
        return _limit_result(outcome, self.directory)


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

    def __init__(self) -> None:
        self.replace_catalog({})

    def replace_catalog(self, servers: dict[str, tuple[str, tuple[MCPToolWrapper, ...]]]) -> None:
        self.description, self.tools = _catalog(servers, read_only=False)
        self.plan_description, self._plan_tools = _catalog(servers, read_only=True)

    @property
    def plan_allowed(self) -> bool:
        return bool(self._plan_tools)

    async def prepare_restricted(
        self, params: LoadMCPToolsParams, call: PreparedToolCall, *, scope: ToolScope,
    ) -> PreparedToolCall:
        return replace(call, execute=partial(self.execute, params, read_only=True))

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
