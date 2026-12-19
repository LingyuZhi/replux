"""Tool contract, results, registry, and the shared file-operation runner."""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import partial
import json
from pathlib import Path
import re
import threading
from typing import Any, Generic, Literal, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

from replux.tools.image import ToolImage
from replux.tools.session import SessionDirectory


ToolCategory = Literal["read", "write", "execute", "interactive"]
ToolScope = Literal["work", "plan", "review", "investigation"]
ToolStatus = Literal["success", "error", "cancelled", "skipped", "unknown"]

FILE_OPERATION_TIMEOUT_SECONDS = 10.0
OUTPUT_LIMIT_BYTES = 50 * 1024
IMAGE_INPUT_DISABLED = "Images not sent. Image input is disabled."

_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")
READ_ONLY_SCOPES = frozenset({"review", "investigation"})
_REVIEW_TOOLS = frozenset({"read_file", "find_files", "search_content", "run_command"})
_INVESTIGATION_TOOLS = _REVIEW_TOOLS | {"compact_context"}


def _read_only_tools(scope: ToolScope) -> frozenset[str]:
    return _INVESTIGATION_TOOLS if scope == "investigation" else _REVIEW_TOOLS


@dataclass(frozen=True)
class CommandLog:
    """The capture file and the position of its preview after the command status."""

    path: str
    preview_start: int


@dataclass(frozen=True)
class ToolResult:
    """The model-visible outcome of one Tool Call; details must be JSON serializable."""

    status: ToolStatus
    output: str
    error_code: str | None = None
    details: dict[str, object] = field(default_factory=dict)
    content: tuple[str | ToolImage, ...] = ()
    log: CommandLog | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.status not in get_args(ToolStatus):
            raise ValueError(f"Unknown tool result status: {self.status!r}.")
        if (self.status == "error") != (self.error_code is not None):
            raise ValueError("Exactly the error status has an error code.")
        json.dumps(self.details)

    @classmethod
    def skipped_after_failure(cls) -> "ToolResult":
        return cls("skipped", "Not run because an earlier tool call in this batch did not succeed.")

    @classmethod
    def from_content(
        cls, status: ToolStatus, parts: list[str | ToolImage], error_code: str | None, details: dict[str, object],
    ) -> "ToolResult":
        """Keep the Transcript readable without opening any session files."""
        output = "\n".join(part if isinstance(part, str) else part.description for part in parts)
        return cls(status, output, error_code, details, tuple(parts))

    @property
    def has_images(self) -> bool:
        return any(isinstance(part, ToolImage) for part in self.content)

    def to_json(self, *, text_only: bool = False) -> str:
        output = self.output
        if text_only and self.has_images:
            output += f"\n[{IMAGE_INPUT_DISABLED}]"
        return self._json(output)

    def _json(self, output: str) -> str:
        payload: dict[str, object] = {"status": self.status, "output": output}
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        if self.details:
            payload["details"] = self.details
        return json.dumps(payload, ensure_ascii=False)

    def model_content(self, *, image_input: bool) -> str | list[str | ToolImage]:
        """Send status and details once, with the text preceding the first image."""
        if not image_input or not self.has_images:
            return self.to_json(text_only=not image_input)
        blocks: list[str | ToolImage] = []
        lines: list[str] = []
        for part in self.content:
            if isinstance(part, str):
                lines.append(part)
            else:
                lines.append(part.description)
                text = "\n".join(lines)
                blocks.extend((text if blocks else self._json(text), part))
                lines.clear()
        if trailing := "\n".join(lines):
            blocks.append(trailing)
        return blocks


def error_result(code: str, message: str, **details: object) -> ToolResult:
    return ToolResult("error", message, code, details)


class ToolParams(BaseModel):
    """Model arguments: strict types, no unknown fields, no numeric strings."""

    model_config = ConfigDict(strict=True, extra="forbid")


@dataclass(frozen=True)
class PlanVerification:
    """A command that needs one-time approval before it can run in Plan Mode."""

    cwd: Path
    purpose: str
    targets: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SkillToolApproval:
    """Origin details shown when an exclusive Skill script tool asks for approval."""

    skill_name: str
    entrypoint: str
    script: Path


@dataclass(frozen=True)
class PreparedToolCall:
    """One validated Tool Call ready for permission checks and execution."""

    name: str
    params: dict[str, Any]
    category: ToolCategory
    execute: Callable[[], Awaitable[ToolResult]]
    mcp_selection: str | None = None
    plan_verification: PlanVerification | None = None
    skill_tool: SkillToolApproval | None = None


@dataclass(frozen=True)
class ToolDefinition:
    """Protocol-independent tool definition; adapters convert it to their format."""

    name: str
    description: str
    input_schema: dict[str, Any]


class RegisteredTool(ABC):
    name: str
    category: ToolCategory
    plan_only: bool = False
    parallel_safe: bool = False
    loaded: bool = True
    load_hint: str = ""
    plan_description: str | None = None
    read_only_description: str | None = None

    @abstractmethod
    def definition(self) -> ToolDefinition:
        """Describe this tool to the model."""

    @abstractmethod
    async def prepare(self, arguments: str, *, scope: ToolScope) -> PreparedToolCall | ToolResult:
        """Validate a call without starting work or requesting permission."""

    @property
    def plan_allowed(self) -> bool:
        return self.category in {"read", "interactive"}

    def plan_denied(self) -> ToolResult:
        return error_result(
            "plan_mode_denied",
            f"Plan Mode does not allow {self.name}. Use read tools, or switch to Work Mode "
            "with /work and submit a new implementation task.",
        )


Params = TypeVar("Params", bound=BaseModel)


class BuiltinTool(RegisteredTool, Generic[Params]):
    """A built-in tool with a strict Pydantic parameter model."""

    description: str
    params_model: type[Params]

    def definition(self) -> ToolDefinition:
        model = self.params_model
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError(f"Tool {self.name} parameters must be a Pydantic model.")
        if model.model_config.get("strict") is not True or model.model_config.get("extra") != "forbid":
            raise ValueError(f"Tool {self.name} parameters must be strict and forbid unknown fields.")
        schema = model.model_json_schema()
        if schema.get("type") != "object":
            raise ValueError(f"Tool {self.name} parameters must be a JSON object.")
        return ToolDefinition(self.name, self.description, schema)

    async def prepare(self, arguments: str, *, scope: ToolScope) -> PreparedToolCall | ToolResult:
        try:
            params = self.params_model.model_validate_json(arguments)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in issue['loc']) or 'arguments'}: {issue['msg']}"
                for issue in error.errors(include_url=False)
            )
            return error_result("invalid_arguments", f"Invalid arguments for {self.name}: {problems}.")
        if scope == "plan" and not self.plan_allowed:
            return self.plan_denied()
        call = PreparedToolCall(self.name, params.model_dump(), self.category, self.bind(params))
        return call if scope == "work" else await self.prepare_restricted(params, call, scope=scope)

    @abstractmethod
    def bind(self, params: Params) -> Callable[[], Awaitable[ToolResult]]:
        """Create the operation for this call without starting it."""

    async def prepare_restricted(
        self, params: Params, call: PreparedToolCall, *, scope: ToolScope,
    ) -> PreparedToolCall | ToolResult:
        """Apply Plan Mode or workspace review constraints before checking permissions."""
        return call


class Tool(BuiltinTool[Params]):
    def bind(self, params: Params) -> Callable[[], Awaitable[ToolResult]]:
        return partial(self.execute, params)

    @abstractmethod
    async def execute(self, params: Params) -> ToolResult:
        """Run with validated arguments; return expected failures as error results."""


class ToolRegistry:
    """Keep tool definitions in registration order and dispatch model calls."""

    def __init__(self, session: SessionDirectory | None = None, *, root: Path | None = None) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._definitions: dict[str, ToolDefinition] = {}
        self.session = session or SessionDirectory()
        self.root = root

    def name_error(self, name: str) -> str | None:
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
            return f"Invalid tool name: {name!r}. Use only ASCII letters, digits, underscores or hyphens."
        if len(name) > 64:
            return f"Tool name {name!r} is too long ({len(name)} characters, maximum 64)."
        if name in self._tools:
            return f"Duplicate tool name: {name}."
        return None

    def register(self, tool: RegisteredTool) -> None:
        if error := self.name_error(tool.name):
            raise ValueError(error)
        self._store(tool)

    def replace(self, tool: RegisteredTool) -> None:
        """Refresh a registered tool's catalog without changing its position."""
        assert tool.name in self._tools
        self._store(tool)

    def _store(self, tool: RegisteredTool) -> None:
        definition = tool.definition()
        if not isinstance(definition.description, str) or not definition.description.strip():
            raise ValueError(f"Tool {tool.name} needs a description.")
        if tool.category not in get_args(ToolCategory):
            raise ValueError(f"Tool {tool.name} has an unknown category: {tool.category!r}.")
        self._tools[tool.name] = tool
        self._definitions[tool.name] = definition

    def unregister(self, name: str) -> None:
        del self._tools[name]
        del self._definitions[name]

    def fork(self, names: Iterable[str]) -> "ToolRegistry":
        """Share selected built-ins and schemas. New registrations stay in the task."""
        child = ToolRegistry(self.session.fork_index(), root=self.root)
        for name in names:
            if name in self._tools:
                child._tools[name] = self._tools[name]
                child._definitions[name] = self._definitions[name]
        return child

    def get(self, name: str) -> RegisteredTool:
        return self._tools[name]

    @property
    def registered_names(self) -> frozenset[str]:
        """Include tools awaiting a load request or a different mode."""
        return frozenset(self._tools)

    def offered_tools(self, definitions: Iterable[ToolDefinition]) -> dict[str, RegisteredTool]:
        return {item.name: self._tools[item.name] for item in definitions}

    def definitions(self, *, scope: ToolScope = "work") -> list[ToolDefinition]:
        visible = []
        for item in self._definitions.values():
            tool = self._tools[item.name]
            if not tool.loaded or (tool.plan_only and scope != "plan"):
                continue
            if scope in READ_ONLY_SCOPES:
                if item.name not in _read_only_tools(scope):
                    continue
                if tool.read_only_description is not None:
                    item = replace(item, description=tool.read_only_description)
            elif scope == "plan":
                if not tool.plan_allowed:
                    continue
                if tool.plan_description is not None:
                    item = replace(item, description=tool.plan_description)
            visible.append(item)
        return visible

    def is_interactive(self, name: str) -> bool:
        """Even an unavailable interaction must be rejected before a sibling can execute."""
        tool = self._tools.get(name)
        return tool is not None and tool.category == "interactive"

    def can_run_in_parallel(self, name: str) -> bool:
        """Only explicitly safe reads can share an execution group."""
        tool = self._tools.get(name)
        return tool is not None and tool.category == "read" and tool.parallel_safe

    def unavailable(
        self, name: str, offered: dict[str, RegisteredTool], *, scope: ToolScope,
    ) -> ToolResult | None:
        if scope in READ_ONLY_SCOPES and name not in _read_only_tools(scope):
            return error_result(f"{scope}_denied", f"{name} is unavailable during a read-only {scope}.")
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(offered) or "none"
            return error_result("unknown_tool", f"Unknown tool: {name}. Available tools: {available}.")
        if tool.plan_only and scope != "plan":
            return error_result("work_mode_denied", f"{name} is only available in Plan Mode.")
        if offered.get(name) is not tool:
            if scope == "plan" and not tool.plan_allowed:
                # Unoffered built-ins validate arguments before refusing a call.
                return tool.plan_denied() if name in offered else None
            return error_result("unknown_tool", f"{name} is unavailable in this Step. {tool.load_hint}")
        return None

    async def prepare(
        self, name: str, arguments: str, *, scope: ToolScope = "work", offered: dict[str, RegisteredTool] | None = None,
    ) -> PreparedToolCall | ToolResult:
        """Validate without starting work; return a prepared call or a rejection."""
        if offered is None:
            offered = self.offered_tools(self.definitions(scope=scope))
        if rejection := self.unavailable(name, offered, scope=scope):
            return rejection
        prepared = await self.get(name).prepare(arguments, scope=scope)
        if scope in READ_ONLY_SCOPES and isinstance(prepared, PreparedToolCall) and prepared.category != "read":
            return error_result(f"{scope}_denied", f"Only read-only tools can run during this {scope}.")
        return prepared

    async def execute(self, name: str, arguments: str) -> ToolResult:
        """Validate raw model arguments, then run the tool."""
        prepared = await self.prepare(name, arguments)
        if isinstance(prepared, ToolResult):
            return prepared
        if prepared.category == "interactive":
            raise RuntimeError(f"{name} requires a Turn to receive user input.")
        return await prepared.execute()


def summarize_arguments(arguments: str, *, width: int = 100) -> str:
    """One display line for raw model arguments."""
    try:
        values = json.loads(arguments)
    except json.JSONDecodeError:
        values = None
    if isinstance(values, dict):
        summary = " ".join(
            f"{key}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
            for key, value in values.items()
        )
    else:
        summary = arguments
    summary = " ".join(summary.split())
    return summary if len(summary) <= width else summary[:width - 1] + "…"


class FileOperationTimeout(Exception):
    """A file operation stopped at a safe point after its time limit."""


class _Stopped(Exception):
    pass


Result = TypeVar("Result")


async def run_file_operation(
    operation: Callable[[Callable[[], None]], Result], *, timeout_seconds: float,
) -> Result:
    """Run blocking file work in a thread that stops at its checkpoints.

    Timeout and cancellation both wait until the thread has returned, so no
    caller sees the operation as finished while it can still touch files.
    A result the thread already returned is kept; only a checkpoint stop
    becomes a timeout or cancellation.
    """
    stop = threading.Event()

    def checkpoint() -> None:
        if stop.is_set():
            raise _Stopped

    work = asyncio.ensure_future(asyncio.to_thread(operation, checkpoint))
    cancelled = False
    try:
        await asyncio.wait({work}, timeout=timeout_seconds)
    except asyncio.CancelledError:
        cancelled = True
    if not work.done():
        stop.set()
        while not work.done():
            try:
                await asyncio.wait({work})
            except asyncio.CancelledError:
                cancelled = True
    error = work.exception()
    if error is not None and not isinstance(error, _Stopped):
        raise error
    if isinstance(error, _Stopped):
        # The thread stopped at a checkpoint. A finished return value is kept below,
        # even when cancellation already arrived, because that work did complete.
        if cancelled:
            raise asyncio.CancelledError
        raise FileOperationTimeout
    return work.result()
