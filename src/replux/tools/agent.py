"""Delegate work to named roles."""

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import secrets
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from replux.agent_definitions import BUILTIN_AGENTS, AgentDefinition, agent_selector, discover_agents
from replux.tools.base import PreparedToolCall, Tool, ToolParams, ToolResult, ToolScope, error_result


class AgentParams(ToolParams):
    action: Literal["spawn", "wait"] = "spawn"
    subagent_type: str | None = Field(default=None, pattern=r"\S", description="Exact role name for spawn.")
    prompt: str | None = Field(default=None, pattern=r"\S", description="Goal, context, scope and deliverable for spawn.")
    run_in_background: bool = Field(default=False, description="Start a read-only task and return its ID immediately.")
    task_ids: list[Annotated[str, Field(pattern=r"\S")]] = Field(default_factory=list, min_length=1)

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if self.action == "wait":
            if not self.task_ids or self.model_fields_set - {"action", "task_ids"}:
                raise ValueError("Use wait with only task_ids, a nonempty list of Task IDs.")
        elif self.subagent_type is None or self.prompt is None or self.task_ids:
            raise ValueError("Use spawn with subagent_type and prompt. Only wait accepts task_ids.")
        return self


@dataclass(frozen=True, kw_only=True)
class AgentTask(ToolResult):
    task_id: str
    role: AgentDefinition
    prompt: str
    background: bool


@dataclass(frozen=True, kw_only=True)
class AgentWait(ToolResult):
    task_ids: tuple[str, ...]


class AgentTool(Tool[AgentParams]):
    name = "agent"
    params_model = AgentParams
    category = "read"

    def __init__(self, directories: Iterable[Path] = (BUILTIN_AGENTS,)) -> None:
        self.roles, self.errors, self.warnings = discover_agents(directories)
        self.description = self.describe()

    def describe(self, limits: set[str] | None = None) -> str:
        roles = (role for role in self.roles.values() if limits is None or agent_selector(role.name) in limits)
        return (
            "Honor explicit user instructions that require or forbid delegation. Otherwise handle simple reads "
            "and local edits directly. Delegate larger tasks in a fresh context and wait for reports. "
            "Batch independent read-only tasks for parallel work. Up to four tasks can run at once. "
            "Use run_in_background to continue other work. Use action wait with task_ids to wait for all "
            "listed tasks and receive any outstanding reports. Already delivered reports are not repeated. "
            "In interviews, start research first. "
            "Call request_user_input alone each round. Ask independent questions during research. "
            "Wait for evidence and answers before deciding.\n"
            + "\n".join(f"- {role.name}: {role.description}" for role in roles)
        )

    def is_read_only(self, arguments: str) -> bool:
        """Group by role before preparation. Leave malformed calls to normal validation."""
        try:
            values = json.loads(arguments)
        except json.JSONDecodeError:
            return False
        name = values.get("subagent_type") if isinstance(values, dict) else None
        return isinstance(name, str) and name in self.roles and self.roles[name].read_only

    async def prepare(self, arguments: str, *, scope: ToolScope) -> PreparedToolCall | ToolResult:
        prepared = await super().prepare(arguments, scope=scope)
        if isinstance(prepared, ToolResult) or prepared.params["action"] == "wait":
            return prepared
        name = prepared.params["subagent_type"]
        if name not in self.roles:
            if name in self.errors:
                return error_result("invalid_agent", self.errors[name])
            return error_result("unknown_agent", f"Unknown agent role: {name}.")
        if prepared.params["run_in_background"] and not self.roles[name].read_only:
            return error_result("invalid_arguments", "Background tasks require a read-only role.")
        return prepared

    async def execute(self, params: AgentParams) -> AgentTask | AgentWait:
        if params.action == "wait":
            return AgentWait("success", "Wait requested.", task_ids=tuple(dict.fromkeys(params.task_ids)))
        assert params.subagent_type is not None and params.prompt is not None
        return AgentTask(
            "success", "Task requested.", task_id=f"task_{secrets.token_hex(6)}",
            role=self.roles[params.subagent_type], prompt=params.prompt, background=params.run_in_background,
        )
