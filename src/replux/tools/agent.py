"""Delegate work to a named role or fork the current request."""

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import secrets
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from replux.agent_definitions import BUILTIN_AGENTS, AgentDefinition, agent_selector, discover_agents
from replux.tools.base import PreparedToolCall, Tool, ToolParams, ToolResult, ToolScope, error_result


FORK = AgentDefinition(
    name="Fork", description="Omit subagent_type for a background Fork of this context.",
    instructions=(
        "Work only on the assignment below. Perform permitted actions directly. Use only inline Skills. "
        "Do not start a conversation or request confirmation. Report to the parent in short sections as applicable."
    ),
)


class AgentParams(ToolParams):
    action: Literal["spawn", "wait"] = "spawn"
    subagent_type: str = Field(default_factory=str, pattern=r"\S")
    prompt: str = Field(default_factory=str, pattern=r"\S")
    run_in_background: bool = False
    task_ids: list[Annotated[str, Field(pattern=r"\S")]] = Field(default_factory=list, min_length=1)

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if self.action == "wait":
            if not self.task_ids or self.model_fields_set - {"action", "task_ids"}:
                raise ValueError("Use wait with only task_ids, a nonempty list of Task IDs.")
        elif not self.prompt or self.task_ids:
            raise ValueError("Use spawn with prompt. Only wait accepts task_ids.")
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
        fork = FORK.description + " " if limits is None or agent_selector("") in limits else ""
        return (
            "Honor explicit requests to delegate or forbid it. Do simple reads and local edits directly. "
            "Spawn up to four tasks with prompt (goal, scope, result). Set subagent_type for fresh context. "
            f"{fork}Use run_in_background for IDs. Wait with task_ids. Assign separate files in the shared workspace. "
            "No isolation, merge or rollback. Review blocked work against the request. "
            "Research first. Ask independent questions via request_user_input alone each round. Await evidence and answers.\n"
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
        if name and name not in self.roles:
            if name in self.errors:
                return error_result("invalid_agent", self.errors[name])
            return error_result("unknown_agent", f"Unknown agent role: {name}.")
        return prepared

    async def execute(self, params: AgentParams) -> AgentTask | AgentWait:
        if params.action == "wait":
            return AgentWait("success", "Wait requested.", task_ids=tuple(dict.fromkeys(params.task_ids)))
        return AgentTask(
            "success", "Task requested.", task_id=f"task_{secrets.token_hex(6)}",
            role=self.roles[params.subagent_type] if params.subagent_type else FORK,
            prompt=params.prompt, background=not params.subagent_type or params.run_in_background,
        )
