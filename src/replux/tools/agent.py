"""Delegate one foreground task to a named role."""

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import secrets
from typing import Literal

from pydantic import Field

from replux.agent_definitions import BUILTIN_AGENTS, AgentDefinition, agent_selector, discover_agents
from replux.tools.base import PreparedToolCall, Tool, ToolParams, ToolResult, ToolScope, error_result


class AgentParams(ToolParams):
    action: Literal["spawn"] = "spawn"
    subagent_type: str = Field(pattern=r"\S", description="Exact role name.")
    prompt: str = Field(pattern=r"\S", description="Goal, context, scope and deliverable.")
    run_in_background: Literal[False] = False


@dataclass(frozen=True, kw_only=True)
class AgentTask(ToolResult):
    task_id: str
    role: AgentDefinition
    prompt: str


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
            "Batch independent read-only tasks for parallel work. In interviews, start research first. "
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
        if isinstance(prepared, PreparedToolCall) and (name := prepared.params["subagent_type"]) not in self.roles:
            if name in self.errors:
                return error_result("invalid_agent", self.errors[name])
            return error_result("unknown_agent", f"Unknown agent role: {name}.")
        return prepared

    async def execute(self, params: AgentParams) -> AgentTask:
        return AgentTask(
            "success", "Task requested.", task_id=f"task_{secrets.token_hex(6)}",
            role=self.roles[params.subagent_type], prompt=params.prompt,
        )
