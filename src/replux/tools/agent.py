"""Delegate one foreground task to a built-in role."""

from dataclasses import dataclass
import json
import secrets
from typing import Literal

from pydantic import Field

from replux.tools.base import PreparedToolCall, Tool, ToolParams, ToolResult, ToolScope, error_result


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    instructions: str
    read_only: bool

    @property
    def selector(self) -> str:
        return f"agent({self.name})"


BUILTINS = {
    role.name: role for role in (
        AgentDefinition(
            "Explore", "Find facts, evidence and file locations (read-only).",
            "Read-only investigation. Check the specific project facts below. Cite files and line numbers, "
            "summarize the evidence and identify any gaps. Do not run tests or change files.",
            read_only=True,
        ),
        AgentDefinition(
            "Plan", "Compare options and suggest steps and checks (read-only).",
            "Read-only planning. Compare viable options against the project constraints. Explain trade-offs, "
            "recommend an approach and describe how to implement and verify it. Do not run tests or change files.",
            read_only=True,
        ),
        AgentDefinition(
            "general-purpose", "Investigate, implement and verify within permissions.",
            "Inspect the relevant code, make the requested changes when permitted and verify the result. "
            "Report changes, checks, failures and remaining work.",
            read_only=False,
        ),
    )
}
AGENT_SELECTORS = frozenset(role.selector for role in BUILTINS.values())


def agent_description(limits: set[str] | None = None) -> str:
    roles = [role for role in BUILTINS.values() if limits is None or role.selector in limits]
    return (
        "Honor explicit user instructions that require or forbid delegation. Otherwise handle simple reads "
        "and local edits directly. Delegate larger tasks in a fresh context and wait for reports. "
        "Batch independent read-only tasks for parallel work. In interviews, start research first. "
        "Call request_user_input alone each round. Ask independent questions during research. "
        "Wait for evidence and answers before deciding.\n"
        + "\n".join(f"- {role.name}: {role.description}" for role in roles)
    )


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
    description = agent_description()
    params_model = AgentParams
    category = "read"

    @staticmethod
    def is_read_only(arguments: str) -> bool:
        """Group by role before preparation. Leave malformed calls to normal validation."""
        try:
            values = json.loads(arguments)
        except json.JSONDecodeError:
            return False
        name = values.get("subagent_type") if isinstance(values, dict) else None
        return isinstance(name, str) and name in BUILTINS and BUILTINS[name].read_only

    async def prepare(self, arguments: str, *, scope: ToolScope) -> PreparedToolCall | ToolResult:
        prepared = await super().prepare(arguments, scope=scope)
        if isinstance(prepared, PreparedToolCall) and (name := prepared.params["subagent_type"]) not in BUILTINS:
            return error_result("unknown_agent", f"Unknown agent role: {name}.")
        return prepared

    async def execute(self, params: AgentParams) -> AgentTask:
        return AgentTask(
            "success", "Task requested.", task_id=f"task_{secrets.token_hex(6)}",
            role=BUILTINS[params.subagent_type], prompt=params.prompt,
        )
