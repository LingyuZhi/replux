"""Exclusive script tools declared in an active Skill package's tool.json."""

from functools import partial
import json
from pathlib import Path
from typing import Any

from replux.mcp_schema import compile_input_validator, parse_schema_arguments
from replux.skills import SkillToolSpec
from replux.tools.base import (
    PreparedToolCall, RegisteredTool, SkillToolApproval, ToolCategory, ToolDefinition, ToolResult, ToolScope,
    error_result,
)
from replux.tools.process import PROCESS_TERMINATION_GRACE_SECONDS
from replux.tools.run_command import (
    COMMAND_LOG_BYTE_LIMIT, COMMAND_OUTPUT_BYTE_LIMIT, COMMAND_OUTPUT_LINE_LIMIT, COMMAND_TIMEOUT_SECONDS,
    run_logged_process,
)
from replux.tools.session import SessionDirectory


SKILL_TOOL_TIMEOUT_SECONDS: float = COMMAND_TIMEOUT_SECONDS
SKILL_TOOL_GRACE_SECONDS: float = PROCESS_TERMINATION_GRACE_SECONDS
SKILL_TOOL_LINE_LIMIT: int = COMMAND_OUTPUT_LINE_LIMIT
SKILL_TOOL_BYTE_LIMIT: int = COMMAND_OUTPUT_BYTE_LIMIT
SKILL_TOOL_LOG_LIMIT: int = COMMAND_LOG_BYTE_LIMIT


class SkillScriptTool(RegisteredTool):
    """One exclusive script tool active only while its owning Skill is active in Work Mode."""

    category: ToolCategory = "execute"

    def __init__(self, skill_name: str, spec: SkillToolSpec, root: Path, session: SessionDirectory) -> None:
        self.skill_name = skill_name
        self.spec = spec
        self.name = spec.name
        self._root = root
        self._session = session
        self._definition = ToolDefinition(spec.name, spec.description, spec.input_schema)
        self._approval = SkillToolApproval(skill_name, spec.entrypoint, spec.script)
        self._validator = compile_input_validator(spec.input_schema)

    def definition(self) -> ToolDefinition:
        return self._definition

    async def prepare(self, arguments: str, *, scope: ToolScope) -> PreparedToolCall | ToolResult:
        if scope == "plan":
            return self.plan_denied()
        parsed = parse_schema_arguments(self.name, arguments, self._validator, field="input_schema")
        if isinstance(parsed, str):
            return error_result("invalid_arguments", parsed)
        return PreparedToolCall(
            self.name, parsed, self.category, partial(self.execute, parsed), skill_tool=self._approval,
        )

    async def execute(self, params: dict[str, Any]) -> ToolResult:
        stdin_data = json.dumps(params, ensure_ascii=False).encode("utf-8")
        return await run_logged_process(
            [str(self.spec.script)],
            cwd=self._root,
            session=self._session,
            timeout_seconds=SKILL_TOOL_TIMEOUT_SECONDS,
            grace_seconds=SKILL_TOOL_GRACE_SECONDS,
            line_limit=SKILL_TOOL_LINE_LIMIT,
            byte_limit=SKILL_TOOL_BYTE_LIMIT,
            log_limit=SKILL_TOOL_LOG_LIMIT,
            stdin_data=stdin_data,
            subject="Script",
        )
