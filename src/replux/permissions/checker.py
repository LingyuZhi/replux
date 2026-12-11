"""PermissionChecker combining permission layers before Tool Call execution."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from replux.permissions.dangerous import DangerousCommandDetector
from replux.permissions.sandbox import PathSandbox
from replux.permissions.types import PermissionDecision, PermissionMode, validate_permission_mode
from replux.tools.base import ToolCategory


class PermissionChecker:
    """Evaluate permission layers for one validated Tool Call."""

    def __init__(self, sandbox: PathSandbox | None = None) -> None:
        self._dangerous = DangerousCommandDetector()
        self._sandbox = sandbox if sandbox is not None else PathSandbox(Path.cwd())

    async def check(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        category: ToolCategory,
        mode: PermissionMode,
    ) -> PermissionDecision:
        validated_mode = validate_permission_mode(mode)
        if tool_name == "run_command":
            command = params["command"]
            if not isinstance(command, str):
                raise TypeError("run_command requires a string 'command' parameter.")
            reason = self._dangerous.check(command)
            if reason is not None:
                return PermissionDecision(
                    effect="deny",
                    reason=reason,
                    layer="dangerous_command",
                )
        sandbox_reason = self._sandbox.check(tool_name, params)
        if sandbox_reason is not None:
            return PermissionDecision(
                effect="deny",
                reason=sandbox_reason,
                layer="path_sandbox",
            )
        return PermissionDecision(
            effect="allow",
            reason=f"Allowed in {validated_mode} mode.",
            layer="mode",
        )
