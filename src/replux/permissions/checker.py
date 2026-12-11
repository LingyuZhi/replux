"""PermissionChecker combining permission layers before Tool Call execution."""

from collections.abc import Mapping
from typing import Any

from replux.permissions.dangerous import DangerousCommandDetector
from replux.permissions.types import PermissionDecision, PermissionMode, validate_permission_mode
from replux.tools.base import ToolCategory


class PermissionChecker:
    """Evaluate permission layers for one validated Tool Call."""

    def __init__(self) -> None:
        self._dangerous = DangerousCommandDetector()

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
        return PermissionDecision(
            effect="allow",
            reason=f"Allowed in {validated_mode} mode.",
            layer="mode",
        )
