"""Shared permission types, modes, and decision objects."""

from dataclasses import dataclass
from typing import Literal


PermissionMode = Literal["strict", "default", "acceptEdits", "auto", "bypassPermissions"]
PERMISSION_MODES: tuple[PermissionMode, ...] = ("strict", "default", "acceptEdits", "auto", "bypassPermissions")

# Default stays bypassPermissions until HITL confirmation is enabled.
DEFAULT_PERMISSION_MODE: PermissionMode = "bypassPermissions"

PermissionEffect = Literal["allow", "deny", "ask"]
PermissionLayer = Literal["dangerous_command", "path_sandbox", "rule", "mode", "auto_classifier"]


@dataclass(frozen=True)
class PermissionDecision:
    """Immutable outcome of evaluating the permission layers for one Tool Call."""

    effect: PermissionEffect
    reason: str
    layer: PermissionLayer
    suggested_rule: str | None = None


def validate_permission_mode(mode: str) -> PermissionMode:
    """Validate and narrow a permission mode string, failing fast on invalid values."""
    if mode not in PERMISSION_MODES:
        expected = ", ".join(PERMISSION_MODES)
        raise ValueError(f"Unknown permission mode: {mode!r}. Expected one of: {expected}.")
    return mode
