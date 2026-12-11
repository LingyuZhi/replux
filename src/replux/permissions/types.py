"""Shared permission types, modes, and decision objects."""

from dataclasses import dataclass
from typing import Literal


PermissionMode = Literal["strict", "default", "acceptEdits", "auto", "bypassPermissions"]
PERMISSION_MODES: tuple[PermissionMode, ...] = ("strict", "default", "acceptEdits", "auto", "bypassPermissions")

# Default stays bypassPermissions until HITL confirmation is enabled.
DEFAULT_PERMISSION_MODE: PermissionMode = "bypassPermissions"

PermissionEffect = Literal["allow", "deny", "ask"]
PermissionLayer = Literal["dangerous_command", "path_sandbox", "rule", "mode", "auto_classifier"]
RuleScope = Literal["session", "local", "project", "user"]


@dataclass(frozen=True)
class PermissionLayerConfig:
    """Validated permission settings loaded from one configuration layer."""

    mode: PermissionMode | None = None
    allowed_paths: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()
    ask: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()


@dataclass(frozen=True)
class PermissionsConfig:
    """Three persisted permission layers loaded at startup."""

    user: PermissionLayerConfig = PermissionLayerConfig()
    project: PermissionLayerConfig = PermissionLayerConfig()
    local: PermissionLayerConfig = PermissionLayerConfig()

    @property
    def default_mode(self) -> PermissionMode | None:
        if self.local.mode is not None:
            return self.local.mode
        if self.project.mode is not None:
            return self.project.mode
        return self.user.mode

    @property
    def allowed_paths(self) -> tuple[str, ...]:
        return (*self.user.allowed_paths, *self.project.allowed_paths, *self.local.allowed_paths)


@dataclass(frozen=True)
class RuleMatch:
    """Winning rule verdict produced by the four-layer RuleEngine."""

    effect: PermissionEffect
    scope: RuleScope
    rule: str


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
