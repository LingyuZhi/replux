"""Shared permission types, modes, and decision objects."""

from dataclasses import dataclass
from typing import Literal


PermissionMode = Literal["strict", "default", "acceptEdits", "auto", "bypassPermissions"]
PERMISSION_MODES: tuple[PermissionMode, ...] = ("strict", "default", "acceptEdits", "auto", "bypassPermissions")

DEFAULT_PERMISSION_MODE: PermissionMode = "default"

PermissionEffect = Literal["allow", "deny", "ask"]
PERMISSION_EFFECTS: tuple[PermissionEffect, ...] = ("allow", "ask", "deny")
PermissionLayer = Literal["dangerous_command", "path_sandbox", "rule", "mode", "auto_classifier"]
PermissionResolution = Literal["allow_once", "allow_session", "allow_always", "deny"]
PERMISSION_RESOLUTIONS: tuple[PermissionResolution, ...] = (
    "allow_once",
    "allow_session",
    "allow_always",
    "deny",
)
STRICT_PERMISSION_RESOLUTIONS: tuple[PermissionResolution, ...] = ("allow_once", "deny")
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


def validate_permission_effect(effect: str) -> PermissionEffect:
    """Validate and narrow a rule effect string, failing fast on invalid values."""
    if effect not in PERMISSION_EFFECTS:
        raise ValueError(f"Unknown rule effect: {effect!r}.")
    return effect


def validate_permission_resolution(decision: str) -> PermissionResolution:
    """Validate and narrow an HITL permission decision string, failing fast on invalid values."""
    if decision not in PERMISSION_RESOLUTIONS:
        expected = ", ".join(PERMISSION_RESOLUTIONS)
        raise ValueError(f"Unknown permission decision: {decision!r}. Expected one of: {expected}.")
    return decision
