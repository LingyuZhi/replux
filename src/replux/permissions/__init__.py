"""Permission core components independent of TUI and protocol details."""

from replux.permissions.checker import PermissionChecker
from replux.permissions.dangerous import DangerousCommandDetector
from replux.permissions.rules import ParsedRule, RuleEngine, escape_glob_literal, parse_rule
from replux.permissions.sandbox import PathSandbox
from replux.permissions.types import (
    DEFAULT_PERMISSION_MODE,
    PERMISSION_EFFECTS,
    PERMISSION_MODES,
    PERMISSION_RESOLUTIONS,
    STRICT_PERMISSION_RESOLUTIONS,
    PermissionDecision,
    PermissionEffect,
    PermissionLayer,
    PermissionLayerConfig,
    PermissionMode,
    PermissionResolution,
    PermissionsConfig,
    RuleMatch,
    RuleScope,
    validate_permission_effect,
    validate_permission_mode,
    validate_permission_resolution,
)

__all__ = [
    "DEFAULT_PERMISSION_MODE",
    "DangerousCommandDetector",
    "PERMISSION_EFFECTS",
    "PERMISSION_MODES",
    "PERMISSION_RESOLUTIONS",
    "ParsedRule",
    "PathSandbox",
    "PermissionChecker",
    "PermissionDecision",
    "PermissionEffect",
    "PermissionLayer",
    "PermissionLayerConfig",
    "PermissionMode",
    "PermissionResolution",
    "PermissionsConfig",
    "RuleEngine",
    "RuleMatch",
    "RuleScope",
    "STRICT_PERMISSION_RESOLUTIONS",
    "escape_glob_literal",
    "parse_rule",
    "validate_permission_effect",
    "validate_permission_mode",
    "validate_permission_resolution",
]
