"""Permission core components independent of TUI and protocol details."""

from replux.permissions.checker import PermissionChecker
from replux.permissions.dangerous import DangerousCommandDetector
from replux.permissions.rules import ParsedRule, RuleEngine, parse_rule
from replux.permissions.sandbox import PathSandbox
from replux.permissions.types import (
    DEFAULT_PERMISSION_MODE,
    PERMISSION_MODES,
    PermissionDecision,
    PermissionEffect,
    PermissionLayer,
    PermissionLayerConfig,
    PermissionMode,
    PermissionsConfig,
    RuleMatch,
    RuleScope,
    validate_permission_mode,
)

__all__ = [
    "DEFAULT_PERMISSION_MODE",
    "DangerousCommandDetector",
    "PERMISSION_MODES",
    "ParsedRule",
    "PathSandbox",
    "PermissionChecker",
    "PermissionDecision",
    "PermissionEffect",
    "PermissionLayer",
    "PermissionLayerConfig",
    "PermissionMode",
    "PermissionsConfig",
    "RuleEngine",
    "RuleMatch",
    "RuleScope",
    "parse_rule",
    "validate_permission_mode",
]
