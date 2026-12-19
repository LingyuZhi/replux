"""PermissionChecker combining permission layers before Tool Call execution."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING

from replux.permissions.dangerous import DangerousCommandDetector
from replux.permissions.rules import RuleEngine
from replux.permissions.sandbox import PathSandbox
from replux.permissions.types import PermissionDecision, PermissionMode, validate_permission_mode
from replux.tools.base import PlanVerification, ToolCategory

if TYPE_CHECKING:
    from replux.permissions.classifier import AutoClassifier
    from replux.tools.session import SessionDirectory


class PermissionChecker:
    """Evaluate permission layers for one validated Tool Call."""

    def __init__(
        self,
        sandbox: PathSandbox | None = None,
        rules: RuleEngine | None = None,
    ) -> None:
        self._dangerous = DangerousCommandDetector()
        self._sandbox = sandbox if sandbox is not None else PathSandbox(Path.cwd())
        self._rules = rules if rules is not None else RuleEngine(self._sandbox.root)

    @property
    def rules_version(self) -> tuple[int, int]:
        return self._rules.version

    def fork(self, *, session: "SessionDirectory | None" = None) -> "PermissionChecker":
        """Create an isolated checker sharing persistent rules but not session approvals."""
        return PermissionChecker(self._sandbox.fork(session=session), self._rules.fork())

    def allow_session(self, rule: str) -> None:
        """Record an exact allow rule in the in-memory session layer."""
        self._rules.add_session_rule(rule, effect="allow")

    def clear_session_rules(self) -> None:
        self._rules.clear_session_rules()

    def filter_tools(self, names: set[str]) -> set[str]:
        """Hide unconditional denials before asking a worker to choose a tool."""
        return {name for name in names if not self._rules.denies_tool(name)}

    def set_read_only_roots(self, roots: Sequence[Path | str]) -> None:
        """Replace temporary read-only directories for active Skill packages."""
        self._sandbox.set_read_only_roots(roots)

    async def allow_always(self, rule: str) -> Path:
        """Persist an exact allow rule atomically to the local YAML file and apply it immediately."""
        return await self._rules.persist_local_rule(rule, effect="allow")

    async def check(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        category: ToolCategory,
        mode: PermissionMode,
        classifier: "AutoClassifier | None" = None,
        plan_verification: PlanVerification | None = None,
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
        if sandbox_reason is None and plan_verification is not None:
            for target in plan_verification.targets:
                sandbox_reason = self._sandbox.check_path(target)
                if sandbox_reason is not None:
                    break
        if sandbox_reason is not None:
            return PermissionDecision(
                effect="deny",
                reason=sandbox_reason,
                layer="path_sandbox",
            )
        # Ordinary approvals cannot mask a denial for one-time verification.
        rule_match = self._rules.evaluate(tool_name, params, deny_only=plan_verification is not None)
        if rule_match is not None and rule_match.effect == "deny":
            return PermissionDecision(
                effect="deny",
                reason=f"Matched {rule_match.scope} deny rule {rule_match.rule!r}.",
                layer="rule",
            )
        if category == "interactive":
            return PermissionDecision("allow", "The user responds directly in the panel.", "mode")
        if plan_verification is not None:
            return PermissionDecision(
                effect="ask",
                reason="Verification in Plan Mode requires one-time approval.",
                layer="mode",
            )
        if validated_mode == "strict":
            if rule_match is not None and rule_match.effect == "ask":
                return PermissionDecision(
                    effect="ask",
                    reason=f"Matched {rule_match.scope} ask rule {rule_match.rule!r}.",
                    layer="rule",
                )
            if rule_match is not None:
                return PermissionDecision(
                    effect="ask",
                    reason=(
                        f"Confirmation required in strict mode "
                        f"(overrides {rule_match.scope} allow rule {rule_match.rule!r})."
                    ),
                    layer="mode",
                )
            return PermissionDecision(
                effect="ask",
                reason=f"Confirmation required for {tool_name} in strict mode.",
                layer="mode",
            )
        if validated_mode == "bypassPermissions":
            if rule_match is not None and rule_match.effect == "ask":
                return PermissionDecision(
                    effect="allow",
                    reason=(
                        f"Allowed in bypassPermissions mode "
                        f"(overrides {rule_match.scope} ask rule {rule_match.rule!r})."
                    ),
                    layer="mode",
                )
            if rule_match is not None:
                return PermissionDecision(
                    effect="allow",
                    reason=f"Matched {rule_match.scope} allow rule {rule_match.rule!r}.",
                    layer="rule",
                )
            return PermissionDecision(
                effect="allow",
                reason="Allowed in bypassPermissions mode.",
                layer="mode",
            )
        if rule_match is not None:
            suggested = self._rules.exact_rule(tool_name, params) if rule_match.effect == "ask" else None
            return PermissionDecision(
                effect=rule_match.effect,
                reason=f"Matched {rule_match.scope} {rule_match.effect} rule {rule_match.rule!r}.",
                layer="rule",
                suggested_rule=suggested,
            )
        if category == "read" or (category == "write" and validated_mode in ("acceptEdits", "auto")):
            return PermissionDecision(
                effect="allow",
                reason=f"Allowed {category} operation in {validated_mode} mode.",
                layer="mode",
            )
        suggested_rule = self._rules.exact_rule(tool_name, params)
        if validated_mode == "auto" and tool_name == "run_command" and category == "execute":
            if classifier is None:
                return PermissionDecision(
                    "ask", "No command classifier is available for this Turn.", "auto_classifier", suggested_rule,
                )
            return await classifier.classify(self._sandbox.root, tool_name, params, suggested_rule=suggested_rule)
        return PermissionDecision(
            effect="ask",
            reason=f"Confirmation required for {category} operation in {validated_mode} mode.",
            layer="mode",
            suggested_rule=suggested_rule,
        )
