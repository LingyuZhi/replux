"""Layer 3 rule parser and four-layer glob rule engine."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Literal

from replux.permissions.types import (
    PermissionEffect,
    PermissionLayerConfig,
    PermissionsConfig,
    RuleMatch,
    RuleScope,
    validate_permission_effect,
)


_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_FILE_TOOLS = frozenset({"read_file", "write_file", "edit_file", "find_files", "search_content"})
_DEFAULT_DOT_PATH_TOOLS = frozenset({"find_files", "search_content"})
_ESCAPABLE_CHARS = frozenset({"*", "?", "\\"})

_TokenKind = Literal["LIT", "STAR", "GLOBSTAR", "QMARK", "SLASH"]
_Token = tuple[_TokenKind, str]


@dataclass(frozen=True)
class ParsedRule:
    """Validated permission rule compiled for fast matching."""

    raw: str
    tool_name: str
    pattern: str | None
    _matcher: re.Pattern[str] | None

    def matches(self, tool_name: str, target: str | None) -> bool:
        if self.tool_name == "*":
            return True
        if self.tool_name != tool_name:
            return False
        if self.pattern is None:
            return True
        if target is None or self._matcher is None:
            return False
        return self._matcher.fullmatch(target) is not None

    def covers_tool(self, tool_name: str) -> bool:
        if self.matches(tool_name, None):
            return True
        if self.tool_name != tool_name or not self.pattern or self.pattern.strip("*"):
            return False
        # A single path wildcard cannot cross directory boundaries.
        return tool_name in {"run_command", "agent"} or (tool_name in _FILE_TOOLS and len(self.pattern) >= 2)


def _tokenize_path_glob(pattern: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    length = len(pattern)
    while index < length:
        char = pattern[index]
        if char == "\\" and index + 1 < length and pattern[index + 1] in _ESCAPABLE_CHARS:
            tokens.append(("LIT", pattern[index + 1]))
            index += 2
        elif char == "*":
            if index + 1 < length and pattern[index + 1] == "*":
                while index < length and pattern[index] == "*":
                    index += 1
                tokens.append(("GLOBSTAR", "**"))
            else:
                tokens.append(("STAR", "*"))
                index += 1
        elif char == "?":
            tokens.append(("QMARK", "?"))
            index += 1
        elif char == "/":
            tokens.append(("SLASH", "/"))
            index += 1
        else:
            tokens.append(("LIT", char))
            index += 1
    result: list[_Token] = []
    i = 0
    while i < len(tokens):
        if (
            tokens[i][0] == "GLOBSTAR"
            and (i == 0 or tokens[i - 1][0] == "SLASH")
            and i + 2 < len(tokens)
            and tokens[i + 1][0] == "SLASH"
            and tokens[i + 2][0] == "GLOBSTAR"
            and (i + 3 == len(tokens) or tokens[i + 3][0] == "SLASH")
        ):
            i += 2
            continue
        result.append(tokens[i])
        i += 1
    return result


def _compile_path_glob(pattern: str) -> re.Pattern[str]:
    tokens = _tokenize_path_glob(pattern)
    parts: list[str] = [r"\A"]
    index = 0
    length = len(tokens)
    while index < length:
        kind, value = tokens[index]
        if kind == "GLOBSTAR":
            at_segment_start = index == 0 or tokens[index - 1][0] == "SLASH"
            followed_by_slash = index + 1 < length and tokens[index + 1][0] == "SLASH"
            if at_segment_start and followed_by_slash:
                parts.append("(?:.*/)?")
                index += 2
            else:
                parts.append(".*")
                index += 1
        elif kind == "STAR":
            parts.append("[^/]*")
            index += 1
        elif kind == "QMARK":
            parts.append("[^/]")
            index += 1
        elif kind == "SLASH":
            parts.append("/")
            index += 1
        else:
            parts.append(re.escape(value))
            index += 1
    parts.append(r"\Z")
    return re.compile("".join(parts), re.DOTALL)


def _compile_string_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = [r"\A"]
    index = 0
    length = len(pattern)
    while index < length:
        char = pattern[index]
        if char == "\\" and index + 1 < length and pattern[index + 1] in _ESCAPABLE_CHARS:
            parts.append(re.escape(pattern[index + 1]))
            index += 2
        elif char == "*":
            while index < length and pattern[index] == "*":
                index += 1
            parts.append(".*")
        elif char == "?":
            parts.append(".")
            index += 1
        else:
            parts.append(re.escape(char))
            index += 1
    parts.append(r"\Z")
    return re.compile("".join(parts), re.DOTALL)


def escape_glob_literal(value: str) -> str:
    """Escape glob metacharacters so a generated rule matches only this exact target."""
    return value.replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?")


def parse_rule(raw: str) -> ParsedRule:
    """Parse and validate a permission rule in '*', 'tool', or 'tool(pattern)' form."""
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError("Permission rule must be a non-empty string without NUL bytes.")
    if raw == "*":
        return ParsedRule(raw=raw, tool_name="*", pattern=None, _matcher=None)
    if raw == "investigate":
        return ParsedRule(raw, "agent", "Explore", _compile_string_glob("Explore"))
    open_index = raw.find("(")
    if open_index != -1:
        if not raw.endswith(")"):
            raise ValueError("Parameterized permission rule must end with ')'.")
        tool_name = raw[:open_index]
        pattern = raw[open_index + 1 : -1]
        if not _TOOL_NAME.fullmatch(tool_name):
            raise ValueError("Permission rule has an invalid tool name.")
        if not pattern or not pattern.strip():
            raise ValueError("Permission rule pattern must not be empty.")
        matcher: re.Pattern[str] | None = None
        if tool_name in _FILE_TOOLS:
            matcher = _compile_path_glob(pattern)
        elif tool_name in {"run_command", "agent"}:
            matcher = _compile_string_glob(pattern)
        return ParsedRule(raw=raw, tool_name=tool_name, pattern=pattern, _matcher=matcher)
    if not _TOOL_NAME.fullmatch(raw):
        raise ValueError("Permission rule must be '*', a valid tool name, or 'tool(pattern)'.")
    return ParsedRule(raw=raw, tool_name=raw, pattern=None, _matcher=None)


class _CompiledLayer:
    def __init__(self, scope: RuleScope, config: PermissionLayerConfig | None) -> None:
        self.scope = scope
        layer = config if config is not None else PermissionLayerConfig()
        self.deny: list[ParsedRule] = [parse_rule(item) for item in layer.deny]
        self.ask: list[ParsedRule] = [parse_rule(item) for item in layer.ask]
        self.allow: list[ParsedRule] = [parse_rule(item) for item in layer.allow]
        self.version = 0

    def add(self, effect: PermissionEffect, rule: ParsedRule) -> None:
        buckets: dict[PermissionEffect, list[ParsedRule]] = {
            "deny": self.deny,
            "ask": self.ask,
            "allow": self.allow,
        }
        bucket = buckets[effect]
        if any(existing.raw == rule.raw for existing in bucket):
            return
        bucket.append(rule)
        self.version += 1

    def clear(self) -> None:
        if self.allow or self.ask or self.deny:
            self.allow.clear()
            self.ask.clear()
            self.deny.clear()
            self.version += 1

    def evaluate(self, tool_name: str, target: str | None) -> RuleMatch | None:
        buckets: tuple[tuple[PermissionEffect, list[ParsedRule]], ...] = (
            ("deny", self.deny),
            ("ask", self.ask),
            ("allow", self.allow),
        )
        for effect, rules in buckets:
            for rule in rules:
                if rule.matches(tool_name, target):
                    return RuleMatch(effect=effect, scope=self.scope, rule=rule.raw)
        return None


class RuleEngine:
    """Evaluate permission rules across Session > Local > Project > User layers."""

    def __init__(
        self,
        root: Path | str,
        *,
        session: PermissionLayerConfig | None = None,
        local: PermissionLayerConfig | None = None,
        project: PermissionLayerConfig | None = None,
        user: PermissionLayerConfig | None = None,
        local_path: Path | None = None,
    ) -> None:
        base = Path(root).expanduser()
        if not base.is_absolute():
            base = Path.cwd() / base
        self._root = base.resolve(strict=False)
        if local_path is not None:
            expanded_local = Path(local_path).expanduser()
            self._local_path = Path(os.path.abspath(expanded_local))
        else:
            self._local_path = self._root / ".replux" / "permissions.local.yaml"
        self._session = _CompiledLayer("session", session)
        self._local = _CompiledLayer("local", local)
        self._project = _CompiledLayer("project", project)
        self._user = _CompiledLayer("user", user)
        self._layers: tuple[_CompiledLayer, ...] = (
            self._session,
            self._local,
            self._project,
            self._user,
        )

    @classmethod
    def from_config(
        cls,
        root: Path | str,
        config: PermissionsConfig,
        *,
        session: PermissionLayerConfig | None = None,
        local_path: Path | None = None,
    ) -> "RuleEngine":
        return cls(
            root,
            session=session,
            local=config.local,
            project=config.project,
            user=config.user,
            local_path=local_path,
        )

    @property
    def root(self) -> Path:
        return self._root

    @property
    def local_path(self) -> Path:
        return self._local_path

    @property
    def version(self) -> tuple[int, int]:
        return self._session.version, self._local.version

    def fork(self) -> "RuleEngine":
        """Share persistent rule layers while isolating temporary session approvals."""
        clone = RuleEngine.__new__(RuleEngine)
        clone._root = self._root
        clone._local_path = self._local_path
        clone._session = _CompiledLayer("session", None)
        clone._local = self._local
        clone._project = self._project
        clone._user = self._user
        clone._layers = (clone._session, clone._local, clone._project, clone._user)
        return clone

    def add_session_rule(self, rule: str, *, effect: PermissionEffect = "allow") -> None:
        self._session.add(validate_permission_effect(effect), parse_rule(rule))

    def clear_session_rules(self) -> None:
        self._session.clear()

    def add_local_rule(self, rule: str, *, effect: PermissionEffect = "allow") -> None:
        self._local.add(validate_permission_effect(effect), parse_rule(rule))

    async def persist_local_rule(self, rule: str, *, effect: PermissionEffect = "allow") -> Path:
        """Persist one rule atomically to the local permissions file and apply it in memory."""
        from replux.config import append_local_permission_rule

        validated_effect = validate_permission_effect(effect)
        parsed = parse_rule(rule)
        writing = asyncio.create_task(
            asyncio.to_thread(append_local_permission_rule, self._local_path, rule, effect=validated_effect),
        )
        cancelled = False
        while not writing.done():
            try:
                await asyncio.shield(writing)
            except asyncio.CancelledError:
                cancelled = True
        writing.result()
        self._local.add(validated_effect, parsed)
        if cancelled:
            raise asyncio.CancelledError
        return self._local_path

    def _target_for(self, tool_name: str, params: Mapping[str, Any]) -> str | None:
        if tool_name in _FILE_TOOLS:
            raw_path = params.get("path", ".") if tool_name in _DEFAULT_DOT_PATH_TOOLS else params["path"]
            if not isinstance(raw_path, str):
                raise TypeError(f"{tool_name} requires a string 'path' parameter.")
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = self._root / candidate
            resolved = candidate.resolve(strict=False)
            if resolved.is_relative_to(self._root):
                return resolved.relative_to(self._root).as_posix()
            return resolved.as_posix()
        if tool_name == "run_command":
            command = params["command"]
            if not isinstance(command, str):
                raise TypeError("run_command requires a string 'command' parameter.")
            return command.strip()
        if tool_name == "agent":
            if params.get("action") == "wait":
                return None
            role = params["subagent_type"]
            if not isinstance(role, str):
                raise TypeError("agent requires a string 'subagent_type' parameter.")
            return role
        return None

    def exact_rule(self, tool_name: str, params: Mapping[str, Any]) -> str | None:
        """Build an exact-match rule with literal glob metacharacters escaped, or None if invalid."""
        if not _TOOL_NAME.fullmatch(tool_name):
            return None
        target = self._target_for(tool_name, params)
        if target is None:
            # Waiting has no role target. A bare agent grant would also authorize every spawn.
            return None if tool_name == "agent" else tool_name
        if not target or not target.strip() or "\x00" in target:
            return None
        return f"{tool_name}({escape_glob_literal(target)})"

    def evaluate(self, tool_name: str, params: Mapping[str, Any], *, deny_only: bool = False) -> RuleMatch | None:
        """Find the highest-priority applicable rule across all four layers."""
        target = self._target_for(tool_name, params)
        for layer in self._layers:
            match = layer.evaluate(tool_name, target)
            if match is not None and (not deny_only or match.effect == "deny"):
                return match
        return None

    def denies_tool(self, name: str) -> bool:
        """A higher-priority exception keeps the tool available for per-call checks."""
        for layer in self._layers:
            if any(rule.covers_tool(name) for rule in layer.deny):
                return True
            if any(rule.tool_name in (name, "*") for rule in (*layer.ask, *layer.allow)):
                return False
        return False
