"""Read Skill definitions in worktree, user and built-in search order."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
import errno
import json
import os
from pathlib import Path
import re
import stat
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from replux.mcp_schema import input_schema_error
from replux.tools.agent import AGENT_SELECTORS


BUILTIN_SKILLS = Path(__file__).with_name("builtin_skills")
ToolName = Annotated[str, Field(pattern=r"\S")]


def _is_mcp_tool(name: str) -> bool:
    return name == "load_mcp_tools" or name.startswith("mcp__")


class Skill(BaseModel):
    model_config = ConfigDict(strict=True)

    name: str = Field(max_length=64, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    description: str = Field(pattern=r"\S")
    license: str = ""
    compatibility: str = Field(default="", max_length=500)
    metadata: dict[str, object] = Field(default_factory=dict)
    user_invocable: bool = Field(default=True, alias="user-invocable")
    disable_model_invocation: bool = Field(default=False, alias="disable-model-invocation")
    mode: Literal["inline", "fork"] = "inline"
    scope: Literal["turn", "session"] = "turn"
    model: str = Field(default="inherit", pattern=r"^\S+$")
    history: Literal["none", "recent", "summary"] = "none"
    recent_turns: int | None = Field(default=None, gt=0, alias="recentTurns")
    allowed_tools: list[ToolName] = Field(default_factory=list, alias="allowedTools")
    external_tools: str | list[ToolName] = Field(default="", alias="allowed-tools")

    @property
    def manual_restriction(self) -> str:
        return "" if self.user_invocable else "user-invocable: false"

    @property
    def is_review(self) -> bool:
        return self.name == "review"

    @property
    def needs_mcp_discovery(self) -> bool:
        # Reviews cannot call MCP tools, but declared dependencies still need validation.
        return not self.is_review or any(_is_mcp_tool(name) for name in self.allowed_tools)


@dataclass(frozen=True)
class SkillToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    entrypoint: str
    script: Path


class _ToolManifestItem(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str = Field(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    description: str = Field(pattern=r"\S")
    input_schema: dict[str, Any]
    script: str = Field(pattern=r"\S")


@dataclass(frozen=True)
class SkillEntry:
    source: str
    path: Path
    skill: Skill | None
    expected_name: str
    body: str = ""
    error: str = ""
    allow_implicit_invocation: bool = True
    tools: tuple[SkillToolSpec, ...] = ()

    @property
    def package_dir(self) -> Path | None:
        return self.path.parent if self.path.name == "SKILL.md" else None

    @property
    def diagnostic(self) -> str:
        return f"Skill error in {self.path}\n{self.error}"

    @property
    def manual_error(self) -> str:
        if self.skill is None:
            return self.diagnostic
        if reason := self.skill.manual_restriction:
            return f"Cannot invoke /{self.skill.name} ({reason} in {self.path})."
        return ""

    @property
    def model_error(self) -> str:
        if self.skill is None:
            return self.diagnostic
        if self.skill.disable_model_invocation:
            return "disable-model-invocation: true"
        if not self.allow_implicit_invocation:
            return "agents/openai.yaml policy.allow_implicit_invocation: false"
        return ""


# The first source for each name owns it even when the definition is invalid.
SkillCatalog = Mapping[str, Sequence[SkillEntry]]


@dataclass(frozen=True)
class ActivateSkill:
    entry: SkillEntry
    arguments: str

    @property
    def skill(self) -> Skill:
        skill = self.entry.skill
        assert skill is not None
        return skill

    def prompt(self) -> str:
        body = self.entry.body
        if "$ARGUMENTS" in body:
            body = body.replace("$ARGUMENTS", self.arguments)
        elif self.arguments:
            body += f"\n\nTask arguments:\n{self.arguments}"
        duration = "until deactivated" if self.skill.scope == "session" else "for this Turn"
        package_note = ""
        if (package := self.entry.package_dir) is not None:
            package_note = (
                f"Package directory: {package}\n"
                "Resolve relative file references in these instructions against the package directory "
                "(including sibling files and subdirectories). Read package files only when needed.\n"
            )
        return (
            f"Active Skill: {self.skill.name}\nSource: {self.entry.path}\n{package_note}"
            f"Follow these instructions {duration} within the current mode, permissions and user request.\n\n"
            f"{body}"
        )


def allowed_tools(active: Iterable[ActivateSkill]) -> set[str] | None:
    """An omitted allowlist leaves the current scope intact. An empty one allows only system tools."""
    limits = [set(item.skill.allowed_tools) for item in active if "allowed_tools" in item.skill.model_fields_set]
    if not limits:
        return None
    # Intersect roles, so a general grant cannot widen a narrower Skill.
    for tools in limits:
        if "agent" in tools:
            tools.remove("agent")
            tools.update(AGENT_SELECTORS)
        if "investigate" in tools:
            tools.remove("investigate")
            tools.add("agent(Explore)")
    allowed = set.intersection(*limits)
    if allowed & AGENT_SELECTORS:
        allowed.add("agent")
    return allowed | {"load_skill", "compact_context", "request_user_input", "request_plan_approval"}


def _frontmatter(text: str) -> dict[str, object]:
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if not isinstance(node, yaml.MappingNode):
            raise ValueError("Expected a frontmatter mapping.")
        fields: dict[str, object] = {}
        for key, value in node.value:
            if not isinstance(key, yaml.ScalarNode):
                raise ValueError("Expected a field name.")
            if key.value in fields:
                raise ValueError(f"Duplicate field: {key.value}.")
            try:
                fields[key.value] = loader.construct_object(value, deep=True)
            except (KeyError, IndexError, ValueError) as error:
                raise ValueError(f"{key.value}: invalid YAML value.") from error
        return fields
    finally:
        loader.dispose()


def _allows_implicit_invocation(path: Path) -> bool:
    if path.name != "SKILL.md":
        return True
    metadata = path.parent / "agents/openai.yaml"
    try:
        policy = _frontmatter(metadata.read_text(encoding="utf-8")).get("policy", {})
    except FileNotFoundError:
        return True
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{metadata}: {error}") from error
    allowed = policy.get("allow_implicit_invocation", True) if isinstance(policy, dict) else None
    if not isinstance(allowed, bool):
        raise ValueError(f"{metadata}: policy.allow_implicit_invocation must be a boolean.")
    return allowed


def _parse_json_unique(text: str) -> object:
    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key '{key}'.")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique_object)


def _resolve_package_script(package: Path, entrypoint: str) -> Path:
    if "\x00" in entrypoint or Path(entrypoint).is_absolute():
        raise ValueError("script must be a relative path inside the Skill package.")
    pkg_root = package.resolve(strict=False)
    try:
        resolved = (package / entrypoint).resolve(strict=False)
    except RuntimeError as error:
        raise ValueError(f"script '{entrypoint}' contains a symlink loop.") from error
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"script '{entrypoint}' contains a symlink loop.") from error
        raise ValueError(f"cannot resolve script '{entrypoint}': {error.strerror or error}.") from error
    if not resolved.is_relative_to(pkg_root):
        raise ValueError(f"script '{entrypoint}' must stay inside the Skill package.")
    try:
        info = os.stat(resolved)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ValueError(f"script '{entrypoint}' was not found.") from error
    except OSError as error:
        raise ValueError(f"cannot access script '{entrypoint}': {error.strerror or error}.") from error
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"script '{entrypoint}' must be a regular file.")
    if not (os.access(resolved, os.X_OK) and (info.st_mode & 0o111)):
        raise ValueError(f"script '{entrypoint}' is not executable.")
    return resolved


def _read_package_tools(path: Path) -> tuple[SkillToolSpec, ...]:
    if path.name != "SKILL.md":
        return ()
    manifest = path.parent / "tool.json"
    if not manifest.exists() and not manifest.is_symlink():
        return ()
    try:
        raw = _parse_json_unique(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{manifest}: invalid JSON ({error.msg}).") from error
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"{manifest}: {error}") from error
    if not isinstance(raw, list):
        raise ValueError(f"{manifest}: expected a JSON array of tool definitions.")
    seen: set[str] = set()
    specs: list[SkillToolSpec] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{manifest}[{index}]: expected a tool object.")
        try:
            parsed = _ToolManifestItem.model_validate(item)
        except ValidationError as error:
            issue = error.errors(include_input=False)[0]
            field = ".".join(map(str, issue["loc"])) or "tool"
            raise ValueError(f"{manifest}[{index}].{field}: {issue['msg']}") from error
        if parsed.name in seen:
            raise ValueError(f"{manifest}[{index}].name: duplicate tool name '{parsed.name}'.")
        if problem := input_schema_error(parsed.input_schema, field="input_schema"):
            raise ValueError(f"{manifest}[{index}].input_schema: {problem}")
        try:
            script = _resolve_package_script(path.parent, parsed.script)
        except ValueError as error:
            raise ValueError(f"{manifest}[{index}].script: {error}") from error
        seen.add(parsed.name)
        specs.append(SkillToolSpec(parsed.name, parsed.description, parsed.input_schema, parsed.script, script))
    return tuple(specs)


def _read_skill(source: str, path: Path, name: str) -> SkillEntry:
    try:
        text = path.read_text(encoding="utf-8")
        header = re.match(r"---[ \t]*\n(.*?)^---[ \t]*(?:\n|$)", text, re.MULTILINE | re.DOTALL)
        if header is None:
            raise ValueError("Expected YAML frontmatter between --- lines.")
        fields = _frontmatter(header[1])
        if "context" in fields:
            if fields["context"] != "fork":
                raise ValueError("context must be 'fork'.")
            fields.setdefault("mode", "fork")
        skill = Skill.model_validate(fields)
        if skill.name != name:
            raise ValueError(f"name must match '{name}'.")
        if skill.is_review:
            # Overrides can replace the procedure, but a review always runs in its own read-only fork.
            skill.mode = "fork"
            skill.scope = "turn"
        if skill.history == "recent" and skill.recent_turns is None:
            raise ValueError("history: recent requires a positive integer recentTurns.")
        if skill.history != "recent" and "recentTurns" in fields:
            raise ValueError("recentTurns requires history: recent.")
        if skill.mode != "fork" and skill.history != "none":
            raise ValueError(f"history: {skill.history} requires mode: fork.")
        body = text[header.end():]
        if not body.strip():
            raise ValueError("Expected a Markdown body.")
        return SkillEntry(
            source, path, skill, name, body,
            allow_implicit_invocation=_allows_implicit_invocation(path),
            tools=_read_package_tools(path),
        )
    except ValidationError as error:
        issue = error.errors(include_input=False)[0]
        field = ".".join(map(str, issue["loc"])) or "frontmatter"
        return SkillEntry(source, path, None, name, error=f"{field}: {issue['msg']}")
    except OSError as error:
        return SkillEntry(source, path, None, name, error=error.strerror or str(error))
    except (ValueError, yaml.YAMLError) as error:
        return SkillEntry(source, path, None, name, error=str(error))


def _locations(directory: Path, worktree: Path) -> Iterator[tuple[str, Path, bool]]:
    """Yield each skills directory and whether it also accepts single files."""
    home = Path.home()
    directory = directory.resolve()
    if not directory.is_relative_to(worktree):
        worktree = directory
    for base in (directory, *directory.parents):
        if base != home:
            yield "project", base / ".replux/skills", True
            yield "project", base / ".agents/skills", False
        if base == worktree:
            break
    yield "user", home / ".replux/skills", True
    yield "user", home / ".agents/skills", False
    yield "built-in", BUILTIN_SKILLS, True


def discover_skills(directory: Path, worktree: Path) -> tuple[SkillCatalog, tuple[str, ...]]:
    catalog: dict[str, list[SkillEntry]] = {}
    warnings: list[str] = []
    for source, root, single_files in _locations(directory, worktree):
        try:
            paths = sorted(root.iterdir())
        except FileNotFoundError:
            continue
        except OSError as error:
            warnings.append(f"Cannot scan Skills in {root}\n{error.strerror}")
            continue
        for path in paths:
            if path.is_dir():
                name, entry = path.name, path / "SKILL.md"
            elif single_files and path.suffix == ".md":
                name, entry = path.stem, path
            else:
                continue
            definition = _read_skill(source, entry, name)
            catalog.setdefault(name.casefold(), []).append(definition)
            if definition.error:
                warnings.append(definition.diagnostic)
    return catalog, tuple(warnings)


def check_skill_entry(
    entry: SkillEntry, registered: frozenset[str], *, discovering_mcp: bool,
) -> SkillEntry:
    if entry.skill is None:
        return entry
    if "agent" in registered:
        registered |= AGENT_SELECTORS | {"investigate"}
    conflicts = [tool.name for tool in entry.tools if tool.name in registered]
    if conflicts:
        return replace(
            entry, skill=None,
            error=f"tool.json: tool(s) conflict with existing tool(s): {', '.join(conflicts)}.",
        )
    available = registered | {tool.name for tool in entry.tools}
    missing = [
        tool for tool in entry.skill.allowed_tools if tool not in available
        and not (discovering_mcp and _is_mcp_tool(tool))
    ]
    if missing:
        return replace(entry, skill=None, error=f"allowedTools: unknown tool(s): {', '.join(missing)}.")
    return entry


def reload_skill(
    entry: SkillEntry, registered: frozenset[str], *, discovering_mcp: bool,
) -> SkillEntry:
    return check_skill_entry(
        _read_skill(entry.source, entry.path, entry.expected_name), registered, discovering_mcp=discovering_mcp,
    )


def check_skill_tools(
    catalog: SkillCatalog, registered: frozenset[str], *, discovering_mcp: bool,
) -> tuple[SkillCatalog, tuple[str, ...]]:
    """Defer only MCP names until discovery registers the server tools."""
    checked = {}
    warnings = []
    for name, entries in catalog.items():
        definitions = []
        for entry in entries:
            updated = check_skill_entry(entry, registered, discovering_mcp=discovering_mcp)
            if updated is not entry:
                warnings.append(updated.diagnostic)
            definitions.append(updated)
        checked[name] = definitions
    return checked, tuple(warnings)
