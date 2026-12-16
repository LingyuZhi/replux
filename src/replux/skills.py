"""Read Skill definitions in worktree, user and built-in search order."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml


BUILTIN_SKILLS = Path(__file__).with_name("builtin_skills")
ToolName = Annotated[str, Field(pattern=r"\S")]


class Skill(BaseModel):
    model_config = ConfigDict(strict=True)

    name: str = Field(max_length=64, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    description: str = Field(max_length=1024, pattern=r"\S")
    license: str = ""
    compatibility: str = Field(default="", max_length=500)
    metadata: dict[str, object] = Field(default_factory=dict)
    user_invocable: bool = Field(default=True, alias="user-invocable")
    disable_model_invocation: bool = Field(default=False, alias="disable-model-invocation")
    mode: Literal["inline", "fork"] = "inline"
    scope: Literal["turn", "session"] = "turn"
    model: str = Field(default="inherit", pattern=r"\S")
    history: Literal["none", "recent", "summary"] = "none"
    allowed_tools: list[ToolName] = Field(default_factory=list, alias="allowedTools")
    external_tools: str | list[ToolName] = Field(default="", alias="allowed-tools")

    @property
    def execution_restriction(self) -> str:
        if self.mode == "fork":
            return "fork execution is unavailable"
        if "model" in self.model_fields_set:
            return "model selection is unavailable"
        return ""

    @property
    def manual_restriction(self) -> str:
        return self.execution_restriction if self.user_invocable else "user-invocable: false"


@dataclass(frozen=True)
class SkillEntry:
    source: str
    path: Path
    skill: Skill | None
    expected_name: str
    body: str = ""
    error: str = ""
    allow_implicit_invocation: bool = True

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
        return self.skill.execution_restriction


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
        return (
            f"Active Skill: {self.skill.name}\nSource: {self.entry.path}\n"
            f"Follow these instructions {duration} within the current mode, permissions and user request.\n\n"
            f"{body}"
        )


def allowed_tools(active: Iterable[ActivateSkill]) -> set[str] | None:
    """An omitted allowlist leaves the current scope intact. An empty one allows only system tools."""
    limits = [set(item.skill.allowed_tools) for item in active if "allowed_tools" in item.skill.model_fields_set]
    if not limits:
        return None
    return set.intersection(*limits) | {"load_skill", "compact_context", "request_user_input", "request_plan_approval"}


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
        body = text[header.end():]
        if not body.strip():
            raise ValueError("Expected a Markdown body.")
        return SkillEntry(
            source, path, skill, name, body, allow_implicit_invocation=_allows_implicit_invocation(path),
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
    missing = [
        tool for tool in entry.skill.allowed_tools if tool not in registered
        and not (discovering_mcp and (tool == "load_mcp_tools" or tool.startswith("mcp__")))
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
