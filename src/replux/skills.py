"""Read Skill definitions in worktree, user and built-in search order."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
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
    def manual_restriction(self) -> str:
        if not self.user_invocable:
            return "user-invocable: false"
        if self.mode == "fork":
            return "fork execution is unavailable"
        if self.scope != "turn":
            return "only scope: turn is supported"
        if "model" in self.model_fields_set:
            return "model selection is unavailable"
        if "allowed_tools" in self.model_fields_set:
            return "allowedTools restrictions are unavailable"
        return ""


@dataclass(frozen=True)
class SkillEntry:
    source: str
    path: Path
    skill: Skill | None
    body: str = ""
    error: str = ""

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


# The first source for each name owns it even when the definition is invalid.
SkillCatalog = Mapping[str, Sequence[SkillEntry]]


@dataclass(frozen=True)
class ActivateSkill:
    entry: SkillEntry
    arguments: str

    def prompt(self) -> str:
        skill = self.entry.skill
        assert skill is not None
        body = self.entry.body
        if "$ARGUMENTS" in body:
            body = body.replace("$ARGUMENTS", self.arguments)
        elif self.arguments:
            body += f"\n\nTask arguments:\n{self.arguments}"
        return (
            f"Active Skill: {skill.name}\nSource: {self.entry.path}\n"
            "Follow these instructions for this Turn within the current mode, permissions and user request.\n\n"
            f"{body}"
        )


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
        return SkillEntry(source, path, skill, body)
    except ValidationError as error:
        issue = error.errors(include_input=False)[0]
        field = ".".join(map(str, issue["loc"])) or "frontmatter"
        return SkillEntry(source, path, None, error=f"{field}: {issue['msg']}")
    except OSError as error:
        return SkillEntry(source, path, None, error=error.strerror or str(error))
    except (ValueError, yaml.YAMLError) as error:
        return SkillEntry(source, path, None, error=str(error))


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
