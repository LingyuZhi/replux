"""Discover Markdown roles in project, user, built-in and plugin order."""

from collections.abc import Iterable, Iterator
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from replux.frontmatter import parse_fields, project_directories, read_markdown


BUILTIN_AGENTS = Path(__file__).with_name("builtin_agents")
DEFAULT_MAX_STEPS = 100
ToolName = Annotated[str, Field(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


class AgentDefinition(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str = Field(pattern=r"\S")
    description: str = Field(pattern=r"\S")
    instructions: str
    model: str = Field(default="inherit", pattern=r"^\S+$")
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, gt=0, alias="maxSteps")
    permission_mode: Literal["inherit", "readOnly"] = Field(default="inherit", alias="permissionMode")
    tools: list[ToolName] = Field(default_factory=list)
    disallowed_tools: list[ToolName] = Field(default_factory=list, alias="disallowedTools")

    @property
    def read_only(self) -> bool:
        return self.name in {"Explore", "Plan"} or self.permission_mode == "readOnly"

    def restrict_tools(self, available: set[str]) -> set[str]:
        if "tools" in self.model_fields_set:
            available = available.intersection(self.tools)
        return available.difference(self.disallowed_tools)


def agent_selector(name: str) -> str:
    return f"agent({name})"


def agent_directories(directory: Path, worktree: Path, plugin_roots: Iterable[Path]) -> Iterator[Path]:
    for base in project_directories(directory, worktree):
        yield base / ".replux/agents"
    yield Path.home() / ".replux/agents"
    yield BUILTIN_AGENTS
    for root in plugin_roots:
        yield root / "agents"


def _name_in_broken_header(header: str) -> str | None:
    """A malformed field must not undo a readable name on another line."""
    lines = re.findall(r"""^(?:name|'name'|"name")[ \t]*:.*$""", header, re.MULTILINE)
    if len(lines) != 1:
        return None
    try:
        name = parse_fields(lines[0]).get("name")
    except (ValueError, yaml.YAMLError):
        return None
    return name if isinstance(name, str) and name.strip() else None


def discover_agents(
    directories: Iterable[Path],
) -> tuple[dict[str, AgentDefinition], dict[str, str], tuple[str, ...]]:
    """The first source owns the name, including when its definition fails to load."""
    roles: dict[str, AgentDefinition] = {}
    errors: dict[str, str] = {}
    warnings: list[str] = []
    for directory in directories:
        try:
            paths = sorted(directory.iterdir())
        except FileNotFoundError:
            continue
        except OSError as error:
            warnings.append(f"Cannot scan Agents in {directory}\n{error.strerror}")
            continue
        for path in paths:
            if path.suffix != ".md" or path.is_dir():
                continue
            name = path.stem
            header = ""
            try:
                header, body = read_markdown(path)
                fields = parse_fields(header)
                declared = fields.get("name")
                if isinstance(declared, str) and declared.strip():
                    name = declared
                if not body.strip():
                    raise ValueError("Expected a Markdown body.")
                if "instructions" in fields:
                    raise ValueError("Put instructions in the Markdown body.")
                role = AgentDefinition.model_validate({**fields, "instructions": body.strip()})
            except ValidationError as error:
                issue = error.errors(include_input=False)[0]
                reason = f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}"
            except (OSError, ValueError, yaml.YAMLError) as error:
                name = _name_in_broken_header(header) or name
                reason = str(error)
            else:
                if name not in errors:
                    roles.setdefault(name, role)
                continue
            diagnostic = f"Agent error in {path}\n{reason}"
            warnings.append(diagnostic)
            if name not in roles:
                errors.setdefault(name, diagnostic)
    return roles, errors, tuple(warnings)
