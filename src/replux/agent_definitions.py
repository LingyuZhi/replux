"""Discover Markdown roles in project, user, built-in and plugin order."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from replux.frontmatter import read_markdown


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

    @property
    def selector(self) -> str:
        return f"agent({self.name})"

    def restrict_tools(self, available: set[str]) -> set[str]:
        if "tools" in self.model_fields_set:
            available = available.intersection(self.tools)
        return available.difference(self.disallowed_tools)


def agent_directories(directory: Path, worktree: Path, plugin_roots: Iterable[Path]) -> Iterator[Path]:
    directory = directory.resolve()
    home = Path.home()
    if not directory.is_relative_to(worktree):
        worktree = directory
    for base in (directory, *directory.parents):
        if base != home:
            yield base / ".replux/agents"
        if base == worktree:
            break
    yield home / ".replux/agents"
    yield BUILTIN_AGENTS
    for root in plugin_roots:
        yield root / "agents"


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
            try:
                fields, body = read_markdown(path)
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
