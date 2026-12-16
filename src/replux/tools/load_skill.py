"""Select a Skill for the current Turn without copying its instructions into history."""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import Field

from replux.skills import ActivateSkill, SkillCatalog, SkillEntry
from replux.tools.base import Tool, ToolParams, ToolResult, error_result


class LoadSkillParams(ToolParams):
    name: str = Field(min_length=1, description="One exact Skill name from the catalog.")
    arguments: str = Field(default="", description="Task arguments, preserving spaces and line breaks.")


@dataclass(frozen=True, kw_only=True)
class SkillLoaded(ToolResult):
    activation: ActivateSkill


class LoadSkillTool(Tool[LoadSkillParams]):
    name = "load_skill"
    category = "read"
    params_model = LoadSkillParams

    def __init__(self, catalog: SkillCatalog, resolve: Callable[[SkillEntry], SkillEntry]) -> None:
        self.catalog = catalog
        self._resolve = resolve
        summaries = [
            f"- {skill.name}: {skill.description}" for entries in catalog.values()
            if (skill := entries[0].skill) is not None and not entries[0].model_error
        ]
        self.loaded = bool(summaries)
        self.description = (
            "Load a matching Skill for this Turn. Use this when instructions refer to the Skill tool. "
            "Call once per Skill, separately from other tools. Follow the instructions in the next Step.\n"
            + "\n".join(summaries)
        )

    async def execute(self, params: LoadSkillParams) -> ToolResult:
        entries = self.catalog.get(params.name)
        if not entries:
            return error_result("unknown_skill", f"Unknown Skill: {params.name}.")
        entry = self._resolve(entries[0])
        if entry.skill is None:
            return error_result("invalid_skill", entry.diagnostic)
        if reason := entry.model_error:
            return error_result("skill_denied", f"Cannot load {params.name} ({reason}).")
        return SkillLoaded(
            "success", f"Loaded Skill: {params.name}.", activation=ActivateSkill(entry, params.arguments),
        )
