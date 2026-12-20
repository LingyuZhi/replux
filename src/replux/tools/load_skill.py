"""Select a Skill for the current Turn without copying its instructions into history."""

from collections.abc import Callable
from dataclasses import dataclass
import json

from pydantic import Field

from replux.skills import ActivateSkill, SkillCatalog, SkillEntry
from replux.tools.base import Tool, ToolParams, ToolResult, error_result, summarize_arguments


class LoadSkillParams(ToolParams):
    name: str = Field(min_length=1, description="One exact Skill name from the catalog.")
    arguments: str = Field(default="", description="Task arguments, preserving spaces and line breaks.")


@dataclass(frozen=True, kw_only=True)
class SkillLoaded(ToolResult):
    activation: ActivateSkill


def fork_operation(name: str, arguments: str, result: ToolResult, *, at_limit: bool, subagent: bool) -> str:
    """Report effects and failures without replaying file contents, input text or script output."""
    if isinstance(result, SkillLoaded) or (name == "compact_context" and result.status == "success"):
        return f"{name} · {result.output}" if at_limit else ""
    status = result.error_code or result.status
    if result.log is not None:
        summary = summarize_arguments(arguments) if name == "run_command" else "Skill script"
        return f"{summary} · {result.output[:result.log.preview_start].strip()} Log: {result.log.path}"
    if name in {"load_skill", "agent"}:
        return f"{status} · {result.output}"
    if result.error_code == "unknown_tool":
        return f"{name} · {status}"
    if subagent and name.startswith("mcp__"):
        summary = f"{name} · {status}"
        if result.status != "success":
            reason = result.output.partition("\n")[0]
            summary += f" · {reason[:200]}"
        if path := result.details.get("path"):
            summary += f" Result: {path}"
        return summary
    if name.startswith("mcp__") or name == "request_user_input":
        return f"{name} · {result.to_json(text_only=True)}"
    if result.error_code == "permission_denied" and name in {"read_file", "write_file", "edit_file"}:
        return f"{name} · {json.loads(arguments)['path']} · {status} · {result.output}"
    if subagent and name in {"run_command", "search_content", "find_files"} and result.status != "success":
        return f"{name} · {summarize_arguments(arguments)} · {status} · {result.output}"
    if name in {"write_file", "edit_file"} or result.status != "success":
        return f"{name} · {status} · {result.output}"
    if name == "request_plan_approval":
        return ""
    if name in {"read_file", "search_content", "find_files"}:
        return f"{name} · {status} · {summarize_arguments(arguments)}"
    return f"{name} · {status}"


class LoadSkillTool(Tool[LoadSkillParams]):
    name = "load_skill"
    category = "read"
    params_model = LoadSkillParams

    def __init__(
        self, catalog: SkillCatalog, resolve: Callable[[SkillEntry], SkillEntry], *, inline_only: bool = False,
    ) -> None:
        self.catalog = catalog
        self._resolve = resolve
        self._inline_only = inline_only
        summaries = [
            f"- {skill.name}: {skill.description}" for entries in catalog.values()
            if (skill := entries[0].skill) is not None and not entries[0].model_error
            and (not inline_only or skill.mode == "inline")
        ]
        self.loaded = bool(summaries)
        self.description = (
            "Load a matching Skill for this Turn. Use this when instructions refer to the Skill tool. "
            "Call once per Skill, separately from other tools. Follow inline instructions in the next Step. "
            + ("Only inline Skills are available.\n" if inline_only else "A fork runs separately and returns its result here.\n")
            + "\n".join(summaries)
        )

    def inline_scripts(self) -> set[str]:
        """Use the same on-disk definitions a load request would activate."""
        scripts = set()
        for entries in self.catalog.values():
            entry = self._resolve(entries[0])
            skill = entry.skill
            if skill is None or entry.model_error or skill.mode != "inline":
                continue
            for tool in entry.tools:
                if "allowed_tools" not in skill.model_fields_set or tool.name in skill.allowed_tools:
                    scripts.add(tool.name)
        return scripts

    async def execute(self, params: LoadSkillParams) -> ToolResult:
        entries = self.catalog.get(params.name)
        if not entries:
            return error_result("unknown_skill", f"Unknown Skill: {params.name}.")
        entry = self._resolve(entries[0])
        if entry.skill is None:
            return error_result("invalid_skill", entry.diagnostic)
        if reason := entry.model_error:
            return error_result("skill_denied", f"Cannot load {params.name} ({reason}).")
        if self._inline_only and entry.skill.mode == "fork":
            return error_result("skill_denied", f"Subagents cannot fork Skill '{params.name}'.")
        return SkillLoaded(
            "success", f"Loaded Skill: {params.name}.", activation=ActivateSkill(entry, params.arguments),
        )
