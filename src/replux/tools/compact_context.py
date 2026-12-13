"""Request compaction at the next decision boundary."""

from dataclasses import dataclass

from pydantic import Field

from replux.tools.base import Tool, ToolParams, ToolResult


class CompactContextParams(ToolParams):
    focus: str = Field(min_length=1, description="Constraints, findings and next steps to preserve.")


@dataclass(frozen=True, kw_only=True)
class CompactionRequest(ToolResult):
    """Pass the validated focus to the Agent without repeating it in the model output."""

    focus: str


class CompactContextTool(Tool[CompactContextParams]):
    name = "compact_context"
    description = (
        "Request a summary of older Steps after this batch. Use the latest <context-budget> and task progress "
        "to decide when to compact, for example after finishing exploration and before implementation. "
        "Request it when you no longer need earlier details, even below the automatic threshold."
    )
    params_model = CompactContextParams
    category = "read"

    async def execute(self, params: CompactContextParams) -> ToolResult:
        return CompactionRequest("success", "Context compaction requested for the next decision.", focus=params.focus)
