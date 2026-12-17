"""Delegate one project fact to an independent read-only context."""

from dataclasses import dataclass

from pydantic import Field

from replux.tools.base import Tool, ToolParams, ToolResult


class InvestigateParams(ToolParams):
    question: str = Field(pattern=r"\S", description="A self-contained factual question about this project.")


@dataclass(frozen=True, kw_only=True)
class Investigation(ToolResult):
    question: str


class InvestigateTool(Tool[InvestigateParams]):
    name = "investigate"
    description = (
        "Dispatch a read-only sub-agent with a fresh context. When a Skill delegates fact-finding, "
        "call investigate before looking up those facts yourself. Include relevant paths or symbols. "
        "In interviews, start investigations first. Call request_user_input alone in a separate Step for "
        "each round. Ask independent questions while investigations run and dependent ones after results arrive."
    )
    params_model = InvestigateParams
    category = "read"
    parallel_safe = True

    async def execute(self, params: InvestigateParams) -> Investigation:
        return Investigation("success", "Investigation requested.", question=params.question)
