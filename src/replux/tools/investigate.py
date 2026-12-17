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
        "Dispatch a read-only sub-agent with a fresh context to check a project fact. "
        "Include the relevant paths or symbols. It cannot see the conversation or make decisions for the user. "
        "While these investigations run, ask independent questions with request_user_input in a separate Step. "
        "Wait for the evidence before asking dependent questions."
    )
    params_model = InvestigateParams
    category = "read"
    parallel_safe = True

    async def execute(self, params: InvestigateParams) -> Investigation:
        return Investigation("success", "Investigation requested.", question=params.question)
