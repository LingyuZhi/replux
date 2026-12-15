"""Deliver a complete Plan for review without starting implementation."""

from dataclasses import dataclass

from pydantic import Field

from replux.tools.base import Tool, ToolParams, ToolResult


class RequestPlanApprovalParams(ToolParams):
    plan: str = Field(
        pattern=r"\S",
        description="Complete Markdown plan in the user's language with the goal, implementation steps and validation.",
    )


@dataclass(frozen=True, kw_only=True)
class PlanSubmission(ToolResult):
    """Keep the Markdown out of the acknowledgement sent back to the model."""

    plan: str


class RequestPlanApprovalTool(Tool[RequestPlanApprovalParams]):
    name = "request_plan_approval"
    category = "interactive"
    plan_only = True
    description = (
        "Deliver a complete plan for user review. Include all decisions that still apply in each revision. "
        "Call this tool alone, once per Step. Delivery ends the Turn and grants no implementation permission."
    )
    params_model = RequestPlanApprovalParams

    async def execute(self, params: RequestPlanApprovalParams) -> PlanSubmission:
        return PlanSubmission(
            "success", "Plan delivered for review. Implementation requires a user decision.", plan=params.plan,
        )
