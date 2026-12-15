"""One set of independent questions, answered together in the current Turn."""

import asyncio
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field

from replux.tools.base import BuiltinTool, ToolParams, ToolResult


NonBlank = Annotated[str, Field(pattern=r"\S")]


class QuestionOption(ToolParams):
    label: NonBlank
    description: NonBlank


class Question(ToolParams):
    question: NonBlank
    options: list[QuestionOption] = Field(
        min_length=1, description="Put the recommended option first. Briefly explain each choice and its tradeoffs.",
    )


class RequestUserInputParams(ToolParams):
    questions: list[Question] = Field(min_length=1, max_length=3)


@dataclass(frozen=True)
class Answer:
    text: str
    note: str = ""


class UserInput:
    """The pending response belongs to this call, even if a later Step reuses its ID."""

    def __init__(self, questions: list[Question]) -> None:
        self.questions = questions
        self._result: asyncio.Future[ToolResult] = asyncio.get_running_loop().create_future()

    def submit(self, answers: list[Answer]) -> None:
        if len(answers) != len(self.questions) or any(not item.text.strip() for item in answers):
            raise ValueError("Provide one answer per question.")
        rows = [
            {"question": question.question, "answer": item.text, "note": item.note}
            for question, item in zip(self.questions, answers, strict=True)
        ]
        self._result.set_result(ToolResult(
            "success", "User answers are clarification only. They do not grant permission to run tools.",
            details={"data": {"answers": rows}},
        ))

    def skip(self) -> None:
        self._result.set_result(ToolResult("skipped", "The user skipped these questions. No answers were provided."))

    async def __call__(self) -> ToolResult:
        return await self._result


class RequestUserInputTool(BuiltinTool[RequestUserInputParams]):
    name = "request_user_input"
    category = "interactive"
    description = (
        "Ask 1–3 independent questions in the user's language. Put the recommended option first and explain why. "
        "The user can add notes or give a free-form answer. Call this tool alone, once per Step. "
        "Ask dependent questions in later Steps after receiving the answers."
    )
    params_model = RequestUserInputParams

    def bind(self, params: RequestUserInputParams) -> UserInput:
        return UserInput(params.questions)
