"""Recognize formal Markdown Plans without changing native model responses."""

from dataclasses import dataclass
import re


PLAN_MARKERS = ("<plan>", "</plan>")


@dataclass(frozen=True)
class PlanDelivery:
    text: str | None = None
    notice: str | None = None
    surrounding: tuple[str, str] = ("", "")


def parse_plan(text: str) -> PlanDelivery:
    markers = list(re.finditer(r"</?plan>", text))
    if not markers:
        return PlanDelivery()
    if [marker.group() for marker in markers] == list(PLAN_MARKERS):
        opening, closing = markers
        body = text[opening.end():closing.start()]
        if body.strip():
            # Only the line break next to each tag belongs to the delimiter.
            return PlanDelivery(
                text=re.sub(r"\A\r?\n|\r?\n\Z", "", body),
                surrounding=(text[:opening.start()], text[closing.end():]),
            )
    return PlanDelivery(notice="No formal Plan was produced. Use one complete, non-empty plan block.")
