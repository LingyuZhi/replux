"""Recognize formal Markdown Plans without changing native model responses."""

from dataclasses import dataclass
import re


PLAN_MARKERS = ("<plan>", "</plan>")


@dataclass(frozen=True)
class PlanDelivery:
    text: str | None = None
    notice: str | None = None


def parse_plan(text: str) -> PlanDelivery:
    markers = list(re.finditer(r"</?plan>", text))
    if not markers:
        return PlanDelivery()
    if [marker.group() for marker in markers] == list(PLAN_MARKERS):
        body = text[markers[0].end():markers[1].start()]
        if body.strip():
            return PlanDelivery(text=body.strip("\r\n"))
    return PlanDelivery(notice="No formal Plan was produced. Use one complete, non-empty plan block.")
