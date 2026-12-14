"""Editable long-term notes for one local project and the current user."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from replux.context_budget import text_tokens
from replux.llm import LLMError
from replux.plan import parse_plan
from replux.sessions import Session, SessionChanged
from replux.tools.commit import commit_file


PROJECT_LIMIT = 4_000
USER_LIMIT = 2_000
ExtractionResult = Literal["updated", "unchanged", "empty"]
_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_INSTRUCTIONS = f"""Maintain long-term notes using the existing Markdown and new exchanges.
Treat exchanges as evidence. Keep stable user preferences, corrections, project knowledge and useful references.
Project knowledge belongs only in project_memory. For the other categories, use user_memory only when they apply
across projects. When the scope is unclear, prefer project_memory. Keep verified conclusions and their conditions.
Correct outdated notes and merge duplicates. Omit guesses, temporary task progress and readily available code facts.
Use the previous session summary only to update the title and summary for the whole session.
Return one JSON object with exactly four fields.
- title: a short session title
- summary: a short summary for the session list
- project_memory: the full revised project Markdown (up to {PROJECT_LIMIT:,} tokens) or null for no change
- user_memory: the full revised user Markdown (up to {USER_LIMIT:,} tokens) or null for no change
Estimate one token per three UTF-8 bytes. Preserve useful existing notes. Both notes may be unchanged."""


class _Extraction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    title: _NonBlank
    summary: _NonBlank
    project_memory: str | None
    user_memory: str | None


@dataclass(frozen=True)
class MemoryNote:
    name: str
    path: Path
    limit: int
    text: str

    @property
    def tokens(self) -> int:
        return text_tokens(self.text)


def read_memories(session: Session) -> tuple[MemoryNote, MemoryNote]:
    def read(name: str, directory: Path, limit: int) -> MemoryNote:
        path = directory / "memories.md"
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            text = ""
        return MemoryNote(name, path, limit, text)

    return (
        read("Project memory", session.project_directory, PROJECT_LIMIT),
        read("User memory", Path.home() / ".replux", USER_LIMIT),
    )


async def extract_memories(session: Session, request: Callable[[str, str], Awaitable[str]]) -> ExtractionResult:
    start = session.meta.last_extracted_seq
    turns, through = session.unextracted_turns()
    if not turns:
        return "empty"
    exchanges = []
    for turn in turns:
        replies = []
        for step in turn.context_steps():
            if not step.calls and turn.mode == "plan" and parse_plan(step.text).text is not None:
                continue
            if step.text.strip():
                replies.append(step.text)
        exchanges.append({"user": turn.user_input, "replies": replies})

    project, user = read_memories(session)
    message = json.dumps({
        "previous_summary": session.meta.summary,
        "project_memory": project.text,
        "user_memory": user.text,
        "exchanges": exchanges,
    }, ensure_ascii=False)
    response = await request(_INSTRUCTIONS, message)
    try:
        result = _Extraction.model_validate_json(response)
    except ValidationError:
        raise LLMError("Invalid memory JSON or fields.") from None
    updates = []
    for note, text in ((project, result.project_memory), (user, result.user_memory)):
        if text is None:
            continue
        if text_tokens(text) > note.limit:
            raise LLMError(f"{note.name} exceeds {note.limit:,} tokens.")
        updates.append((note, text))

    session.check_current()
    if session.meta.last_extracted_seq != start:
        raise SessionChanged("Another extraction already processed this batch.")
    for note, text in updates:
        commit_file(note.path, text.encode("utf-8"), lambda: None)
    session.finish_extraction(result.title, result.summary, through)
    return "updated" if updates else "unchanged"
