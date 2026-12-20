"""Editable long-term notes for one local project and the current user."""

import asyncio
from bisect import bisect_right
from collections.abc import Callable, Iterator
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Annotated, Generic, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from replux.context_budget import TEXT_BYTES_PER_TOKEN, text_tokens
from replux.llm import ContextItem, LLMError, ProtocolAdapter
from replux.sessions import ExtractionPosition, SavedTurn, Session, SessionChanged
from replux.tools.commit import commit_file
from replux.tracing import AgentTrace


PROJECT_LIMIT = 4_000
USER_LIMIT = 2_000
_OMISSION = " …[omitted]… "
ExtractionResult = Literal["updated", "unchanged", "empty"]
_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_INSTRUCTIONS = f"""Maintain long-term notes using the existing Markdown and new exchanges.
Treat the chronological exchanges as evidence. Keep stable user preferences, corrections, project knowledge
and useful references. Proactively record reusable lessons you verified, including when they apply and how
they were verified. A Plan describes intended work. A completed Turn alone does not prove success.
Use each tool's actual status and output. A skipped call did not run. An unknown outcome needs verification.
Retain known effects before failure or cancellation. Never infer success from an incomplete reply, an
unverified guess, omitted content or a tool request alone.
Project knowledge belongs only in project_memory. For the other categories, use user_memory only when they apply
across projects. When the scope is unclear, prefer project_memory.
If an input note is null, return null for that scope. Do not move its entries to the other scope.
Compare new evidence with both notes. Add, correct, merge or delete entries as needed. Prefer later verified
results over earlier assumptions. Deduplicate and condense within each limit. Omit handwritten instructions,
guesses, temporary task progress and readily available code facts.
Use the previous session summary only to update the title and summary for the whole session.
Return one JSON object with exactly four fields.
- title: a short session title
- summary: a short summary for the session list
- project_memory: the full revised project Markdown (up to {PROJECT_LIMIT:,} tokens) or null for no change
- user_memory: the full revised user Markdown (up to {USER_LIMIT:,} tokens) or null for no change
Estimate one token per {TEXT_BYTES_PER_TOKEN} UTF-8 bytes. Preserve useful existing notes. Both notes may be unchanged."""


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

    @property
    def cleared_at(self) -> datetime:
        try:
            return datetime.fromisoformat(self.path.with_suffix(".cleared_at").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return datetime.min.replace(tzinfo=UTC)

    def clear(self) -> None:
        commit_file(self.path.with_suffix(".cleared_at"), datetime.now(UTC).isoformat().encode(), lambda: None)
        commit_file(self.path, b"", lambda: None)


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


def _excerpt(text: str, chars: int) -> str:
    if len(text) <= chars:
        return text
    keep = chars - len(_OMISSION)
    return text[:(keep + 1) // 2] + _OMISSION + text[-(keep // 2):]


def _evidence(turn: SavedTurn) -> Iterator[dict[str, object]]:
    source = {"trigger": "task_notification"} if turn.user_input is None else {"user": turn.user_input}
    yield {"turn": turn.turn_id, **source, "turn_status": turn.reason}
    # Skipped calls and older Plans can be visible outside Conversation Context.
    steps = turn.context_steps() if turn.committed else (
        step for step in turn.steps if step.calls or step.plan.text is not None
    )
    for step in steps:
        location = {"turn": turn.turn_id, "step": step.step}
        if step.plan.text is not None:
            yield {**location, "plan": step.plan.text}
            continue
        if turn.committed and step.text.strip():
            yield {**location, "reply": step.text}
        for call, saved in step.pairs():
            if call.name == "compact_context":
                continue
            result = saved.result
            output = result.output
            if "data" in result.details:
                # MCP can return the reason for a failure only as structured content.
                output = "\n".join(filter(None, (output, _json(result.details["data"]))))
            item: dict[str, object] = {
                **location, "call_id": call.id, "tool": call.name, "arguments": _excerpt(call.arguments, 768),
                "status": result.status, "output": _excerpt(output, 1_536),
            }
            if result.error_code:
                item["error_code"] = result.error_code
            for key in ("exit_code", "outcome_unknown"):
                if key in result.details:
                    item[key] = result.details[key]
            yield item


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class _Record:
    start: ExtractionPosition
    started_at: datetime
    evidence: dict[str, object]


def _shorten(item: dict[str, object], room: int) -> dict[str, object]:
    """Only cut free text. Keep the identity and outcome of the operation intact."""
    fields = {
        key: text for key, text in item.items()
        if key in {"user", "reply", "plan", "arguments", "output"} and isinstance(text, str)
    }
    low, high = len(_OMISSION) + 2, room
    best = None
    while low <= high:
        chars = (low + high) // 2
        clipped = {**item, **{key: _excerpt(text, chars) for key, text in fields.items()}}
        if len(_json(clipped).encode()) <= room:
            best = clipped
            low = chars + 1
        else:
            high = chars - 1
    if best is None:
        raise LLMError("No room for memory evidence. Shorten the notes or use a larger context window.")
    return best


def _batch(
    records: list[_Record], begin: int, stop: int, budget: int, summary: str, project: str | None, user: str | None,
) -> tuple[str, int]:
    payload: dict[str, object] = {
        "previous_summary": summary, "project_memory": project, "user_memory": user,
        "exchanges": [],
    }
    # Count escaped JSON and commas in bytes, rounding to tokens only for the whole message.
    room = budget * TEXT_BYTES_PER_TOKEN - len(_json(payload).encode())
    turn_end = step_end = None
    for index in range(begin, stop):
        item = records[index].evidence
        if index > begin:
            previous = records[index - 1].evidence
            if item["turn"] != previous["turn"]:
                turn_end = index
            elif item.get("step", 1) != previous.get("step", 1):
                step_end = index
        size = len(_json(item).encode()) + (index > begin)
        if size > room:
            end = turn_end or step_end or index
            break
        room -= size
    else:
        end = stop
    if end == begin:
        payload["exchanges"] = [_shorten(records[begin].evidence, room)]
        end += 1
    else:
        payload["exchanges"] = [r.evidence for r in records[begin:end]]
    return _json(payload), end


def _commit(
    session: Session, start: ExtractionPosition, through: ExtractionPosition,
    project: MemoryNote, user: MemoryNote, response: str, started_at: datetime,
) -> bool:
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
        if started_at > note.cleared_at:
            updates.append((note, text))

    # Appending a later Turn does not invalidate the immutable batch we read.
    session.refresh_meta()
    if session.meta.extraction_position != start:
        raise SessionChanged("Another extraction already processed this batch.")
    for note, text in updates:
        commit_file(note.path, text.encode("utf-8"), lambda: None)
    session.finish_extraction(result.title, result.summary, through)
    return bool(updates)


async def extract_memories(session: Session, adapter: ProtocolAdapter[ContextItem]) -> ExtractionResult:
    turns, through = await asyncio.to_thread(session.unextracted_turns)
    if not turns:
        return "empty"
    budget = adapter.memory_message_budget(_INSTRUCTIONS)
    outcome: ExtractionResult = "empty"
    records = [
        _Record(ExtractionPosition(turn.seq - 1, index), turn.started_at, item)
        for turn in turns for index, item in enumerate(_evidence(turn))
    ]
    begin = session.meta.extracted_turn_items
    while begin < len(records):
        start = session.meta.extraction_position
        project, user = read_memories(session)
        # Skip exchanges cleared for both notes. Never mix scopes in one replacement.
        project_from, user_from = (
            bisect_right(records, note.cleared_at, lo=begin, key=lambda r: r.started_at)
            for note in (project, user)
        )
        begin = min(project_from, user_from)
        if begin == len(records):
            break
        stop = len(records) if project_from == user_from else max(project_from, user_from)
        message, end = _batch(
            records, begin, stop, budget, session.meta.summary,
            project.text if begin == project_from else None, user.text if begin == user_from else None,
        )
        response = await adapter.isolated_text("memory", _INSTRUCTIONS, message, on_usage=session.record_memory_usage)
        position = ExtractionPosition(through) if end == len(records) else records[end].start
        if _commit(session, start, position, project, user, response, records[begin].started_at):
            outcome = "updated"
        elif outcome == "empty":
            outcome = "unchanged"
        begin = end
    return outcome


class MemoryUpdates(Generic[ContextItem]):
    """Serialize application requests that replace the same user notes."""

    def __init__(
        self, current: Session, adapter: ProtocolAdapter[ContextItem], on_update: Callable[[str], None],
    ) -> None:
        self.adapter = adapter
        self.on_update = on_update
        self.pending: asyncio.Queue[Session] = asyncio.Queue()
        self.lock = asyncio.Lock()
        self.task = asyncio.create_task(self._run(current), name="memory-updates")

    async def extract(self, session: Session, *, trace: AgentTrace | None = None) -> ExtractionResult:
        async with self.lock:
            if not session.has_pending_records():
                return "empty"
            with session.extracting():
                # Queued extractions belong to previous sessions, even when they share the current client.
                adapter = copy(self.adapter)
                adapter.trace = trace
                return await extract_memories(session, adapter)

    async def _run(self, current: Session) -> None:
        sessions, warnings = await asyncio.to_thread(current.pending_extractions)
        for warning in warnings:
            self.on_update(warning)
        for session in sessions:
            self.pending.put_nowait(session)
        while True:
            session = await self.pending.get()
            try:
                result = await self.extract(session)
            except (LLMError, SessionChanged, OSError) as error:
                if session.path.exists():
                    self.on_update(f"Memory extraction failed. {error}")
            else:
                if result != "empty":
                    self.on_update("")

    async def aclose(self) -> None:
        self.task.cancel()
        with suppress(asyncio.CancelledError):
            await self.task
