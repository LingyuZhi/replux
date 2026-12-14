"""Append-only Conversation records and the small overview used by the session menu."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import shutil
from typing import Any
from urllib.parse import quote
from uuid import UUID, uuid4

from pydantic import BaseModel

from replux.events import TurnReason
from replux.llm import AgentMode, ToolCall
from replux.tools import ToolResult
from replux.tools.base import CommandLog
from replux.tools.session import projects_directory


class SessionChanged(RuntimeError):
    """The open Conversation no longer matches the archive on disk."""


@dataclass
class SessionMeta:
    id: str
    project: str
    cwd: str
    protocol: str
    model: str
    created_at: str
    last_active_at: str
    title: str = "Untitled session"
    manual_title: bool = False
    summary: str = ""
    message_count: int = 0
    last_seq: int = 0
    last_extracted_seq: int = 0
    pinned_plan_turn: int | None = None

    @classmethod
    def load(cls, directory: Path) -> "SessionMeta":
        return cls(**json.loads((directory / "meta.json").read_text(encoding="utf-8")))


@dataclass
class SavedResult:
    result: ToolResult
    duration_seconds: float | None
    preview: ToolResult | None = None

    @property
    def display(self) -> ToolResult:
        """Expose saved file locations alongside the tool's original bounded output."""
        if self.preview is None:
            return self.result
        paths = {key: value for key, value in self.preview.details.items() if key in {"result_path", "path"}}
        return replace(self.result, details={**self.result.details, **paths})


@dataclass
class SavedStep:
    step: int
    text: str
    thinking: str
    native: list[Any]
    feedback: str
    calls: list[ToolCall]
    results: dict[str, SavedResult] = field(default_factory=dict)

    def pairs(self) -> Iterator[tuple[ToolCall, SavedResult]]:
        """Replay in call order, independent of the order in which reads finished."""
        for call in self.calls:
            yield call, self.results[call.id]


@dataclass
class SavedTurn:
    turn_id: int
    user_input: str
    mode: AgentMode
    steps: list[SavedStep]
    reason: TurnReason
    duration_seconds: float
    error: str
    committed: bool

    @property
    def reply(self) -> str:
        return self.steps[-1].text if self.steps and not self.steps[-1].calls else ""

    @property
    def thinking(self) -> str:
        return self.steps[-1].thinking if self.steps else ""


def _native_block(block: BaseModel) -> dict[str, Any]:
    return block.model_dump(exclude_unset=True)


def _project_directory(project: Path) -> Path:
    # Split the escaped absolute path into bounded, reversible directory names.
    key = quote(str(project), safe="")
    root = projects_directory()
    return root.joinpath(*(f"p-{key[i:i + 240]}" for i in range(0, len(key), 240)))


@dataclass
class Session:
    path: Path
    meta: SessionMeta
    resume_gap: str | None = None
    _seq: int = 0

    @classmethod
    def start(
        cls, cwd: Path, project: Path, protocol: str, model: str, session_id: str | None,
    ) -> "Session":
        root = _project_directory(project) / "sessions"
        if session_id is not None:
            path = root / UUID(session_id).hex
            meta = SessionMeta.load(path)
            if meta.cwd != str(cwd) or meta.protocol != protocol:
                raise ValueError("Cannot resume this session with the current directory and protocol.")
            gap = datetime.now(UTC) - datetime.fromisoformat(meta.last_active_at)
            if gap > timedelta(days=1):
                return cls(path, meta, f"{gap.days} days" if gap.days > 1 else f"{int(gap.total_seconds() // 3600)} hours")
            return cls(path, meta)

        now = datetime.now(UTC).isoformat()
        session_id = uuid4().hex
        meta = SessionMeta(session_id, str(project), str(cwd), protocol, model, now, now)
        path = root / session_id
        path.mkdir(parents=True)
        (path / "messages.jsonl").touch()
        session = cls(path, meta)
        session._save_meta()
        return session

    def _save_meta(self) -> None:
        pending = self.path / "meta.tmp"
        pending.write_text(json.dumps(asdict(self.meta), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(self.path / "meta.json")

    def list_sessions(self) -> list["Session"]:
        """Read only overviews, keeping the active Session for edits to its title."""
        sessions = []
        for path in self.path.parent.glob("*/meta.json"):
            meta = SessionMeta.load(path.parent)
            if path.parent == self.path:
                self.meta = meta
                sessions.append(self)
            elif meta.cwd == self.meta.cwd:
                sessions.append(Session(path.parent, meta))
        return sorted(sessions, key=lambda session: session.meta.last_active_at, reverse=True)

    def rename(self, title: str) -> None:
        self.meta = SessionMeta.load(self.path)
        self.meta.title = title
        self.meta.manual_title = True
        self._save_meta()

    def delete(self) -> None:
        shutil.rmtree(self.path)

    def release_plan(self) -> None:
        self.check_current()
        self.meta.pinned_plan_turn = None
        self._save_meta()

    def check_current(self) -> None:
        """Do not append from an older window using stale Turn and sequence numbers."""
        try:
            self.meta = SessionMeta.load(self.path)
        except FileNotFoundError:
            raise SessionChanged("Session deleted. Use /session to start a new conversation.") from None
        if self.meta.last_seq != self._seq:
            raise SessionChanged("Session changed elsewhere. Use /session to resume the latest conversation.")

    def _append(self, turn_id: int, step: int, **fields: object) -> None:
        self._seq += 1
        ts = datetime.now(UTC).isoformat()
        record = {"seq": self._seq, "ts": ts, "turn_id": turn_id, "step": step, **fields}
        with (self.path / "messages.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=_native_block, ensure_ascii=False) + "\n")
        self.meta.last_active_at = ts
        self.meta.last_seq = self._seq
        if fields["type"] == "message":
            self.meta.message_count += 1
        self._save_meta()

    def accept(self, turn_id: int, text: str, mode: AgentMode, model: str) -> None:
        if not self.meta.message_count and not self.meta.manual_title:
            self.meta.title = next((line.strip() for line in text.splitlines() if line.strip()), self.meta.title)
        self.meta.model = model
        self._append(turn_id, 1, type="message", role="user", content=text, mode=mode)

    def reply(
        self, turn_id: int, step: int, text: str, thinking: str, native: tuple[Any, ...] = (), feedback: str = "",
        calls: tuple[ToolCall, ...] = (),
    ) -> None:
        self._append(
            turn_id, step, type="message", role="assistant", content=text, thinking=thinking, native=native,
            feedback=feedback, calls=[asdict(call) for call in calls],
        )

    def tool_result(
        self, turn_id: int, step: int, call_id: str, result: ToolResult, duration_seconds: float | None,
    ) -> None:
        self._append(
            turn_id, step, type="message", role="tool_result", tool_use_id=call_id, content=result.output,
            status=result.status, error_code=result.error_code, details=result.details, duration_seconds=duration_seconds,
            log=asdict(result.log) if result.log is not None else None,
        )

    def tool_previews(self, turn_id: int, step: int, previews: dict[str, ToolResult]) -> None:
        """Only the completed batch determines which results need a smaller model preview."""
        if previews:
            self._append(turn_id, step, type="tool_previews", previews={
                key: {"output": result.output, "details": result.details} for key, result in previews.items()
            })

    def finish(
        self, turn_id: int, step: int, reason: TurnReason, duration: float, error: str, *, committed: bool,
    ) -> None:
        self._append(
            turn_id, step, type="turn_end", reason=reason, duration_seconds=duration, error=error, committed=committed,
        )

    def read_turns(self) -> list[SavedTurn]:
        turns = []
        user: dict[str, Any]
        steps: list[SavedStep]
        with (self.path / "messages.jsonl").open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                if record["type"] == "turn_end":
                    self._seq = record["seq"]
                    turns.append(SavedTurn(
                        record["turn_id"], user["content"], user["mode"], steps,
                        record["reason"], record["duration_seconds"], record["error"],
                        record.get("committed", record["reason"] == "completed" and not record.get("has_tools")),
                    ))
                elif record["type"] == "tool_previews":
                    for call_id, preview in record["previews"].items():
                        saved = steps[-1].results[call_id]
                        saved.preview = replace(saved.result, **preview)
                elif record["role"] == "user":
                    user = record
                    steps = []
                elif record["role"] == "assistant":
                    steps.append(SavedStep(
                        record["step"], record["content"], record["thinking"], record["native"], record["feedback"],
                        [ToolCall(**call) for call in record.get("calls", [])],
                    ))
                elif record["role"] == "tool_result":
                    log = CommandLog(**record["log"]) if record["log"] is not None else None
                    steps[-1].results[record["tool_use_id"]] = SavedResult(
                        ToolResult(record["status"], record["content"], record["error_code"], record["details"], log=log),
                        record["duration_seconds"],
                    )
        return turns
