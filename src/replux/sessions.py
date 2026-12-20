"""Append-only Conversation records and the small overview used by the session menu."""

from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
import fcntl
import json
from pathlib import Path
import shutil
from typing import Any, BinaryIO, NamedTuple
from urllib.parse import quote
from uuid import UUID, uuid4

from pydantic import BaseModel

from replux.events import RequestUsage, TaskNotification, TurnReason
from replux.llm import AgentMode, ToolCall
from replux.session_history import ExecutionGroup, Recovery, SavedCompaction, SavedTurn as SavedTurn
from replux.tasks import restore_notification
from replux.tools import ToolResult
from replux.tools.session import projects_directory


class SessionChanged(RuntimeError):
    """The open Conversation no longer matches the archive on disk."""


class ExtractionPosition(NamedTuple):
    """Last complete log prefix and evidence items already used in the following Turn."""

    seq: int
    turn_offset: int = 0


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
    log_bytes: int = 0
    last_extracted_seq: int = 0
    extracted_turn_items: int = 0
    pinned_plan_turn: int | None = None

    @property
    def extraction_position(self) -> ExtractionPosition:
        return ExtractionPosition(self.last_extracted_seq, self.extracted_turn_items)

    @classmethod
    def load(cls, directory: Path) -> "SessionMeta":
        return cls(**json.loads((directory / "meta.json").read_text(encoding="utf-8")))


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
    recovery: Recovery = field(default_factory=Recovery)
    _live_turn: BinaryIO | None = None

    @property
    def project_directory(self) -> Path:
        """Return the local data directory shared by this project's sessions."""
        return self.path.parent.parent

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

    def _save_meta(self, updated: SessionMeta | None = None) -> None:
        meta = updated or self.meta
        pending = self.path / "meta.tmp"
        pending.write_text(json.dumps(asdict(meta), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(self.path / "meta.json")
        self.meta = meta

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

    def has_pending_records(self) -> bool:
        if max(self._seq, self.recovery.last_seq) > self.meta.last_extracted_seq:
            return True
        # An interrupted append can leave a complete record ahead of the overview.
        return (self.path / "messages.jsonl").stat().st_size > self.meta.log_bytes

    @staticmethod
    def _idle_meta(directory: Path) -> SessionMeta:
        # A live writer still owns the unfinished Turn. A crash releases its lock.
        with (directory / "messages.jsonl").open("rb") as log:
            try:
                fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SessionChanged("Wait for the active Turn in the other window to finish.") from None
            return SessionMeta.load(directory)

    def pending_extractions(self) -> tuple[list["Session"], list[str]]:
        """Find older sessions across projects, including nested project keys."""
        pending = []
        warnings = []
        for path in projects_directory().glob("**/sessions/*/meta.json"):
            if path.parent == self.path:
                continue
            try:
                meta = self._idle_meta(path.parent)
                session = Session(path.parent, meta, _seq=meta.last_seq)
                if session.has_pending_records():
                    pending.append(session)
            except (FileNotFoundError, SessionChanged):
                # A session may be in use or deleted while discovery is running.
                continue
            except (OSError, ValueError, TypeError) as error:
                warnings.append(f"Skipped {path.parent.name}/meta.json. {error}")
        return sorted(pending, key=lambda session: session.meta.last_active_at), warnings

    @contextmanager
    def extracting(self) -> Iterator[None]:
        """Only one window submits a session's increment. Leave its log available for new Turns."""
        with (self.path / "memory_usage.jsonl").open("a", encoding="utf-8") as usage:
            try:
                fcntl.flock(usage, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SessionChanged("Memory extraction is already running in another window.") from None
            self.refresh_meta()
            yield

    def unextracted_turns(self) -> tuple[list[SavedTurn], int]:
        if self.recovery.interrupted:
            # Resuming a session in another window can also reveal an unfinished Turn.
            self.meta = self._idle_meta(self.path)
        # A queued Session keeps the log boundary from when the user left it.
        through = max(self._seq, self.recovery.last_seq)
        if not self.has_pending_records():
            return [], through
        recovery = Recovery()
        turns = recovery.read(
            self.path / "messages.jsonl", self.meta.protocol, through, after_seq=self.meta.last_extracted_seq,
        )
        if self.meta.last_seq > through:
            return [turn for turn in turns if turn.seq <= through], through
        return turns, max(through, recovery.last_seq)

    def finish_extraction(self, title: str, summary: str, through: ExtractionPosition) -> None:
        log_bytes = self.meta.log_bytes
        if through.seq > self.meta.last_seq:
            log_bytes = (self.path / "messages.jsonl").stat().st_size
        self._save_meta(replace(
            self.meta, title=self.meta.title if self.meta.manual_title else title, summary=summary,
            last_extracted_seq=through.seq, extracted_turn_items=through.turn_offset, log_bytes=log_bytes,
        ))

    def record_memory_usage(self, model: str, usage: RequestUsage) -> None:
        """Keep billed attempts independent of the success cursor and Turn history."""
        with (self.path / "memory_usage.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"model": model, **asdict(usage)}) + "\n")

    def memory_usage(self) -> list[RequestUsage]:
        path = self.path / "memory_usage.jsonl"
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as file:
            return [RequestUsage(**{k: v for k, v in json.loads(line).items() if k != "model"}) for line in file]

    def delete(self) -> None:
        shutil.rmtree(self.path)

    def release_plan(self) -> None:
        self.check_current()
        self.meta.pinned_plan_turn = None
        self._save_meta()

    def refresh_meta(self) -> None:
        try:
            self.meta = SessionMeta.load(self.path)
        except FileNotFoundError:
            raise SessionChanged("Session deleted. Use /session to start a new conversation.") from None

    def check_current(self) -> None:
        """Do not append from an older window using stale Turn and sequence numbers."""
        self.refresh_meta()
        if self.meta.last_seq != self._seq:
            raise SessionChanged("Session changed elsewhere. Use /session to resume the latest conversation.")

    def _append(self, turn_id: int, step: int, **fields: object) -> None:
        # Extraction may have committed a new title, summary and cursor during this Turn.
        if self._seq:
            previous = self.meta
            self.check_current()
            self.meta.model = previous.model
            if previous.pinned_plan_turn == turn_id:
                self.meta.pinned_plan_turn = turn_id
        self._seq = max(self._seq, self.recovery.last_seq) + 1
        ts = datetime.now(UTC).isoformat()
        record = {"seq": self._seq, "ts": ts, "turn_id": turn_id, "step": step, **fields}
        with (self.path / "messages.jsonl").open("a", encoding="utf-8") as file:
            if self.recovery.needs_newline:
                file.write("\n")
                self.recovery.needs_newline = False
            file.write(json.dumps(record, default=_native_block, ensure_ascii=False) + "\n")
            self.meta.log_bytes = file.tell()
        self.meta.last_active_at = ts
        self.meta.last_seq = self._seq
        if fields["type"] == "message":
            self.meta.message_count += 1
        self._save_meta()

    def accept(self, turn_id: int, text: str | None, mode: AgentMode, model: str) -> None:
        self._live_turn = (self.path / "messages.jsonl").open("rb")
        fcntl.flock(self._live_turn, fcntl.LOCK_SH)
        self.meta.model = model
        if text is None:
            self._append(turn_id, 1, type="task_turn", mode=mode)
            return
        if not self.meta.message_count and not self.meta.manual_title:
            self.meta.title = next((line.strip() for line in text.splitlines() if line.strip()), self.meta.title)
        self._append(turn_id, 1, type="message", role="user", content=text, mode=mode)

    def reply(
        self, turn_id: int, step: int, text: str, thinking: str, native: tuple[Any, ...] = (), feedback: str = "",
        calls: tuple[ToolCall, ...] = (), groups: tuple[ExecutionGroup, ...] = (), *,
        plan_drafts: dict[str, str] | None = None, fork_result: str = "", notifications: tuple[str, ...] = (),
    ) -> int:
        self._append(
            turn_id, step, type="message", role="assistant", content=text, thinking=thinking, native=native,
            feedback=feedback, calls=[asdict(call) for call in calls], groups=[asdict(group) for group in groups],
            **({"plan_drafts": plan_drafts} if plan_drafts else {}),
            **({"fork_result": fork_result} if fork_result else {}),
            **({"notifications": notifications} if notifications else {}),
        )
        return self._seq

    def compact(self, turn_id: int, step: int, summary: SavedCompaction) -> None:
        self._append(turn_id, step, type="compaction", **asdict(summary))

    def save_task_reports(self, reports: list[TaskNotification]) -> None:
        """Detached results must not advance another window's Turn sequence."""
        after = SessionMeta.load(self.path).last_seq
        with (self.path / "task_reports.jsonl").open("a", encoding="utf-8") as file:
            for report in reports:
                data = {"after": after, "content": report.message, "context": report.context}
                file.write(json.dumps(data, ensure_ascii=False) + "\n")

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
        plan: str | None = None,
    ) -> None:
        if plan is not None:
            self.meta.pinned_plan_turn = turn_id
        self._append(
            turn_id, step, type="turn_end", reason=reason, duration_seconds=duration, error=error, committed=committed,
            plan=plan,
        )
        self.release_turn()

    def release_turn(self) -> None:
        if self._live_turn is not None:
            self._live_turn.close()
            self._live_turn = None

    def read_turns(self) -> list[SavedTurn]:
        self._seq = self.meta.last_seq
        self.recovery = Recovery()
        turns = self.recovery.read(self.path / "messages.jsonl", self.meta.protocol, self.meta.last_seq)
        path = self.path / "task_reports.jsonl"
        if turns and path.exists():
            with path.open(encoding="utf-8") as file:
                for line in file:
                    data = json.loads(line)
                    after = data["after"]
                    index = bisect_right(turns, after, key=lambda turn: turn.seq)
                    turn = turns[max(0, index - 1)]
                    turn.task_reports.append((after, restore_notification(data["context"])))
        return turns
