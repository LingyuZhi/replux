"""Append-only Conversation records and the small overview used by the session menu."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import shutil
from typing import Any, TYPE_CHECKING
from urllib.parse import quote
from uuid import UUID, uuid4

from pydantic import BaseModel

from replux.events import TurnReason

if TYPE_CHECKING:
    from replux.llm import AgentMode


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

    @classmethod
    def load(cls, directory: Path) -> "SessionMeta":
        return cls(**json.loads((directory / "meta.json").read_text(encoding="utf-8")))


@dataclass
class SavedTurn:
    turn_id: int
    user_input: str
    mode: "AgentMode"
    reply: str
    thinking: str
    native: list[Any]
    feedback: str
    reason: TurnReason
    duration_seconds: float
    error: str
    has_tools: bool


def _native_block(block: BaseModel) -> dict[str, Any]:
    return block.model_dump(exclude_unset=True)


def _project_directory(project: Path) -> Path:
    # Split the escaped absolute path into bounded, reversible directory names.
    key = quote(str(project), safe="")
    root = Path.home() / ".replux" / "projects"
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

    def accept(self, turn_id: int, text: str, mode: "AgentMode", model: str) -> None:
        if not self.meta.message_count and not self.meta.manual_title:
            self.meta.title = next((line.strip() for line in text.splitlines() if line.strip()), self.meta.title)
        self.meta.model = model
        self._append(turn_id, 1, type="message", role="user", content=text, mode=mode)

    def reply(
        self, turn_id: int, step: int, text: str, thinking: str, native: tuple[Any, ...] = (), feedback: str = "",
    ) -> None:
        self._append(
            turn_id, step, type="message", role="assistant", content=text, thinking=thinking, native=native,
            feedback=feedback,
        )

    def finish(
        self, turn_id: int, step: int, reason: TurnReason, duration: float, error: str, *, has_tools: bool,
    ) -> None:
        self._append(
            turn_id, step, type="turn_end", reason=reason, duration_seconds=duration, error=error, has_tools=has_tools,
        )

    def read_turns(self) -> list[SavedTurn]:
        turns = []
        user: dict[str, Any]
        reply: dict[str, Any]
        with (self.path / "messages.jsonl").open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                if record["type"] == "turn_end":
                    self._seq = record["seq"]
                    turns.append(SavedTurn(
                        record["turn_id"], user["content"], user["mode"], reply.get("content", ""),
                        reply.get("thinking", ""), reply.get("native", []), reply.get("feedback", ""),
                        record["reason"], record["duration_seconds"], record["error"], record["has_tools"],
                    ))
                elif record["role"] == "user":
                    user = record
                    reply = {}
                elif record["role"] == "assistant":
                    reply = record
        return turns
