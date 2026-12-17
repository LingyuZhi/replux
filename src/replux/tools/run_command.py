"""Run one short Bash command and keep its output bounded."""

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
import os
from pathlib import Path
import shutil
from typing import BinaryIO

from pydantic import Field

from replux.tools.base import (
    CommandLog, OUTPUT_LIMIT_BYTES, PreparedToolCall, READ_ONLY_SCOPES, Tool, ToolParams, ToolResult, ToolScope,
    ToolStatus, error_result,
)
from replux.tools.process import PROCESS_TERMINATION_GRACE_SECONDS, ProcessOutcome, run_process_group
from replux.tools.plan_command import PlanCommandError, checked_plan_command
from replux.tools.session import SessionDirectory
from replux.tools.tail import LineTail


COMMAND_TIMEOUT_SECONDS = 120
COMMAND_TIMEOUT_LIMIT_SECONDS = 600
COMMAND_OUTPUT_LINE_LIMIT = 2000
COMMAND_OUTPUT_BYTE_LIMIT = OUTPUT_LIMIT_BYTES
COMMAND_LOG_BYTE_LIMIT = 100 * 1024 * 1024


class RunCommandParams(ToolParams):
    command: str = Field(
        min_length=1,
        description="Bash command text. It runs once in a new non-login, non-interactive Bash process.",
    )
    cwd: str | None = Field(
        default=None, min_length=1,
        description="Working directory for this command only. Relative paths start at the Replux startup directory.",
    )
    purpose: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None,
        description="For Plan Mode verification, explain what this check will establish for the plan.",
    )
    timeout_seconds: int = Field(
        default=COMMAND_TIMEOUT_SECONDS, ge=1, le=COMMAND_TIMEOUT_LIMIT_SECONDS,
        description="Positive time limit in seconds, at most 600. The default is 120.",
    )
    tail_lines: int | None = Field(
        default=None, ge=1, le=COMMAND_OUTPUT_LINE_LIMIT, exclude_if=lambda value: value is None,
        description="Preview only the last N lines of combined output. Does not change execution or logging.",
    )


class RunCommandTool(Tool[RunCommandParams]):
    name = "run_command"
    read_only_description = (
        "Run a checked read-only Bash command. Use git status and git diff to inspect changes. "
        "Tests, scripts and writes are unavailable. Use read_file on log_path for omitted output."
    )
    description = (
        "Run a short Bash command. In Work Mode, if the user asks to run a specific command, pass it unchanged. "
        "When the user gives only a goal, prefer a dedicated tool if one fits. "
        "In Plan Mode, prefer checked read-only commands. For one-time approval of a necessary check, "
        "give its purpose and submit one literal command without redirection, pipes or chaining. "
        "Examples include python3 --version, pytest -q, python -m unittest, mypy, "
        "ruff check --no-fix --no-fix-only, npm test, "
        "make check and ./scripts/verify.sh. For Python checks with uv, use uv run --no-sync. "
        "Tests and scripts may write caches or other files. Use Work Mode for edits, installs and builds. "
        "Each call starts a new non-login, non-interactive Bash process "
        "with stdin closed, inherits the current environment, and combines stdout and stderr. "
        "cd and export in the command affect only that process. "
        "cwd defaults to the Replux startup directory; a relative cwd starts there. "
        "timeout_seconds defaults to 120 and cannot exceed 600. "
        "The preview keeps the last 2000 lines or 50 KiB, whichever is smaller. Use tail_lines for fewer lines. "
        "Use read_file on log_path for omitted output. Each command log stops at 100 MiB; "
        "reaching that limit stops the command."
    )
    params_model = RunCommandParams
    category = "execute"

    @property
    def plan_allowed(self) -> bool:
        return True

    def __init__(
        self,
        root: Path,
        session: SessionDirectory,
        *,
        bash: str | None = None,
        grace_seconds: float = PROCESS_TERMINATION_GRACE_SECONDS,
        line_limit: int = COMMAND_OUTPUT_LINE_LIMIT,
        byte_limit: int = COMMAND_OUTPUT_BYTE_LIMIT,
        log_limit: int = COMMAND_LOG_BYTE_LIMIT,
    ) -> None:
        self._root = root
        self._session = session
        self._bash = bash if bash is not None else shutil.which("bash")
        self.grace_seconds = grace_seconds
        self.line_limit = line_limit
        self.byte_limit = byte_limit
        self.log_limit = log_limit

    async def prepare_restricted(
        self, params: RunCommandParams, call: PreparedToolCall, *, scope: ToolScope,
    ) -> PreparedToolCall | ToolResult:
        environment = dict(os.environ)
        try:
            command, verification = await checked_plan_command(
                params.command, cwd=_resolve_cwd(self._root, params.cwd), env=environment,
                timeout_seconds=float(params.timeout_seconds), review=scope == "review",
            )
        except PlanCommandError as error:
            if scope in READ_ONLY_SCOPES:
                return error_result(f"{scope}_denied", f"Read-only {scope} refused this command. {error}")
            return error_result(
                "plan_mode_denied", f"Plan Mode refused this command: {error} "
                "Use another read tool, or switch with /work and submit a new task in Work Mode.",
            )
        if verification is not None and params.purpose and params.purpose.strip():
            verification = replace(verification, purpose=params.purpose.strip())
        return replace(
            call, category="read" if verification is None else "execute", plan_verification=verification,
            execute=partial(self.execute, params.model_copy(update={"command": command}), plan_mode=True, env=environment),
        )

    async def execute(
        self, params: RunCommandParams, *, plan_mode: bool = False, env: dict[str, str] | None = None,
    ) -> ToolResult:
        if not self._bash:
            return error_result(
                "bash_not_found",
                "Bash was not found. Install Bash with your system package manager "
                "and make sure the bash command is on PATH.",
            )
        cwd = _resolve_cwd(self._root, params.cwd)
        if not cwd.exists():
            return error_result("cwd_not_found", f"Working directory does not exist: {cwd}.", cwd=str(cwd))
        if not cwd.is_dir():
            return error_result(
                "cwd_not_a_directory", f"Working directory is not a directory: {cwd}.", cwd=str(cwd),
            )
        return await run_logged_process(
            # Privileged Bash ignores BASH_ENV and imported shell functions/options.
            [self._bash, *(["-p"] if plan_mode else []), "-c", params.command],
            cwd=cwd,
            session=self._session,
            timeout_seconds=float(params.timeout_seconds),
            grace_seconds=self.grace_seconds,
            line_limit=self.line_limit,
            byte_limit=self.byte_limit,
            log_limit=self.log_limit,
            tail_lines=params.tail_lines,
            env=env,
        )


async def run_logged_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    session: SessionDirectory,
    timeout_seconds: float,
    grace_seconds: float = PROCESS_TERMINATION_GRACE_SECONDS,
    line_limit: int = COMMAND_OUTPUT_LINE_LIMIT,
    byte_limit: int = COMMAND_OUTPUT_BYTE_LIMIT,
    log_limit: int = COMMAND_LOG_BYTE_LIMIT,
    tail_lines: int | None = None,
    env: dict[str, str] | None = None,
    stdin_data: bytes | None = None,
    subject: str = "Command",
) -> ToolResult:
    """Run one process group, log its merged output, and return a bounded ToolResult."""
    log_path = session.create_log()
    with log_path.open("wb", buffering=0) as log_file:
        capture = _Capture(log_file, byte_limit=byte_limit, log_limit=log_limit)
        try:
            outcome = await run_process_group(
                argv,
                cwd=cwd,
                env=env,
                stdin_data=stdin_data,
                on_output=capture.add,
                timeout_seconds=timeout_seconds,
                grace_seconds=grace_seconds,
            )
        except OSError as error:
            message = f"Cannot run the {subject.lower()}: {error.strerror or 'unknown error'}."
            return ToolResult(
                "error", message, "command_failed", {"cwd": str(cwd), "exit_code": None},
                log=CommandLog(str(log_path), len(message)),
            )
    return _result(
        outcome, capture, log_path=log_path, cwd=cwd, timeout_seconds=timeout_seconds,
        tail_lines=tail_lines, line_limit=line_limit, subject=subject,
    )


def _resolve_cwd(root: Path, cwd: str | None) -> Path:
    if cwd is None:
        return root
    selected = Path(cwd)
    if not selected.is_absolute():
        selected = root / selected
    return selected


class _Capture:
    """Append command bytes to a log and keep only a bounded tail in memory."""

    def __init__(self, log: BinaryIO, *, byte_limit: int, log_limit: int) -> None:
        self._log = log
        self.log_limit = log_limit
        self.tail = LineTail(byte_limit)
        self.logged = 0
        self.limited = False

    def add(self, chunk: bytes) -> bool:
        if self.limited:
            return False
        room = self.log_limit - self.logged
        if room <= 0:
            self.limited = True
            return False
        accepted = chunk if len(chunk) <= room else chunk[:room]
        if len(accepted) < len(chunk):
            self.limited = True
        self._log.write(accepted)
        self.logged += len(accepted)
        self.tail.add(accepted)
        return not self.limited


def _utf8_slice(data: bytes) -> bytes:
    start = 0
    while start < len(data) and (data[start] & 0xC0) == 0x80:
        start += 1
    end = len(data)
    index = end - 1
    while index >= start and (data[index] & 0xC0) == 0x80:
        index -= 1
    if index < start:
        return b""
    lead = data[index]
    if lead < 0x80:
        expected = 1
    elif lead & 0xE0 == 0xC0:
        expected = 2
    elif lead & 0xF0 == 0xE0:
        expected = 3
    elif lead & 0xF8 == 0xF0:
        expected = 4
    else:
        return data[start:index]
    if end - index < expected:
        end = index
    return data[start:end]


def _byte_text(size: int) -> str:
    if size % (1024 * 1024) == 0:
        return f"{size // (1024 * 1024)} MiB"
    if size % 1024 == 0:
        return f"{size // 1024} KiB"
    return f"{size} bytes"


def _result(
    outcome: ProcessOutcome,
    capture: _Capture,
    *,
    log_path: Path,
    cwd: Path,
    timeout_seconds: float,
    tail_lines: int | None,
    line_limit: int,
    subject: str,
) -> ToolResult:
    limited = outcome.output_limited or capture.limited
    notes: list[str] = []
    details: dict[str, object] = {"exit_code": outcome.return_code, "cwd": str(cwd)}
    status: ToolStatus
    error_code: str | None = None
    lower = subject.lower()
    timeout_text = f"{int(timeout_seconds)}" if float(timeout_seconds).is_integer() else f"{timeout_seconds:g}"
    if outcome.cancelled:
        status = "cancelled"
        notes.append(f"{subject} was cancelled and its process group was stopped.")
    elif limited:
        status = "error"
        error_code = "output_limit_exceeded"
        notes.append(f"{subject} stopped because captured output reached the {_byte_text(capture.log_limit)} log limit.")
    elif outcome.timed_out:
        status = "error"
        error_code = "timeout"
        notes.append(f"{subject} timed out after {timeout_text} seconds and its process group was stopped.")
    elif outcome.return_code != 0:
        status = "error"
        error_code = "command_failed"
        notes.append(f"{subject} failed with exit code {outcome.return_code}.")
    else:
        status = "success"
        notes.append(f"{subject} finished with exit code {outcome.return_code}.")
    if limited:
        notes.append(f"The log at {log_path} contains only the captured prefix, not the complete {lower} output.")
        details["log_path"] = str(log_path)
        details["log_contents"] = "captured prefix only"
    if status != "success":
        notes.append(f"Changes the {lower} already made were kept.")
        details["side_effects"] = "kept"
    tail = capture.tail
    if tail_lines is not None:
        line_limit = min(line_limit, tail_lines)
    preview = tail.finish(line_limit, prefer_whole_lines=tail_lines is not None)
    shown = _utf8_slice(preview).decode("utf-8", errors="replace")
    truncated = tail.cut_lines or tail.cut_bytes
    lines = shown.removesuffix("\n").count("\n") + 1 if shown else 0
    if lines and (truncated or tail_lines is not None):
        details["start_line"] = tail.start_line
        details["end_line"] = tail.start_line + lines - 1
    if truncated:
        byte_limit = _byte_text(tail.byte_limit)
        source = " of the captured prefix" if limited else ""
        if not shown:
            note = f"No complete UTF-8 characters fit in the {byte_limit} preview."
        elif tail.skipped_line_bytes:
            note = f"Shown output is the last {byte_limit}{source}. The first line shown is only the tail of a longer line."
            details["line_fragment"] = True
        else:
            kept = "line" if lines == 1 else f"{lines} lines"
            note = f"Shown output is the last {kept}{source}."
            if tail.cut_bytes:
                note += f" The output also exceeded {byte_limit}."
        if limited:
            note += f" That prefix is in {log_path}."
        else:
            note += f" The full captured output is in {log_path}."
        notes.append(note)
        details["log_path"] = str(log_path)
        if tail.cut_lines and tail.cut_bytes:
            details["truncated_by"] = "lines_and_bytes"
        elif tail.cut_lines:
            details["truncated_by"] = "lines"
        else:
            details["truncated_by"] = "bytes"
    output = " ".join(notes) if not shown else " ".join(notes) + "\n\n" + shown
    return ToolResult(status, output, error_code, details, log=CommandLog(str(log_path), len(output) - len(shown)))
