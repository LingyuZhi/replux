"""Read a UTF-8 text file as numbered lines."""

import codecs
from collections.abc import Callable
import os
from pathlib import Path
import shlex
import stat
from typing import BinaryIO, Self

from pydantic import Field, model_validator

from replux.tools.base import (
    FILE_OPERATION_TIMEOUT_SECONDS, OUTPUT_LIMIT_BYTES, FileOperationTimeout, Tool, ToolParams, ToolResult,
    error_result, run_file_operation,
)
from replux.tools.tail import LineTail


MAX_READ_LINES = 2000
_CHUNK_BYTES = 64 * 1024


class ReadFileParams(ToolParams):
    path: str = Field(min_length=1, description="File path; relative paths start at the Replux startup directory.")
    offset: int = Field(default=1, ge=1, description="First line to read, starting at 1.")
    limit: int = Field(default=MAX_READ_LINES, ge=1, le=MAX_READ_LINES, description="Maximum number of lines to read.")
    column: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None,
        description="Start at this character of the first selected line, counting from 1. Use limit=1 to resume a long line.",
    )
    tail_lines: int | None = Field(
        default=None, ge=1, le=MAX_READ_LINES, exclude_if=lambda value: value is None,
        description="Read the last N lines. Omit offset, limit and column when using tail_lines.",
    )

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.tail_lines is not None and self.model_fields_set & {"offset", "limit", "column"}:
            raise ValueError("tail_lines cannot be combined with offset, limit or column")
        return self


class ReadFileTool(Tool[ReadFileParams]):
    name = "read_file"
    description = (
        "Read a UTF-8 text file. Start here to inspect the relevant lines before changing an existing file. "
        "Each output line is '<line number>\\t<content>', numbered from 1. "
        "Use offset and limit to read a range and continue at the returned offset, or tail_lines to read the end. "
        "For a budget preview, read result_path if provided. Use the arguments in resume on the same path to continue. "
        "Output stops at 2000 lines or 50 KiB. For an oversized line, start with column=1 and limit=1 "
        "or use a read-only command permitted in the current mode. "
        "Binary files and other encodings are not supported."
    )
    params_model = ReadFileParams
    category = "read"
    parallel_safe = True

    def __init__(self, root: Path, *, timeout_seconds: float = FILE_OPERATION_TIMEOUT_SECONDS) -> None:
        self._root = root
        self.timeout_seconds = timeout_seconds

    async def execute(self, params: ReadFileParams) -> ToolResult:
        target = self._root / params.path
        try:
            return await run_file_operation(
                lambda checkpoint: _read(target, params, checkpoint),
                timeout_seconds=self.timeout_seconds,
            )
        except FileOperationTimeout:
            return error_result(
                "timeout", f"Reading {target} did not finish within {self.timeout_seconds:g} seconds.", path=str(target),
            )


def _read(target: Path, params: ReadFileParams, checkpoint: Callable[[], None]) -> ToolResult:
    try:
        if not stat.S_ISREG(os.stat(target).st_mode):
            return error_result("not_a_file", f"{target} is not a regular file.", path=str(target))
        with open(target, "rb") as file:
            if params.tail_lines is not None:
                return _tail(file, target, params.tail_lines, checkpoint)
            return _select(file, target, params, checkpoint)
    except UnicodeDecodeError:
        return error_result(
            "unsupported_encoding", f"{target} is not valid UTF-8 text; other encodings are not supported.",
            path=str(target),
        )
    except (FileNotFoundError, NotADirectoryError):
        return error_result("file_not_found", f"File not found: {target}.", path=str(target))
    except PermissionError:
        return error_result("permission_denied", f"Permission denied: {target}.", path=str(target))
    except OSError as error:
        return error_result("read_failed", f"Cannot read {target}: {error.strerror or 'unknown error'}.", path=str(target))


def _tail(file: BinaryIO, target: Path, limit: int, checkpoint: Callable[[], None]) -> ToolResult:
    tail = LineTail(OUTPUT_LIMIT_BYTES)
    while True:
        checkpoint()
        chunk = file.read(_CHUNK_BYTES)
        if not chunk:
            break
        if b"\0" in chunk:
            return _binary_file(target)
        tail.add(chunk)
    data = tail.finish(limit, prefer_whole_lines=True)
    if not data:
        return ToolResult("success", "The file is empty.", details={"path": str(target)})

    # Numbering also counts toward the byte limit. Fit whole rows from the end.
    lines = data.removesuffix(b"\n").split(b"\n")
    end = tail.start_line + len(lines) - 1
    shown: list[bytes] = []
    used = 0
    for index, content in enumerate(reversed(lines)):
        row = f"{end - index}\t".encode() + content
        used += len(row) + (1 if shown else 0)
        if used > OUTPUT_LIMIT_BYTES:
            if not shown:
                return _oversized_line(target, end, tail.skipped_line_bytes + len(content))
            break
        shown.append(row)
    start = end - len(shown) + 1
    details: dict[str, object] = {"path": str(target), "start_line": start, "end_line": end}
    output = b"\n".join(reversed(shown)).decode()
    if len(shown) < min(limit, end):
        details["truncated_by"] = "bytes"
        output += f"\n\n[Showing lines {start}-{end} (50 KiB limit). Earlier lines omitted.]"
    return ToolResult("success", output, details=details)


def _select(file: BinaryIO, target: Path, params: ReadFileParams, checkpoint: Callable[[], None]) -> ToolResult:
    offset, limit = params.offset, params.limit
    shown: list[str] = []
    used = 0
    number = 0
    truncated_by: str | None = None
    while True:
        column = params.column if number + 1 == offset else None
        line = _next_line(file, checkpoint, column)
        if line is None:
            break
        number += 1
        content, size, binary = line
        if binary:
            return _binary_file(target)
        if number < offset:
            continue
        if len(shown) == limit:
            truncated_by = "lines"
            break
        if column is not None:
            if not size:
                return error_result(
                    "column_out_of_range", f"Column {column} is beyond line {number} of {target}.",
                    path=str(target), line=number,
                )
            prefix = f"{number}\t"
            room = OUTPUT_LIMIT_BYTES - len(prefix)
            if size > room:
                # The byte boundary may fall inside the last character.
                page, _ = codecs.utf_8_decode(content[:room], "strict", False)
                return ToolResult("success", prefix + page, details={
                    "path": str(target), "start_line": number, "end_line": number, "column": column,
                    "truncated_by": "bytes", "resume": {"offset": number, "limit": 1, "column": column + len(page)},
                })
        fits = size <= OUTPUT_LIMIT_BYTES
        if fits:
            formatted = f"{number}\t{content.decode('utf-8')}"
            cost = len(formatted.encode()) + (1 if shown else 0)
            fits = used + cost <= OUTPUT_LIMIT_BYTES
        if not fits:
            if not shown:
                return _oversized_line(target, number, size)
            truncated_by = "bytes"
            break
        shown.append(formatted)
        used += cost
    if not shown:
        if number == 0:
            return ToolResult("success", "The file is empty.", details={"path": str(target)})
        return error_result(
            "offset_out_of_range", f"offset {offset} is beyond the end of {target} ({number} lines).",
            path=str(target), total_lines=number,
        )
    end = offset + len(shown) - 1
    details: dict[str, object] = {"path": str(target), "start_line": offset, "end_line": end}
    if params.column is not None:
        details["column"] = params.column
    output = "\n".join(shown)
    if truncated_by is not None:
        details |= {"next_offset": end + 1, "truncated_by": truncated_by}
        limit_note = " (50 KiB limit)" if truncated_by == "bytes" else ""
        output += f"\n\n[Showing lines {offset}-{end}{limit_note}. Use offset={end + 1} to continue.]"
    return ToolResult("success", output, details=details)


def resume_read(result: ToolResult, preview: str) -> dict[str, int] | None:
    """Continue within a selected page, before the tool's next_offset."""
    start, end = result.details["start_line"], result.details["end_line"]
    assert isinstance(start, int) and isinstance(end, int)
    if len(preview) < len(result.output.partition("\n")[0]):
        column = result.details.get("column", 1)
        assert isinstance(column, int)
        count = len(preview) - len(f"{start}\t")
        if count <= 0:
            return None
        return {"offset": start, "limit": 1, "column": column + count}
    offset = start + preview.count("\n") + 1
    if offset <= end:
        return {"offset": offset, "limit": end - offset + 1}
    return None


def _binary_file(target: Path) -> ToolResult:
    return error_result(
        "binary_file", f"{target} looks like a binary file; only UTF-8 text is supported.", path=str(target),
    )


def _oversized_line(target: Path, number: int, size: int) -> ToolResult:
    command = f"sed -n '{number}p' {shlex.quote(str(target))} | head -c {OUTPUT_LIMIT_BYTES}"
    return ToolResult(
        "success",
        f"Line {number} is {size} bytes and does not fit in the 50 KiB read limit. "
        f"Use offset={number}, column=1 and limit=1 to page through it, or run: {command}",
        details={"path": str(target), "line": number, "line_bytes": size, "truncated_by": "bytes"},
    )


def _next_line(
    file: BinaryIO, checkpoint: Callable[[], None], column: int | None,
) -> tuple[bytes, int, bool] | None:
    """Count the selected suffix, retaining at most one page, even on a long log line."""
    skip = (column or 1) - 1
    decoder = codecs.getincrementaldecoder("utf-8")() if skip else None
    request = OUTPUT_LIMIT_BYTES + 1
    checkpoint()
    piece = file.readline(request)
    if not piece:
        return None
    content = b""
    size = 0
    while True:
        if b"\0" in piece:
            return b"", 0, True
        done = piece.endswith(b"\n") or len(piece) < request
        piece = piece.removesuffix(b"\n")
        if decoder is not None:
            text = decoder.decode(piece, final=done)
            piece = text[skip:].encode()
            skip = max(0, skip - len(text))
        if size < OUTPUT_LIMIT_BYTES:
            content += piece[:OUTPUT_LIMIT_BYTES - size]
        size += len(piece)
        if done:
            return content, size, False
        checkpoint()
        request = _CHUNK_BYTES
        piece = file.readline(request)
