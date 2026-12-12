"""Limit one Tool Batch before it enters the Conversation Context."""

from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from replux.context_budget import message_tokens
from replux.llm import ContextItem, ProtocolAdapter, ToolCall
from replux.tools import ToolImage, ToolResult
from replux.tools.session import SessionDirectory


def _save(call: ToolCall, result: ToolResult, session: SessionDirectory) -> ToolResult:
    details = dict(result.details)
    if result.log_path is not None:
        details["log_path"] = str(result.log_path)
        # The log starts with command output, without the tool's status paragraph.
        output = result.output.partition("\n\n")[2].removesuffix("\n")
        return replace(result, output=output, details=details)
    text = result.output
    if result.has_images:
        details["image_paths"] = [str(part.path) for part in result.content if isinstance(part, ToolImage)]
        details["omitted"] = "images not sent due to the tool result budget"
        text = "\n".join(part for part in result.content if isinstance(part, str))
    path = details.get("path")
    if call.name.startswith("mcp__") and path:
        return replace(result, output=text, details=details, content=())
    if call.name == "read_file" and result.status == "success" and isinstance(path, str):
        root = session.existing_path
        if root is not None and Path(path).resolve().is_relative_to(root.resolve()):
            return result

    if "data" in details:
        data = json.dumps(details.pop("data"), ensure_ascii=False, indent=2)
        text = f"{text}\n{data}" if text else data
    if text:
        key = "path" if call.name.startswith("mcp__") else "result_path"
        details[key] = str(session.save_result(text.encode(), ".txt"))
    return replace(result, output=text, details=details, content=())


def _excerpt(result: ToolResult, tokens: int) -> tuple[str, str]:
    """Prefer whole lines and count escaping in the model's JSON string."""
    if not tokens:
        return "", "all text"
    text = result.output
    tail = result.log_path is not None
    low, high = 0, min(len(text), tokens * 3)
    while low < high:
        end = (low + high + 1) // 2
        piece = text[-end:] if tail else text[:end]
        if len(json.dumps(piece, ensure_ascii=False).encode()) - 2 <= tokens * 3:
            low = end
        else:
            high = end - 1
    if low == len(text):
        return text, ""
    if tail:
        cut = len(text) - low
        if (newline := text.find("\n", cut - 1)) >= 0:
            start = result.details.get("start_line", 1)
            assert isinstance(start, int)
            end = start + text.count("\n", 0, newline)
            return text[newline + 1:], f"lines {start}-{end}"
        return text[cut:], f"characters 1-{cut}"
    if (newline := text.rfind("\n", 0, low + 1)) > 0:
        output = text[:newline]
        start = output.count("\n") + 2
        end = text.count("\n") + 1
        return output, f"lines {start}-{end}"
    return text[:low], f"characters {low + 1}-{len(text)}"


def _preview(call: ToolCall, result: ToolResult, tokens: int) -> ToolResult:
    output, omitted = _excerpt(result, tokens)
    if not omitted:
        return result
    details = dict(result.details)
    # On a session file, resume within the selected page before using the
    # tool's next_offset, which points past the entire page.
    if call.name == "read_file" and "result_path" not in details and "start_line" in details:
        start, end = details["start_line"], details["end_line"]
        assert isinstance(start, int) and isinstance(end, int)
        if len(output) < len(result.output.partition("\n")[0]):
            column = details.get("column", 1)
            assert isinstance(column, int)
            fragment = output.partition("\t")[2]
            if fragment:
                details["resume"] = {"offset": start, "limit": 1, "column": column + len(fragment)}
        else:
            offset = start + output.count("\n") + 1
            if offset <= end:
                details["resume"] = {"offset": offset, "limit": end - offset + 1}
                omitted = f"lines {offset}-{end}"
    images = "images and " if "image_paths" in details else ""
    details["omitted"] = f"{images}{omitted} due to the tool result budget"
    return replace(result, output=output, details=details)


def _blocks(items: list[ContextItem]) -> list[Any]:
    """The mutable tool_result blocks or function_call_output items in a native batch."""
    first = items[0]
    if isinstance(first, dict) and first.get("role") == "user":
        content = first["content"]
        assert isinstance(content, list)
        return content
    return items


def budget_tool_results(
    adapter: ProtocolAdapter[ContextItem], history: list[ContextItem], paired: Sequence[tuple[ToolCall, ToolResult]],
    session: SessionDirectory, window: int,
) -> list[ContextItem]:
    single = min(window // 16, 8000)
    batch = min(window // 8, 16_000)
    target = min(single // 8, 1000)
    native = adapter.tool_results(paired)
    if any(result.has_images for _, result in paired):
        adapter.trim_images([*history, *native])
    blocks = _blocks(native)
    # Anthropic shares one user message across all blocks. OpenAI has no outer message.
    framing = sum(message_tokens(item) for item in adapter.tool_results(()))
    sizes = [message_tokens(block) for block in blocks]
    total = framing + sum(sizes)
    saved: dict[int, ToolResult] = {}

    def show(index: int, limit: int) -> None:
        nonlocal total
        call, result = paired[index][0], saved[index]
        tokens = target
        while True:
            preview = _preview(call, result, tokens)
            block, = _blocks(adapter.tool_results([(call, preview)]))
            cost = message_tokens(block)
            if cost <= limit or not tokens:
                break
            tokens = max(0, tokens - (cost - limit))
        blocks[index] = block
        total += cost - sizes[index]
        sizes[index] = cost

    # Stable order handles all oversized results first, then the largest remaining ones.
    for index in sorted(range(len(paired)), key=sizes.__getitem__, reverse=True):
        if sizes[index] <= single and total <= batch:
            break
        saved[index] = _save(*paired[index], session)
        show(index, single)

    # Paths and execution facts remain mandatory even if no preview fits.
    for index in saved:
        if total <= batch:
            break
        show(index, sizes[index] - (total - batch))
    return native
