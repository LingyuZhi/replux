"""Limit one Tool Batch before it enters the Conversation Context."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
import json
from pathlib import Path

from replux.context_budget import message_tokens
from replux.llm import ContextItem, ProtocolAdapter, ToolCall
from replux.tasks import TaskReport
from replux.tools import ToolImage, ToolResult
from replux.tools.base import IMAGE_INPUT_DISABLED
from replux.tools.read_file import resume_read
from replux.tools.session import SessionDirectory


def _image_paths(result: ToolResult) -> list[str]:
    return [str(part.path) for part in result.content if isinstance(part, ToolImage)]


def _save(call: ToolCall, result: ToolResult, session: SessionDirectory, *, image_input: bool) -> ToolResult:
    details = dict(result.details)
    if isinstance(result, TaskReport):
        facts = {
            report.task_id: [*report.operations, *([report.failure] if report.failure else [])]
            for report in result.reports if report.operations or report.failure
        }
        if facts:
            details["operation_facts"] = facts
    if result.log is not None:
        details["log_path"] = result.log.path
        output = result.output[result.log.preview_start:].removesuffix("\n")
        return replace(result, output=output, details=details)
    text = result.output
    if result.has_images:
        details["image_paths"] = _image_paths(result)
        if image_input:
            details["omitted"] = "images not sent due to the tool result budget"
        else:
            details["image_notice"] = IMAGE_INPUT_DISABLED
        text = "\n".join(part for part in result.content if isinstance(part, str))
    path = details.get("path")
    if call.name.startswith("mcp__") and path:
        return replace(result, output=text, details=details, content=())
    if call.name == "read_file" and result.status == "success" and isinstance(path, str):
        source = Path(path).resolve()
        if any(source.is_relative_to(root.resolve()) for root in session.read_only_paths):
            return result

    if "data" in details:
        data = json.dumps(details.pop("data"), ensure_ascii=False, indent=2)
        text = f"{text}\n{data}" if text else data
    if text:
        key = "path" if call.name.startswith("mcp__") else "result_path"
        details[key] = str(session.save_result(text.encode(), ".txt"))
    return replace(result, output=text, details=details, content=())


def _excerpt(text: str, tokens: int, *, tail: bool) -> str:
    """Prefer whole lines and count escaping in the model's JSON string."""
    if not tokens:
        return ""
    low, high = 0, min(len(text), tokens * 3)
    while low < high:
        end = (low + high + 1) // 2
        piece = text[-end:] if tail else text[:end]
        if len(json.dumps(piece, ensure_ascii=False).encode()) - 2 <= tokens * 3:
            low = end
        else:
            high = end - 1
    if low == len(text):
        return text
    if tail:
        cut = len(text) - low
        newline = text.find("\n", cut - 1)
        return text[newline + 1:] if newline >= 0 else text[cut:]
    newline = text.rfind("\n", 0, low + 1)
    return text[:newline] if newline > 0 else text[:low]


def _preview(call: ToolCall, result: ToolResult, tokens: int) -> ToolResult:
    text = result.output
    output = _excerpt(text, tokens, tail=result.log is not None)
    if output == text:
        return result
    details = dict(result.details)
    resume = None
    if call.name == "read_file" and "result_path" not in details and "start_line" in details:
        details.pop("resume", None)
        resume = resume_read(result, output)
        if resume:
            details["resume"] = resume
    if not output:
        omitted = "all text"
    elif result.log is not None:
        cut = len(text) - len(output)
        start = details.get("start_line", 1)
        assert isinstance(start, int)
        lines = text.count("\n", 0, cut)
        omitted = f"lines {start}-{start + lines - 1}" if text[cut - 1] == "\n" else f"characters 1-{cut}"
    elif resume and "column" in resume:
        omitted = f"line {resume['offset']} from column {resume['column']}"
    elif resume:
        omitted = f"lines {resume['offset']}-{details['end_line']}"
    elif text[len(output)] == "\n":
        first = output.count("\n") + 2
        last = text.count("\n") + 1
        omitted = f"lines {first}-{last}"
    else:
        omitted = f"characters {len(output) + 1}-{len(text)}"
    images = "images and " if "omitted" in details else ""
    details["omitted"] = f"{images}{omitted} due to the tool result budget"
    return replace(result, output=output, details=details)


def _blocks(items: list[ContextItem]) -> Sequence[object]:
    """The tool_result blocks or function_call_output items in a native batch."""
    first = items[0]
    if isinstance(first, dict) and first.get("role") == "user":
        content = first["content"]
        assert isinstance(content, list)
        return content
    return items


def result_index_entries(
    selected: Sequence[tuple[ToolCall, ToolResult]], *, turn_id: int, step: int,
) -> Iterator[dict[str, object]]:
    """Describe saved files in call order, excluding arguments, output and ordinary project paths."""
    for position, (call, result) in enumerate(selected, 1):
        details = result.details
        if result.log is not None:
            # The command preview can be shorter than the log even without a capture limit.
            files: dict[str, object] = {"log_path": result.log.path, "exit_code": details["exit_code"]}
            if "log_contents" in details:
                files["log_contents"] = details["log_contents"]
        elif "result_path" in details:
            keys = ("result_path", "start_line", "end_line", "column", "truncated_by")
            files = {key: details[key] for key in keys if key in details}
        elif call.name.startswith("mcp__"):
            files = {key: details[key] for key in ("path", "original_path", "image_paths") if key in details}
            if result.has_images:
                files["image_paths"] = _image_paths(result)
            if not files:
                continue
        else:
            continue
        entry: dict[str, object] = {
            "turn": turn_id, "step": step, "call": position, "call_id": call.id,
            "tool": call.name, "status": result.status, **files,
        }
        if result.error_code:
            entry["error_code"] = result.error_code
        yield entry


def budget_tool_results(
    adapter: ProtocolAdapter[ContextItem], history: list[ContextItem], paired: Sequence[tuple[ToolCall, ToolResult]],
    session: SessionDirectory, window: int,
) -> list[tuple[ToolCall, ToolResult]]:
    single = min(window // 16, 8000)
    batch = min(window // 8, 16_000)
    target = min(single // 8, 1000)
    selected = list(paired)

    def measure() -> list[int]:
        native = adapter.tool_results(selected)
        if any(result.has_images for _, result in selected):
            adapter.trim_images(native, history=history)
        return [message_tokens(block) for block in _blocks(native)]

    # Anthropic shares one user message across all blocks. OpenAI has no outer message.
    framing = sum(message_tokens(item) for item in adapter.tool_results(()))
    sizes = measure()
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
            if cost <= limit or not preview.output:
                break
            tokens = max(0, min(tokens, cost) - (cost - limit))
        selected[index] = call, preview
        total += cost - sizes[index]
        sizes[index] = cost

    # Stable order handles all oversized results first, then the largest remaining ones.
    def order(index: int) -> tuple[int, int]:
        return sizes[index], -index

    remaining = sorted(range(len(paired)), key=order)
    while remaining:
        index = remaining.pop()
        if sizes[index] <= single and total <= batch:
            break
        saved[index] = _save(*paired[index], session, image_input=adapter.image_input)
        show(index, single)
        if paired[index][1].has_images and adapter.image_input:
            # Removing an image can bring an earlier image back into the request.
            sizes = measure()
            total = framing + sum(sizes)
            remaining.sort(key=order)

    # Paths and execution facts remain mandatory even if no preview fits.
    for index in saved:
        if total <= batch:
            break
        show(index, sizes[index] - (total - batch))
    return selected
