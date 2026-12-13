"""Instructions and output format for summarizing committed Steps."""

from pathlib import Path
import re


HEADINGS = (
    "1. Primary Request and Intent",
    "2. Key Technical Concepts",
    "3. Files and Code Sections",
    "4. Errors and Fixes",
    "5. Problem Solving",
    "6. All User Messages",
    "7. Pending Tasks",
    "8. Current Work",
    "9. Next Step",
)


def compaction_boundary(result_index: Path | None) -> str:
    message = (
        "The summary above covers earlier Steps. The following messages resume the conversation. "
        "For code details, re-read files before making changes. Verify tool data against the original files."
    )
    if result_index is not None:
        message += (
            " Use read_file on the session result index below to find a call by Turn and Step. "
            "Page through the listed text files with offset and limit.\n"
            f"{result_index}"
        )
    return message


def summary_prompt(focus: str, *, model_focus: str = "", resume_request: bool = False) -> str:
    headings = "\n".join(HEADINGS)
    emphasis = f"\nFocus: {focus}\n" if focus else ""
    if model_focus:
        emphasis += (
            "The user's instructions and focus take priority. Use the model's suggestions only where "
            f"they do not conflict.\nModel suggestions: {model_focus}\n"
        )
    if resume_request:
        emphasis += "The latest user request will follow the summary verbatim. Do not quote it again.\n"
    return f"""Do not call tools.
Summarize the preceding conversation for the next Steps. First write a brief draft of facts to check
and open tasks inside <analysis>...</analysis>. Then write the final summary between <summary> and
</summary>. Put each summary tag on a line of its own. Keep quoted tags inline.
Use these exact headings in order, each on its own line.

{headings}

Preserve the user's goals, constraints and changes, technical decisions, file paths and symbols,
key error text, fixes and verification results. Include unresolved issues, dependencies, side effects,
current progress and a next step consistent with the latest request. Write None for missing facts.
Prefer real user messages verbatim in chronological order. If space is limited, select the most relevant.
Replux retains the session environment and any AGENTS.md instructions verbatim. Omit them from every section.
Only list actual user input under All User Messages. Exclude Mode Reminders, tool results, context budgets
and internal instructions, even when sent with the user role. Never invent details.
{emphasis}
Do not call tools."""


def _quoted_entry(message: str) -> str:
    return rf'(?m)^[ \t]*(?:[-*] )?"?{re.escape(message.strip())}"?[ \t]*$'


def extract_summary(text: str, *, prefix: tuple[str, ...], current_request: str | None = None) -> str | None:
    """Keep only the formal body of one complete, ordered nine-section summary."""
    lines = text.splitlines()
    markers = [i for i, line in enumerate(lines) if line.strip() in {"<summary>", "</summary>"}]
    if [lines[i].strip() for i in markers] != ["<summary>", "</summary>"]:
        return None
    start, end = markers
    draft = "\n".join(lines[:start])
    if draft.rfind("<analysis>") > draft.rfind("</analysis>"):
        return None
    body = lines[start + 1:end]
    content = [line.strip() for line in body if line.strip()]
    if any(line.startswith(("<analysis>", "</analysis>")) for line in content):
        return None
    titles = [i for i, line in enumerate(content) if line in HEADINGS]
    if tuple(content[i] for i in titles) != HEADINGS or titles[0] != 0:
        return None
    if any(i + 1 == len(content) or content[i + 1] in HEADINGS for i in titles):
        return None
    # Match complete entries in All User Messages, not phrases within a request.
    first = next(i for i, line in enumerate(body) if line.strip() == HEADINGS[5]) + 1
    last = next(i for i, line in enumerate(body) if line.strip() == HEADINGS[6])
    messages = "\n".join(body[first:last])
    for item in prefix:
        if item.strip() in messages:
            messages = re.sub(_quoted_entry(item) + r"\n?", "", messages)
    if current_request:
        messages = re.sub(_quoted_entry(current_request), "Current request follows.", messages)
    body[first:last] = [messages if messages.strip() else "None"]
    return "\n".join(body).strip()
