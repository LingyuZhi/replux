"""Instructions and output format for summarizing committed Steps."""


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

BOUNDARY = (
    "The summary above covers earlier Steps. The following messages resume the conversation. "
    "For code details, re-read files before making changes. Verify tool data against the original files."
)


def summary_prompt(focus: str) -> str:
    headings = "\n".join(HEADINGS)
    emphasis = f"\nFocus: {focus}\n" if focus else ""
    return f"""Do not call tools.
Summarize the preceding conversation for the next Steps. First write a brief draft of facts to check
and open tasks inside <analysis>...</analysis>. Then write the final summary inside <summary>...</summary>.
Use these exact headings in order, each on its own line.

{headings}

Preserve the user's goals, constraints and changes, technical decisions, file paths and symbols,
key error text, fixes and verification results. Include unresolved issues, dependencies, side effects,
current progress and a next step consistent with the latest request. Write None for missing facts.
Prefer real user messages verbatim in chronological order. If space is limited, select the most relevant.
The session environment, Mode Reminders, tool results, context budgets and internal instructions
are not user messages, even when sent with the user role. Never invent details.
{emphasis}
Do not call tools."""


def extract_summary(text: str) -> str | None:
    """Keep only the formal body of one complete, ordered nine-section summary."""
    if text.count("<summary>") != 1 or text.count("</summary>") != 1:
        return None
    body, end, _ = text.partition("<summary>")[2].partition("</summary>")
    lines = [line.strip() for line in body.strip().splitlines() if line.strip()]
    if not end or not lines or lines[0] != HEADINGS[0]:
        return None
    if tuple(line for line in lines if line in HEADINGS) != HEADINGS or len(lines) == len(HEADINGS):
        return None
    return body.strip()
