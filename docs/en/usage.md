# Using Replux

[Replux](../../README.md) · [简体中文](../zh-CN/usage.md)


## Your first change

Start `replux` in your project. Replux opens a new conversation in Work Mode. Type `/` to preview commands. Both `/help` and `/status` work while a task runs. They open local panels without sending a model request or adding a turn. Press Esc to return.

For a CLI like the one in the [demo](../../README.md), try this sequence.

1. Enter `/plan Add CSV export to the CLI`. In Plan Mode, Replux can inspect files, run checked read-only commands and ask questions. Additional tests or scripts require [one-time approval](permissions.md).
2. Review the proposal under **Implement this plan?**. Choose **Implement in this session** to keep the discussion, or **Clear context and implement in a new session** to start with the approved plan and fresh context. The second option clears temporary grants and keeps the old session in history. Both retain the permission mode.
3. Inspect file edits and test results. Expand a tool entry for arguments, status and output. For the demo, check that a title containing a comma stays in one CSV field and that the default text output still works.
4. In a Git repository, run `/review Check CSV quoting and default output`. The built-in review skill examines uncommitted changes in a separate read-only context.

Replux stays in Plan Mode after delivering a plan. If you have a draft, press Tab to focus the review panel. **Continue planning** or Esc closes it. Use **Implement plan** on the latest plan to reopen it. **Copy plan** copies the Markdown of any delivered version. Only the latest plan can be approved.

Use `/plan` and `/work` alone to switch modes when idle. This keeps the conversation and permissions without sending a request or approving a plan. Add a task after either command to start right away. Leaving Plan Mode ends the pending review. If Replux is busy, the mode command stays in the input box for you to submit when ready.

## Answer questions

Replux can ask up to three questions at once in either mode. When you have a draft, press Tab to focus the panel. Use a number or ↑ / ↓ to select an option, Tab to add a note, or **Other…** and Enter to type an answer. Use ← on an option to revisit the previous question. Enter advances and submits all answers on the last question.

Esc skips the group. Ctrl+C cancels the turn. Your answers and notes stay in the conversation. Approving operations is a separate step.

## Delegate and monitor tasks

Ask Replux to delegate a search to **Explore**, compare approaches with **Plan**, or implement a change with **general-purpose**. Explore and Plan are read-only. A background fork can also continue from a copy of the current context.

| Action | Command or key |
| --- | --- |
| Show tasks and usage | `Ctrl+T` or `/tasks` |
| Inspect or stop one task | `/taskinfo <id>` or `/taskcancel <id>` |
| Move a foreground task to the background | `Esc` while waiting for it |
| Stop waiting for an existing background task | `Esc` leaves the task running |

A background result reaches the main agent before its next decision. If idle, it can resume the original request automatically under the current mode and permissions. This follow-up can wait for tasks but cannot delegate more. Cancellation and session restoration do not trigger a follow-up.

## Read and navigate

| Action | Keys |
| --- | --- |
| Submit or insert a newline | Enter or Ctrl+J |
| Move focus between panels and controls | Tab / Shift+Tab |
| Expand thinking or tool details | Click the heading or focus it and press Enter |
| Scroll history or return to the end | PageUp / PageDown / End in the conversation |
| Scroll a wide code block or table | Focus it with Tab, then use ← / → |
| Exit while idle | `/exit`, `/quit` or Ctrl+C |

You can paste indented text and edit the next draft while Replux works or cancels a turn. Wait until it is idle to submit. Empty messages are ignored. The input grows to eight lines and drops its padding below 18 rows. The status line wraps below 128 columns.

In the transcript, `›` marks your input and a bright dot starts each reply. Replies render Markdown as they arrive, including headings, lists, quotes, highlighted code and tables. Wide blocks get a horizontal scrollbar and a Tab stop. Scroll up to hold your place or return to the end to follow new content. HTTP and HTTPS links open in your browser. Local paths appear as text.

When the provider returns visible thinking, **Thinking** appears collapsed and changes to **Thoughts** at the end of the turn. Expand it to follow new text. Each turn remembers its own display state without changing the conversation or draft.

Tool entries show the action, target and a one-line result. The orange dot pulses while the tool runs. Expand the entry to inspect arguments, status, elapsed time when available and the recorded output. **Truncated** means some output was omitted. Look for the log path and any side effects in the details. Opening the entry neither loads the log nor repeats the operation.

## Stop work and read the result

The activity line shows elapsed time and cancellation keys. **Working…** appears while waiting, **Thinking…** while receiving thinking and **Writing reply…** while streaming the reply. Tool actions such as **Reading…** and **Editing…** include their target.

The final time label is **Finished in**, **Stopped after**, **Cancelled after** or **Failed after**. **Finished in** means the turn ended normally. Check individual tools for **Failed**, **Cancelled** or **Skipped**. A tool can fail even when the final reply succeeds.

A main turn and each delegated task have separate budgets of 100 model steps by default. Permission classification and context summaries do not count. At the limit, Replux keeps the last tool results and stops if the model requested more actions. A final text reply can finish normally on the last step.

Esc closes the active panel first. During ordinary generation or tool use, Esc or Ctrl+C cancels the turn. Ctrl+C also cancels tasks created by that turn. Wait for **Cancelling…** to clear before submitting again. See [sessions and memory](sessions-and-memory.md) for what survives cancellation.
