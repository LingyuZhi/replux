# Sessions and memory

[Replux](../../README.md) · [简体中文](../zh-CN/sessions-and-memory.md)


## Pick up where you left off

Each launch starts a new session. While idle, use `/new` or `/clear` to start another conversation in the same directory. Both keep earlier sessions, attachments and long-term notes.

Open `/session` to browse this directory's history. Select a session with ↑ / ↓ and press Enter to open it. Press Tab for **Rename**, **Show file path** or **Delete**. Confirming deletion removes the session and its attachments together.

- **Resume** restores the conversation, including delivered plans and tool results. Replux starts in Work Mode and waits for your next request. It keeps the model and effort selected for this run.
- **View history** opens a read-only transcript when the session used another protocol. Restart with a [configuration](configuration.md) for the original protocol to resume it.

Session records, command logs and MCP attachments live under `~/.replux/projects/`. Switching or closing a conversation stops its unfinished tasks. Reopening it restores the recorded results without restarting workers or replaying commands. A saved plan remains available to read or copy. Its previous approval does not carry over.

## Manage a long conversation

Use `/compact` or `/compress` to summarize older context. Add a focus to keep important details, for example `/compact Keep the agreed CSV schema and failing tests`. The visible transcript stays intact. One compaction can be queued per turn. Cancellation or failure discards the queued request.

After an interruption, check the tool entries. If no tool started, submit the full question again. Once a tool has started, the model keeps the known calls and outcomes, and file changes can remain on disk. Incomplete replies stay visible in the transcript but are left out of later model context.

## Reuse decisions across conversations

Open `/memory` to inspect project notes, user notes and the current session's extraction usage and cost. Project notes stay with that project. User notes follow you across projects.

- **Extract memories now** processes new exchanges on demand.
- **Clear memory** resets the selected note after confirmation. Future extraction starts with subsequent exchanges. Clearing notes keeps the conversation history.
- Start or resume a session to load updated notes into context.

When you start or switch sessions in the app, Replux processes new exchanges from the previous session in the background. You can exit without waiting. On the next launch it can finish pending extraction across projects using the **currently configured provider and model**. Project notes are written back to their original projects.

Manual and automatic extraction share progress and save each batch. There is no model request when nothing is new. Extraction uses the main model or the configured `memory_model` and can incur charges. The provider reports the actual cost.
