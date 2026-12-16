---
name: review
description: Review uncommitted changes for defects and regressions without editing files.
mode: fork
allowedTools: [read_file, find_files, search_content, run_command]
---

# Review uncommitted changes

Use the user's arguments as the review focus. Start from the current `git status`, staged changes (`git diff --cached`) and unstaged changes (`git diff`) supplied for this review. The startup snapshot may be stale.

- Read relevant untracked files and check the surrounding code, callers and tests. Use only the available read tools and checked read-only commands.
- Request skipped Git reads with `run_command` when available. For truncated output, inspect the omitted lines with `read_file` using the supplied log or result path.
- Report only concrete problems introduced by these changes, highest impact first. Give the file and line, the trigger and the impact for each finding.
- If you found no issues, say so directly. Identify any changes you could not inspect and why, including denied, truncated or failed reads. Never infer that uninspected changes are clean.
