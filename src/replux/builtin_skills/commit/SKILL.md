---
name: commit
description: Create a Git commit from staged or specified changes with a diff-based message, without pushing.
---

# Commit

Create a local Git commit with an explicit scope and a message grounded in the actual diff.

## 1. Inspect Repository State

- Run `git status --short --untracked-files=all` to check staged, unstaged, and untracked changes.
- If the directory is not a Git repository or there are no changes to commit, say so clearly and stop.
- In Plan Mode, creating commits is not permitted. Explain that committing requires Work Mode and stop without claiming success.

## 2. Determine Commit Scope

Follow these rules strictly:

1. **User specified files or scope** (in the command arguments or request):
   - Process only the specified files or changes. Do not include unrelated staged, unstaged, or untracked changes.
   - Verify each requested path exists or has changes. If a path is missing or unchanged, report it instead of guessing.
   - When unrelated files are already staged in the index, keep them staged: mark any specified untracked files with `git add -N -- <untracked-paths>`, then commit only the specified files with `git commit --only -m ... -- <specified-paths>`.
   - When no unrelated files are staged, stage only the specified paths (`git add -- <specified-paths>`) and commit, or for tracked files commit directly with `git commit --only -m ... -- <specified-paths>`.
   - Leave all other staged, unstaged, and untracked changes intact and traceable.
2. **No scope specified, and staged changes already exist**:
   - Commit only the already-staged changes (`git commit` without staging additional files).
   - Leave unstaged edits and untracked files untouched.
3. **No scope specified, no staged changes, and candidate unstaged or untracked changes exist**:
   - Do not stage or commit yet.
   - Present the candidate modified and untracked files and ask the user to choose the commit scope with `request_user_input` (called alone in its Step).
   - Wait for an explicit scope before staging or committing. If the user skips or declines, stop without committing.
   - Remember that the user's answer selects the scope only; subsequent Git commands still obey normal permission checks.

Never run `git add -A`, `git add .`, or `git commit -a` unless the user explicitly asks to commit all changes.

## 3. Write the Commit Message from the Actual Diff

- Inspect the exact diff entering this commit before committing:
  - For staged-only commits: `git diff --cached` (and `git diff --cached --stat`).
  - For explicitly specified paths: `git diff HEAD -- <paths>` (or `git diff --cached -- <paths>` if `HEAD` does not exist yet) and read any newly created untracked specified files.
- Write a clear, concise commit message derived strictly from the actual changes being committed. Match the repository's existing commit message conventions when visible.
- Do not amend an existing commit (`--amend`), bypass hooks (`--no-verify`), or push (`git push`) unless explicitly requested.

## 4. Report the Verified Outcome

- On success, report the actual commit hash (from the `git commit` output or `git rev-parse --short HEAD`), the committed scope, and a concise summary of the changes. Confirm that nothing was pushed, and note any remaining uncommitted changes if relevant.
- On failure or permission denial, stop immediately, never invent a commit hash, and accurately state which step did not complete along with the remaining repository state.
