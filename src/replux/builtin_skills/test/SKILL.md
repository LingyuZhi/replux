---
name: test
description: Run requested or change-relevant tests and report commands, results, failures, and unverified scope.
---

# Test

Run the relevant test suite, verify the actual command output, and report confirmed results without unrequested edits.

## 1. Select the Test Scope

1. **User specified a scope first**: If the user named test files, test cases, filters, commands, or targets (in the arguments or request), run that requested scope first.
2. **Otherwise infer from project instructions and current changes**:
   - Check project documentation and configuration (`AGENTS.md`, `README.md`, `pyproject.toml`, `package.json`, `Makefile`, etc.) for the project's test runner and conventions.
   - Inspect current changes (`git status --short`, `git diff --name-only`, `git diff --cached --name-only`) to choose the tests that exercise the modified code, or run the project's default test suite when no narrower subset applies.
   - If no test runner or test suite can be identified, report that clearly instead of guessing.

## 2. Keep Pure Test Requests Read-Only to Source and Environment

- When the user only asks to run tests, do not edit source files, do not add or modify tests, and do not install or sync dependencies.
- Only modify code, write tests, or install dependencies when the user explicitly requests those actions and the active mode permits them.

## 3. Respect Mode and Permission Rules

- In Plan Mode, follow existing verification approval and write restrictions:
  - Use read tools and checked read-only commands for discovery.
  - Submit one literal supported verification command with a clear `purpose` for one-time user approval (no chaining, pipes, or redirections).
  - Never attempt file writes, edits, dependency installs, or unsupported shell commands.
- If a test command is denied by the user, permissions, or Plan Mode, do not work around it; report what did not run.

## 4. Execute and Inspect Results

- Run the selected test command(s) via `run_command`.
- If output is truncated and you need details to confirm counts or failures, inspect `log_path` with `read_file`.
- When tests fail, examine the observed failure output (and read relevant test or source files without modifying them) to identify the concrete failure cause.

## 5. Report Confirmed Results

Report strictly what was observed from actual execution:

- **Commands run**: exact command(s) executed.
- **Confirmed results**: verified pass, fail, error, and skip counts or outcomes from actual output. Never claim a test passed unless you observed it pass.
- **Failures**: failing test names and concrete failure reasons.
- **Unverified scope**: tests, suites, or checks that were not run, skipped, truncated without inspection, blocked by missing dependencies, or denied by permissions or mode restrictions.
