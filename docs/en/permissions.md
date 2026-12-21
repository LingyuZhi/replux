# Permissions

[Replux](../../README.md) · [简体中文](../zh-CN/permissions.md)


## Review an operation

Type `/permission` to see the current mode. In the default mode, Replux generally reads files without a prompt and asks before writing files or running commands. Inspect the target, command and working directory where shown. For MCP and skill tools, press `E` to expand the arguments.

| Choice | Effect |
| --- | --- |
| **Allow once** | Permit this call. |
| **Allow for session** | Apply the suggested rule to later matching calls in this session. For a subagent, **Allow for task** lasts for that task. |
| **Always allow** | Save the rule in `.replux/permissions.local.yaml` for this workspace. |
| **Deny** or Esc | Reject this call. |

The available choices depend on the operation. For MCP and skill tools, a session or permanent grant can cover **all arguments** of the tool.

## Choose a mode

Use `/permission strict` during a session or `replux --permission-mode strict` at startup.

| Mode | Behavior in Work Mode |
| --- | --- |
| `strict` | Ask even for reads and previously allowed operations. Only one-time approval or denial is available. |
| `default` | Allow reads. Ask for writes and execution unless a rule applies. |
| `acceptEdits` | Also allow file edits and writes. Commands still require a rule or approval. |
| `auto` | Also assess unmatched `run_command` calls with a model. Ask when the model requests confirmation or cannot give a valid decision. |
| `bypassPermissions` | Skip routine confirmation, including matching `ask` rules. Explicit denials, path checks and dangerous command checks still apply. |

In `auto`, the classifier uses `classifier_model` if configured, otherwise the main model. The output budget is 128 tokens. Replux omits `thinking` on Anthropic classification calls. For OpenAI it omits reasoning for GPT-4.1 and GPT-4o model IDs and requests `reasoning.effort: none` for others.

## Save project rules

For a Python project, the following `.replux/permissions.yaml` allows one exact test command, requests confirmation for edits under `src/`, and denies `read_file` on the root `.env`.

```yaml
mode: default
allow:
  - "run_command(python3 -m unittest -v)"
ask:
  - "edit_file(src/**)"
deny:
  - "read_file(.env)"
```

Rules match a tool name or a tool and target. For file paths, `*` stays in one directory and `**` can span directories. A rule for `read_file` applies only to that tool.

For ordinary operations, Replux uses the first matching layer, in this order.

1. Grants for the current session or task
2. `.replux/permissions.local.yaml` in the startup directory
3. `.replux/permissions.yaml` in the startup directory
4. `~/.replux/permissions.yaml` for the user

Within a layer, `deny` takes precedence over `ask`, then `allow`. The default mode comes from the first file that sets `mode` in the same order. Use `allowed_paths` to list additional directories for path checks.

## Plan Mode

Replux can inspect files and use checked read-only commands, including supported quoted arguments, pipelines, `&&`, read-only redirection and environment variable expansion. You can [enable specific MCP tools](extensions.md) for planning.

An extra test or script may write files or caches. Review its purpose, directory and command each time, then choose **Allow once** or **Deny**. This applies even in `auto` and `bypassPermissions`. Source edits, dependency installation and plan implementation require Work Mode.
