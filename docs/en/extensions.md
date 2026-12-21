# Extensions

[Replux](../../README.md) · [简体中文](../zh-CN/extensions.md)


## Save a procedure as a skill

Create `.replux/skills/check-output/SKILL.md` in your project. The name in the header must match the directory name.

```markdown
---
name: check-output
description: Check CLI output for backward compatibility.
---
Compare the default output with existing tests and examples.
Report any changed columns, quoting or exit codes. Do not edit files.
```

Run `/skill reload` and type `/check-output`. Use `/skill list` to see available skills and `/skill info check-output` to inspect this one.

Project skills take precedence over user and built-in skills. Put personal skills in `~/.replux/skills/`. Both locations accept a directory with `SKILL.md` or a single Markdown file named after the skill. Replux also reads skill directories under `.agents/skills/` and `~/.agents/skills/`.

A skill normally runs inline for one turn. Use `scope: session` to keep an inline skill active across turns, then `/skill off <name>` to deactivate it. Set `mode: fork` to run a skill in a separate context and return the result to the caller. The built-in `/review` skill always uses a read-only fork.

## Define a subagent

Use a role when you want to delegate a task with a specific tool set. Save the following as `.replux/agents/audit.md`.

```markdown
---
name: audit
description: Check callers of a changed interface.
permissionMode: readOnly
maxSteps: 20
tools: [read_file, find_files, search_content]
---
List affected callers and cite the file and line for each finding.
```

Start a new session and ask Replux to delegate a caller search to `audit`. Press Ctrl+T to inspect the task.

| Field | Behavior |
| --- | --- |
| `model` | Inherits the parent model, or selects another model ID at the same provider. |
| `maxSteps` | Positive step limit for this task. The default is 100. |
| `permissionMode` | Defaults to `inherit`. Use `readOnly` to enforce read-only access. Explore and Plan are always read-only. |
| `tools` | Omit to inherit available tools. An empty list disables all tools. |
| `disallowedTools` | Removes the listed tools even if they also appear in `tools`. |

Replux searches from the startup directory up to the repository root for `.replux/agents/`. It then checks `~/.replux/agents/`, built-in roles and plugins. The first definition wins. If it has an error, fix it and start a new session.

To load roles from plugins, set `plugin_roots: [./plugins/team]` at the top level of `config.yaml`. Relative paths start at the configuration file's directory. Replux checks each plugin's `agents/` directory in list order.

## Connect an MCP server

Add `mcp_servers` alongside `providers` in [your configuration](configuration.md). Replace the example URL and tool name with those from your server.

```yaml
mcp_servers:
  docs:
    url: https://example.com/mcp
    enabled_tools: [search]
    plan_tools: [search]
```

Specify either an HTTP `url` or a local `command` with optional `args`. For a server that requires bearer authentication, use `bearer_token_env` to name the environment variable containing the token.

`enabled_tools` limits the tools available from this server. `plan_tools` selects which of those may also be used in Plan Mode. Both lists use the original tool names, even when `tool_aliases` renames them for the model.

Restart after editing the configuration. Check `/mcp` for server status and `/mcp tools docs` for the example server's tools. Use `/mcp reconnect docs` to reconnect. See [permissions](permissions.md) before granting access for a whole session.
