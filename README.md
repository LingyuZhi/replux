<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/replux-dark.svg">
    <img src="assets/brand/replux-light.svg" width="360" alt="Replux">
  </picture>
</p>

<p align="center"><strong>Plan, code, and review. All in your terminal.</strong></p>

<p align="center">English · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7350CE" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3878A8" alt="Python 3.11+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0-596376" alt="Replux 0.1.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#features">Features</a> · <a href="#documentation">Documentation</a>
</p>

Replux is a coding agent for your terminal. Talk through a plan, approve it, and watch Replux edit files and run tests. Then use `/review` to check the changes.

![Replux adds CSV export to a CLI, from plan approval to two passing tests](assets/demo.gif)

## Quick Start

### 1. Install from source

On macOS or Linux, you need Git, Python 3.11+, [uv](https://docs.astral.sh/uv/), Bash and [ripgrep](https://github.com/BurntSushi/ripgrep). Make sure `bash` and `rg` are on your `PATH`.

```sh
git clone https://github.com/LingyuZhi/replux.git
uv tool install ./replux
```

If uv reports that its executable directory is missing from `PATH`, run `uv tool update-shell` and open a new terminal.

### 2. Connect a model

Run `mkdir -p ~/.replux` and create `~/.replux/config.yaml`. Copy **one** example and replace both placeholders with your API key and a full model ID available to your account.

<details>
<summary>Anthropic Messages</summary>

```yaml
providers:
  - name: anthropic
    protocol: anthropic
    base_url: https://api.anthropic.com
    api_key: "your-api-key"
    model: "your-model-id"
```

Choose a model that accepts `max_tokens: 128000`.

</details>

<details>
<summary>OpenAI Responses</summary>

```yaml
providers:
  - name: openai
    protocol: openai
    base_url: https://api.openai.com/v1
    api_key: "your-api-key"
    model: "your-model-id"
```

Replux sends `store: false` with Responses API requests.

</details>

### 3. Open your project

```sh
cd /path/to/your/project
replux
```

Replux works in the directory where you start it. Type `/status` to check the workspace and model.

### 4. Give Replux a task

Ask Replux to explore the code before making changes.

```text
/plan Find the main entry point and propose one small test for it.
```

Read the plan, then choose **Implement in this session** or **Continue planning**. Type `/help` and press Enter to see the available commands.

## Features

### 01 · Plan before you code

Start with `/plan` to settle the scope and review the proposed edits. Stay in the conversation to implement them, or carry just the approved plan into a fresh session.

### 02 · Delegate work to subagents

Ask one agent to trace callers while another checks test coverage. Press `Esc` while waiting for a foreground task to move it into the background. Track each task with `Ctrl+T`.

### 03 · Keep context across sessions

Use `/session` to pick up a previous conversation in this directory. Use `/memory` to see which project decisions and personal preferences carry over to new conversations.

### 04 · Choose your model

Connect through Anthropic Messages or OpenAI Responses. Switch models and reasoning effort with `/model` without losing your place in the conversation.

### 05 · Stay in control of permissions

Review the target file or command before approving it. Allow a single operation, keep a session rule, or save a local rule for the project.

### 06 · Extend Replux with skills, agents, and MCP

Turn a review procedure into a slash command, define a read-only agent for code searches, or connect an MCP server to bring in tools from outside the repository.

## Documentation

| Guide | What you'll find |
| --- | --- |
| [Configuration](docs/en/configuration.md) | Providers, models, reasoning effort and context limits |
| [Usage](docs/en/usage.md) | Plans, tasks, reviews and keyboard shortcuts |
| [Sessions and memory](docs/en/sessions-and-memory.md) | History, context compaction and notes |
| [Permissions](docs/en/permissions.md) | Approval modes and project rules |
| [Extensions](docs/en/extensions.md) | Skills, custom agents and MCP servers |
| [Development](docs/en/development.md) | Source checkout, tests and type checks |

## License

[MIT](LICENSE)
