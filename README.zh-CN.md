<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/replux-dark.svg">
    <img src="assets/brand/replux-light.svg" width="360" alt="Replux">
  </picture>
</p>

<p align="center"><strong>在终端里规划、编码、审阅。</strong></p>

<p align="center"><a href="README.md">English</a> · 简体中文</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7350CE" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3878A8" alt="Python 3.11+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0-596376" alt="Replux 0.1.0"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="#功能">功能</a> · <a href="#文档">文档</a>
</p>

Replux 是一款终端 AI 编程助手。你可以先和它讨论方案，批准后让它修改文件、运行测试，再用 `/review` 审阅改动。

![在 Replux 中给命令行工具添加 CSV 导出功能，审阅计划、批准修改，两项测试通过](assets/demo.gif)

## 快速开始

### 1. 从源码安装

在 macOS 或 Linux 上，准备好 Git、Python 3.11+、[uv](https://docs.astral.sh/uv/)、Bash 和 [ripgrep](https://github.com/BurntSushi/ripgrep)。确保能从 `PATH` 找到 `bash` 和 `rg`。

```sh
git clone https://github.com/LingyuZhi/replux.git
uv tool install ./replux
```

如果 uv 提示可执行文件目录不在 `PATH` 中，运行 `uv tool update-shell`，然后重新打开终端。

### 2. 配置模型

运行 `mkdir -p ~/.replux`，创建 `~/.replux/config.yaml`。**任选一份**示例，将两个占位符换成你的 API 密钥和账号可用的完整模型 ID。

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

请选择能接受 `max_tokens: 128000` 的模型。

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

Replux 通过 Responses API 发起请求，设置 `store: false`。

</details>

### 3. 进入你的项目

```sh
cd /path/to/your/project
replux
```

Replux 使用启动时的目录作为工作区。输入 `/status` 查看当前工作区和模型。

### 4. 提交第一个任务

在刚接手的仓库里，可以先让 Replux 查找入口。

```text
/plan 找到程序的主入口，为它设计一个简单的测试。
```

读完计划后，选择 **Implement in this session** 在当前会话实施，或选择 **Continue planning** 继续讨论。输入 `/help` 并按 Enter 查看可用命令。

## 功能

### 01 · 先规划，再动手

用 `/plan` 讨论改动范围，审阅具体步骤。批准后可以在当前会话实施，也可以只把完整计划带入新会话。

### 02 · 把任务交给子 Agent

让一个子 Agent 追踪调用方，另一个检查测试覆盖情况。等待前台任务时按 `Esc` 可将它转到后台。按 `Ctrl+T` 查看各项任务的进度。

### 03 · 跨会话接续工作

用 `/session` 恢复当前目录的旧对话。用 `/memory` 查看新对话会沿用哪些项目决策和个人偏好。

### 04 · 自选模型

支持 Anthropic Messages 和 OpenAI Responses。用 `/model` 切换模型和推理强度，保留当前对话。

### 05 · 掌握操作权限

批准操作前可以核对目标文件或命令。你可以只允许本次操作，授权到会话结束，或为项目保存本地规则。

### 06 · 用 Skills、自定义 Agent 和 MCP 扩展能力

把审阅流程写成斜杠命令，定义只读的代码检索角色，或连接 MCP 服务器来使用仓库之外的工具。

## 文档

| 指南 | 内容 |
| --- | --- |
| [配置](docs/zh-CN/configuration.md) | 服务商、模型、推理强度和上下文窗口 |
| [使用指南](docs/zh-CN/usage.md) | 计划、任务、审阅和快捷键 |
| [会话与记忆](docs/zh-CN/sessions-and-memory.md) | 历史记录、上下文压缩和笔记 |
| [权限](docs/zh-CN/permissions.md) | 审批模式和项目规则 |
| [扩展](docs/zh-CN/extensions.md) | Skills、自定义 Agent 和 MCP 服务器 |
| [开发](docs/zh-CN/development.md) | 源码环境、测试和类型检查 |

## 许可证

[MIT](LICENSE)
