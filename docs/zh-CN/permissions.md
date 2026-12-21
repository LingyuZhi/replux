# 权限

[Replux](../../README.zh-CN.md) · [English](../en/permissions.md)


## 审批一次操作

输入 `/permission` 查看当前权限模式。默认模式通常允许读取文件，写文件或执行命令前会询问。请核对面板显示的目标、命令和工作目录。遇到 MCP 或 Skill 工具时，按 `E` 展开参数。

| 选项 | 效果 |
| --- | --- |
| **Allow once** | 只允许本次调用。 |
| **Allow for session** | 本会话中后续匹配的调用沿用建议规则。子 Agent 的 **Allow for task** 仅在该任务内有效。 |
| **Always allow** | 将规则写入当前工作区的 `.replux/permissions.local.yaml`。 |
| **Deny** 或 Esc | 拒绝本次调用。 |

可选项取决于具体操作。对于 MCP 和 Skill 工具，会话或永久授权可能覆盖该工具的**所有参数组合**。

## 选择模式

会话中使用 `/permission strict`，或在启动时指定 `replux --permission-mode strict`。

| 模式 | 在 Work Mode 下的行为 |
| --- | --- |
| `strict` | 读取和已有允许规则的操作也要询问。只能单次允许或拒绝。 |
| `default` | 允许读取。写入和执行操作没有匹配规则时询问。 |
| `acceptEdits` | 还允许编辑和写入文件。执行命令仍需要规则或审批。 |
| `auto` | 还会用模型评估没有命中规则的 `run_command`。模型要求确认或无法返回有效决定时，交给你审批。 |
| `bypassPermissions` | 跳过常规确认，包括命中 `ask` 的操作。明确拒绝、路径检查和危险命令检查仍生效。 |

`auto` 优先使用 `classifier_model`，省略时使用主模型。分类请求最多输出 128 个 token。Anthropic 分类请求省略 `thinking`。OpenAI 请求对 GPT-4.1 和 GPT-4o 系列省略推理参数，对其他模型设置 `reasoning.effort: none`。

## 保存项目规则

在 Python 项目里，下面的 `.replux/permissions.yaml` 允许一条指定的测试命令，编辑 `src/` 下的文件前询问，并拒绝 `read_file` 读取根目录的 `.env`。

```yaml
mode: default
allow:
  - "run_command(python3 -m unittest -v)"
ask:
  - "edit_file(src/**)"
deny:
  - "read_file(.env)"
```

规则可以匹配工具名，或同时匹配工具和目标。文件路径中的 `*` 只匹配一层，`**` 可以跨目录。针对 `read_file` 的规则只适用于该工具。

普通操作按以下顺序使用首个匹配的规则层。

1. 本会话或本任务的临时授权
2. 启动目录下的 `.replux/permissions.local.yaml`
3. 启动目录下的 `.replux/permissions.yaml`
4. 用户级 `~/.replux/permissions.yaml`

同一层内，`deny` 优先于 `ask`，`ask` 优先于 `allow`。默认权限模式取上述文件中最先指定的 `mode`。需要为路径检查增加目录时，使用 `allowed_paths` 列出路径。

## Plan Mode

规划时可以读取文件、执行经过检查的只读命令。支持的语法包括带引号的参数、管道、`&&`、只读重定向和环境变量展开。也可以[单独启用规划用的 MCP 工具](extensions.md)。

额外的测试或脚本可能写入文件或缓存。每次都要核对目的、目录和命令，再选 **Allow once** 或 **Deny**。`auto` 和 `bypassPermissions` 也遵守这个要求。修改源码、安装依赖和实施计划需要进入 Work Mode。
