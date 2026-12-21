# 扩展

[Replux](../../README.zh-CN.md) · [English](../en/extensions.md)


## 把常用流程写成 Skill

在项目里创建 `.replux/skills/check-output/SKILL.md`。文件头中的名称要与目录名一致。

```markdown
---
name: check-output
description: Check CLI output for backward compatibility.
---
Compare the default output with existing tests and examples.
Report any changed columns, quoting or exit codes. Do not edit files.
```

运行 `/skill reload` 后输入 `/check-output`。用 `/skill list` 列出可用的 Skills，用 `/skill info check-output` 查看详情。

项目级 Skill 优先于用户级和内置 Skill。个人 Skill 放在 `~/.replux/skills/`。这两种位置都支持包含 `SKILL.md` 的目录，或以 Skill 名称命名的单个 Markdown 文件。Replux 也会读取 `.agents/skills/` 和 `~/.agents/skills/` 下的 Skill 目录。

Skill 默认在当前上下文内生效一轮。用 `scope: session` 让它跨轮次生效，之后可用 `/skill off <name>` 停用。设置 `mode: fork` 后，Skill 会在独立上下文中运行并向调用方返回结果。内置 `/review` 始终在只读的独立上下文中执行。

## 定义子 Agent

要把任务委派给只能使用指定工具的角色，可以把以下内容保存为 `.replux/agents/audit.md`。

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

新建会话后，让 Replux 把查找调用方的任务交给 `audit`。按 Ctrl+T 查看任务。

| 字段 | 行为 |
| --- | --- |
| `model` | 默认继承父级模型，也可指定同一服务商下的其他模型 ID。 |
| `maxSteps` | 该任务的步骤上限，填写正整数，默认 100。 |
| `permissionMode` | 默认为 `inherit`。设为 `readOnly` 可强制只读。Explore 和 Plan 始终只读。 |
| `tools` | 省略时继承可用工具。空列表禁用所有工具。 |
| `disallowedTools` | 禁用列出的工具，即使 `tools` 也列出了它们。 |

Replux 从启动目录向上查找 `.replux/agents/`，直到仓库根目录。随后依次查找 `~/.replux/agents/`、内置角色和插件。同名角色采用最先找到的定义。如果该定义有误，修正后新建会话即可。

要从插件加载角色，在 `config.yaml` 顶层设置 `plugin_roots: [./plugins/team]`。相对路径以配置文件所在目录为准。Replux 按列表顺序查找各插件的 `agents/` 目录。

## 连接 MCP 服务器

在[配置文件](configuration.md)里添加与 `providers` 同级的 `mcp_servers`。将示例网址和工具名替换为服务器实际提供的值。

```yaml
mcp_servers:
  docs:
    url: https://example.com/mcp
    enabled_tools: [search]
    plan_tools: [search]
```

HTTP 服务填写 `url`，本地进程填写 `command` 和可选的 `args`，两种方式选其一。如果服务需要 Bearer 认证，用 `bearer_token_env` 指定保存令牌的环境变量名。

`enabled_tools` 限制服务器可用的工具。`plan_tools` 指定其中哪些也能在 Plan Mode 下使用。即使用 `tool_aliases` 为模型设置了别名，这两个列表仍填写原始工具名。

修改配置后重启。用 `/mcp` 查看服务器状态，用 `/mcp tools docs` 查看示例服务器提供的工具。用 `/mcp reconnect docs` 重新连接。授予整个会话的权限前，请查看[权限指南](permissions.md)。
