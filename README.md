# Replux

Replux 是一个终端 AI 编程助手。支持 Anthropic Messages 和 OpenAI Responses。
一次输入可以连续探索、修改文件并验证结果，Thinking、正文和工具进展随执行过程显示。
每次启动默认新建会话。空闲时输入 `/clear` 或 `/new` 可在当前目录开始新对话，保留旧会话、附件和长期记忆。
输入 `/session` 可恢复当前工作目录的对话，查看已交付的 Plan 和工具结果。
恢复后进入 Work Mode，等待新指令。已执行的操作不会重跑。

需要 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)。

```sh
uv sync --dev
```

创建 `~/.replux/config.yaml`（目录不存在时先创建 `~/.replux/`），填写完整模型名与密钥。
`providers` 中只启用一项，其余配置整块注释。`name` 是便于识别的名称；
`protocol` 选择 `anthropic`（Messages）或 `openai`（Responses）：

```yaml
providers:
  - name: anthropic-official
    protocol: anthropic
    base_url: https://api.anthropic.com
    api_key: your-api-key
    model: claude-opus-5-5
    # models: [claude-haiku-4-5-20251001]
    classifier_model: claude-haiku-4-5-20251001
    context_window: 128000
    thinking: auto

  # - name: openai-official
  #   protocol: openai
  #   base_url: https://api.openai.com/v1
  #   api_key: your-openai-api-key
  #   model: your-full-openai-model-id
  #   thinking: auto
```

保存配置后启动：

```sh
uv run replux
```

空闲时输入 `/model`，用方向键选择模型，按 `Enter` 确认。也可输入 `/model <id>` 直接切换。
新模型从下一轮接着当前对话。切换只影响本次运行，`/new` 和 `/session` 沿用选择，重启后使用配置中的 `model`。
Skill 指定模型时优先使用该模型。底栏和 `/status` 显示当前使用的模型与配置的推理强度。

在同一供应商下用可选的 `models` 列表添加常用 ID。使用[百炼按量计费的 Anthropic 兼容接口](https://help.aliyun.com/zh/model-studio/anthropic-api-messages)时，
Replux 提供一组常用候选。列表不检查账号权限。列表外的 ID 也能直接输入，首次请求时由服务端校验。
切换沿用当前接口、密钥、推理强度和上下文窗口。

`thinking` 可选 `auto`、`low`、`medium`、`high`、`xhigh` 或 `max`。
`auto`（也可省略）沿用服务端默认行为；其他值只设置推理强度，不指定 token 预算。
不同模型支持的档位与默认值可能不同。模型拒绝配置时会报错，不自动更换档位或重试。
思考模式和可见摘要遵循服务端默认设置；配置强度不保证返回可展示的思考内容。

底部的 `Context ~48k / 128k` 显示预计输入量和上下文窗口，缓存命中的内容也占用窗口。
空闲时估算包含普通草稿，运行时显示当前 Step 的用量。占用达到 80% 时显示高占用警告。
可在当前供应商配置中设置正整数 `context_window`，单位为 token，默认值为 `128000`。
此设置不改变普通对话的单次输出上限。上下文摘要和记忆提取默认预留窗口的五分之一用于输出。

在应用内新建或切换会话时，Replux 会在后台提取旧会话的新增交流。退出无需等待。
下次启动时，Replux 会用当前配置的模型补做各项目未完成的提取，项目笔记仍写回原项目。
自动和手动提取共用进度，按批保存。没有新增交流时不会请求模型。
提取默认使用 `model`，可在同一供应商下设置 `memory_model` 指定其他模型。
两个模型共用 `context_window`，窗口大小不同时请填较小值。费用以服务端报告为准。

输入 `/memory` 可查看两级笔记和当前会话的提取用量与费用，选择 `Extract memories now` 可立即整理新增交流。
打开笔记，选择 `Clear memory` 并确认后，该笔记只从此后的交流中积累。用户笔记跨项目共享。
清空会保留会话记录。新建或恢复会话时才会重新加载笔记。

在 `Work Mode` 的 `auto` 权限模式中，Replux 会评估未命中权限规则的 `run_command`。
可在供应商配置中设置 `classifier_model` 选择同一服务商的轻量模型，省略时使用 `model`。
分类请求最多输出 128 个 token。Anthropic 请求省略 `thinking`，需要无推理分类时请选择默认关闭推理的模型。
OpenAI 的 GPT-4.1 和 GPT-4o 系列使用无推理请求，其他模型使用 `reasoning.effort: none`。
模型要求确认、请求失败或返回无效决策时，Replux 会在执行前询问用户。

界面记录中的用户输入使用灰色背景和 `›` 标记。多行输入与 Reply 的续行保持正文对齐；
Reply 首行使用明亮圆点，空 Reply 不占显示空间。Reply 随生成过程排版为 Markdown，
支持标题、强调、列表、代码高亮、引用和表格；工具前后的 Reply 各自排版。
用户输入、Thinking 和工具详情保留原有显示方式。
长代码行和宽表格在各自区域内横向滚动，溢出时显示细滚动条。
用 `Tab` / `Shift+Tab` 进入或离开溢出区域，按 `Left` / `Right` 横向阅读；未溢出区域不增加焦点停留。

API 返回非空白的可展示思考内容后，在本轮输入下方显示一行默认折叠的 `+ Thinking`。
点击 `+` 展开、点击 `-` 收起；用 `Tab` 移动焦点后，也可按 `Enter` 切换。
展开后继续显示新增内容，各轮独立保留展开状态。正常、失败或取消的轮次实际结束后，
标题改为 `Thoughts`。显示操作不改变请求、上下文或草稿；没有可展示内容时不出现控件。

在 Plan Mode 和 Work Mode 中，Replux 可一次询问 1～3 个问题。有草稿时按 `Tab` 进入面板。
每题选项从 1 开始编号。用数字键或 `↑` / `↓` 选中答案，按 `Tab` 补充备注，或选 `Other…` 后按 `Enter` 自由作答。
在选项上按 `←` 返回上一题。按 `Enter` 进入下一题，最后一题一次提交全部答案。
`Esc` 跳过整组问题并继续，`Ctrl+C` 取消当前 Turn。回答不会授予执行权限。问答和备注保存在会话中。

收到完整计划后，在 `Implement this plan?` 中选择在原会话实施，或带着完整计划在新会话实施。
两种方式都沿用当前权限模式。新会话会清除临时授权，旧会话可用 `/session` 恢复。
有草稿时按 `Tab` 进入审阅面板。按 `Esc` 继续讨论，用最新计划上的 `Implement plan` 重新打开面板。
各版计划均可用 `Copy plan` 复制 Markdown 原文。

常规工具调用独立显示动作、目标和一行结果摘要，默认折叠。点击标题，或用 `Tab` 聚焦后按
`Enter`，可查看工具名、原始参数、状态、可用耗时及完整受限结果，再次操作可收起。
工具标题的圆点和动作词使用柔和橙色；运行中的圆点缓慢呼吸，工具实际结束后立即停止。
摘要只使用真实返回的统计；`Truncated` 表示结果有截断，详情保留日志路径和副作用说明。
详情不会读取日志或再次执行工具。`Failed`、`Cancelled` 和 `Skipped` 分别表示失败、取消和未执行；
后续 Reply 正常完成也不会覆盖工具失败。
会话记录、命令日志和 MCP 附件保存在 `~/.replux/projects/` 下，退出或切换会话后仍可查阅。
在 `/session` 中选中会话，按 `Tab` 打开操作菜单，选择 `Delete` 并确认后，记录和附件会一起删除。

使用另一项配置时，先注释当前项，再取消另一项的注释。OpenAI 请求使用 `store: false`。

也可以指定另一份配置，或通过 Python 模块启动：

```sh
uv run replux --config /path/to/config.yaml
uv run python -m replux --config /path/to/config.yaml
```

每次启动仅读取一份配置，修改后需重启。`api_key` 按字面读取；
`base_url` 直接交给 SDK，兼容端点需填写其要求的根地址。
普通对话中，Anthropic 的单次输出上限为 `128000` tokens，包含思考与正文。
模型必须支持此值。OpenAI 的普通对话沿用服务端输出默认值。
网络 I/O 等待采用 SDK 默认值：连接为 5 秒，其余为 600 秒，不是整轮生成的总时限。
请求自动重试已关闭。旧版平铺配置仍可读取。

在底部输入问题，按 `Enter` 发送，按 `Ctrl+J` 换行。可粘贴中文多行内容，保留换行与缩进；纯空白不会发送。
输入 `/` 预览命令，提交 `/help` 查看用法和快捷键，提交 `/status` 查看模型、模式、权限、上下文、会话和工作区状态。
运行中也可以打开这两个面板。按 `Esc` 返回。查询不请求模型，也不写入会话。
默认使用 `Work Mode`。空闲时输入 `/plan` 探索项目、澄清需求和验证方案，输入 `/work` 切回执行模式。
规划时，额外检查和测试需逐次确认，即使使用 `auto` 或 `bypassPermissions`。核对命令、目录和目的后，选择 `Allow once` 或 `Deny`。
测试和脚本可能写入缓存或其他文件。修改源码、安装依赖和实施计划仍需 `Work Mode`。
单独切换保留对话上下文和权限，不请求模型，也不批准计划。
用 `/plan 规划接口改动` 或 `/work 实施已审阅的计划` 可在切换后立即提交任务。
运行或清理期间，模式命令保留在输入框中，空闲后可重新提交。
用 `/compact [focus]` 或 `/compress [focus]` 压缩较早的对话，可指定保留重点。
压缩保留界面记录，不占用决策 Step。每个 Turn 可排队一次，Turn 取消或失败时丢弃排队请求。
Plan 可先澄清需求，再交付 Markdown 计划供审阅。交付后仍保持 Plan Mode。
Plan 中 Bash 支持受检查的引号参数、`&&`、管道、只读重定向和环境变量展开，详见 [Plan Mode](PLAN_MODE.md)。
输入区随内容增高，最多显示 8 行。上下各留一行空白，终端不足 18 行时收起留白。
底栏显示模型、推理强度、启动目录、模式、权限和上下文用量，宽度不足 128 列时分两行显示。
运行时，输入区上方显示当前动作、耗时和取消提示。
`Working…` 表示等待具体活动，`Thinking…` 表示收到思考内容，`Writing reply…` 表示生成正文；
工具运行时显示 `Reading…`、`Writing…`、`Editing…`、`Finding…`、`Searching…` 或 `Running…` 及目标。
工具呼吸时底部动画继续运行，直至 Turn 或取消清理实际结束。
每轮实际结束后留下灰色耗时记录：`Finished in`、`Stopped after`、`Cancelled after` 或 `Failed after`。
`Finished` 表示 Turn 流程完成，工具失败仍单独保留。
每个主 Turn 和每个委派任务默认各有 100 个 Step，父子独立计数。权限分类和上下文摘要请求不占用此预算。
最后一步返回纯文本时正常完成。若仍有工具调用，Replux 执行该批工具并保留结果，随后停止。
点击 Reply 中的 http(s) 链接可打开默认浏览器；本地路径仅显示，不提供文件跳转。
停留在底部时跟随新内容；向上滚动查看旧记录时，Markdown 重排会保留正在阅读的内容位置，回到底部后恢复跟随。
可用 `Tab` 切换焦点，在对话区用 `PageUp` / `PageDown` 翻页、`End` 回到底部。
生成回复或执行一般工具时，按 `Esc` 或 `Ctrl+C` 取消当前 Turn。
等待前台子任务时，按 `Esc` 将它移到后台。等待已有后台任务时，按 `Esc` 只结束等待。
`Ctrl+C` 取消当前 Turn 及其创建的任务。按 `Ctrl+T` 查看或停止单个任务。
后台报告到达时，Replux 在下一次决策前读取结果。主 Agent 空闲时会自动继续原请求，仍按当前权限审批。
自动 Turn 可以等待已有任务，不能再委派。取消任务或恢复会话不会触发自动 Turn。
打开菜单或面板时，`Esc` 优先关闭菜单、跳过问题、拒绝本次操作或收起计划。空闲时按 `Esc` 不退出。
清理期间持续显示 `Cancelling…`，实际清理结束后可再次发送。
空闲时可用 `/exit`、`/quit` 或 `Ctrl+C` 退出。生成期间可以编辑下一条草稿，但不能重复发送。
清理期间也可编辑草稿；重复取消不会跳过清理。
取消、失败或截断的轮次会保留在界面并标记。未开始执行工具时，问题和半截回复不进入后续上下文，
需要重新提交完整问题。已经开始执行工具时，保留原始调用及已知结果，不承诺回滚已发生的副作用；
最终 Reply 仍仅在完整成功后进入后续上下文。
认证、限流、网络或 API 错误会显示在当前轮次，保留草稿并恢复输入，不自动重试。
启动配置错误和程序缺陷仍会报错退出。

## 自定义 Agent

在项目的 `.replux/agents/` 下为每个角色创建一个 Markdown 文件。例如 `audit.md` 可以这样写。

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

启动后可以要求 Replux 将任务委派给 `audit`。同名角色从启动目录向上查到仓库根，较近者优先，
随后查找 `~/.replux/agents/`、内置角色和插件。可在配置文件顶层设置 `plugin_roots: [./plugins/team]`。
相对路径以配置文件所在目录为准，按列表顺序读取各插件的 `agents/`。同名定义出错时，修正后新建会话即可重新加载。

`model` 默认继承父级当前模型，也可填写同一供应商的模型 ID。`maxSteps` 可设为任意正整数。
`permissionMode` 默认是 `inherit`。设为 `readOnly` 可强制只读，`Explore` 和 `Plan` 始终只读。
省略 `tools` 时继承允许的工具，`tools: []` 禁用所有工具。`disallowedTools` 中的禁止项优先。

## 开发检查

```sh
uv run python -m pytest -q
uv run mypy
```
