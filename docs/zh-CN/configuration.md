# 配置

[Replux](../../README.zh-CN.md) · [English](../en/configuration.md)


## 选择服务商

Replux 每次启动读取一份配置，默认路径是 `~/.replux/config.yaml`。如果为不同服务商分别保存了文件，用 `replux --config /path/to/config.yaml` 选择。修改文件后重启生效。

[快速开始](../../README.zh-CN.md#快速开始)提供两种协议的最小配置。下面的示例给选择菜单增加了一个模型。使用前请替换密钥和两个模型 ID。

```yaml
providers:
  - name: openai
    protocol: openai
    base_url: https://api.openai.com/v1
    api_key: "your-api-key"
    model: "your-model-id"
    models: ["another-model-id"]
    thinking: auto
    context_window: 128000
```

- `providers` 中只能启用一项。在同一文件切换服务商时，先注释当前项的整个配置块，再启用另一项。
- `name` 是本地名称。`protocol` 选择 `anthropic`（Messages）或 `openai`（Responses）。`base_url` 要包含服务端要求的路径前缀。`api_key` 按字面读取。
- 普通对话的 Anthropic 请求会设置 `max_tokens: 128000`，思考和回复共用这个上限。端点和模型都要能接受这个值。OpenAI 请求使用服务端默认输出上限，并设置 `store: false`。
- 旧版平铺配置仍可读取。新文件建议使用 `providers`。

## 切换模型或推理强度

空闲时输入 `/model`，用方向键选择模型，按 Enter 后选择推理强度，再按 Enter 一并确认。只调整强度时，在第一步按 Enter 保留当前模型。任一步按 Esc 都会取消整次选择。

| 命令 | 用途 |
| --- | --- |
| `/model <id>` | 切换模型，保留当前强度。 |
| `/model <id> <effort>` | 同时修改两项，下一轮生效。 |
| `/status` | 查看模型、请求的推理强度和上下文用量。 |

切换后保留当前对话、端点、密钥和上下文窗口。`/new` 和 `/session` 沿用选择，重启后使用文件配置。Skill 可以指定自己的模型。

菜单列出配置中的 `model` 和可选的 `models`。使用[百炼按量计费的 Anthropic 兼容接口](https://help.aliyun.com/zh/model-studio/anthropic-api-messages)时，Replux 还会列出常用候选。也可以直接输入列表外的完整 ID。账号能否使用该模型由服务端在首次请求时判断。

`thinking` 可选 `auto`、`low`、`medium`、`high`、`xhigh` 或 `max`。省略或设为 `auto` 时使用服务端默认行为。其他值只请求推理强度，不设置 token 预算，也不保证返回可展示的思考内容。如果服务端拒绝该档位，请改用模型支持的值。

## 设置上下文窗口

`context_window` 填正整数，单位为 token，默认 `128000`。它用于估算用量、生成摘要和提取记忆。普通对话的输出上限保持不变。

底栏显示预计用量，例如 `Context ~64k / 256k (25%)`。缓存命中的输入也占用窗口。空闲时计入普通草稿，运行时显示当前步骤的用量。终端宽度达到 80 列时显示百分比，占用达到 80% 时显示警告。

另有两个可选的模型 ID，沿用当前服务商和密钥。

| 字段 | 用途 |
| --- | --- |
| `memory_model` | 提取[记忆](sessions-and-memory.md)。若与主模型的窗口不同，`context_window` 填两者中较小的值。 |
| `classifier_model` | 在 [auto 权限模式](permissions.md)下判断命令。适合使用能给出简短决定的轻量模型。 |

两者默认使用主模型。上下文摘要和记忆提取通常预留窗口的五分之一用于输出。

## 请求失败

认证、限流、网络或 API 错误会显示在对话中。Replux 保留草稿，等待你决定是否重试。连接超时为 5 秒，其他网络等待默认各为 600 秒。这些限制分别适用于每次等待，整轮对话可以更长。

启动失败时，检查文件路径、YAML、必填字段以及 `PATH` 中的 `bash` 和 `rg`。
