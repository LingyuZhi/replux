# Configuration

[Replux](../../README.md) · [简体中文](../zh-CN/configuration.md)


## Select a provider

Replux reads one file at startup. The default is `~/.replux/config.yaml`. To keep separate providers in separate files, use `replux --config /path/to/config.yaml`. Restart after editing the file.

The [Quick Start](../../README.md#quick-start) has minimal examples for both protocols. This example adds a second model to the picker. Replace the key and both model IDs before use.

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

- Keep exactly one entry active under `providers`. To switch providers in the same file, comment out the entire old entry and enable the other one.
- `name` is a local label. `protocol` selects `anthropic` (Messages) or `openai` (Responses). Enter the complete `base_url` your endpoint expects, including any path prefix. Replux reads `api_key` literally.
- For regular turns, Anthropic requests set `max_tokens` to `128000` for thinking and reply combined. Your endpoint and model must accept that value. OpenAI requests use the provider's default output limit and set `store: false`.
- Existing flat configurations still load. For new files, use `providers`.

## Change model or reasoning effort

When idle, type `/model`. Use the arrow keys to select a model and press Enter. Select the effort and press Enter again to confirm both choices. To change only the effort, accept the current model first. Esc cancels both selections at either step.

| Command | Effect |
| --- | --- |
| `/model <id>` | Change the model and keep the current effort. |
| `/model <id> <effort>` | Change both for the next turn. |
| `/status` | Check your model, requested effort and context budget. |

The new settings keep your conversation, endpoint, key and context window. They persist across `/new` and `/session` until restart. A skill can select its own model.

The picker includes your configured `model` and optional `models`. For [Bailian's pay-as-you-go Anthropic endpoint](https://help.aliyun.com/zh/model-studio/anthropic-api-messages), Replux adds common choices. You can also type a full ID. The provider checks access on the first request.

Effort can be `auto`, `low`, `medium`, `high`, `xhigh` or `max`. Omitting `thinking` or choosing `auto` leaves the decision to the provider. Other values request an effort level. They set no token budget and do not guarantee visible thinking. If the provider rejects a level, choose one supported by that model.

## Set the context window

Set `context_window` to a positive token count, default `128000`. This sets the budget Replux uses for estimates, summaries and memory extraction. The regular output limit stays the same.

The status line shows an estimate such as `Context ~64k / 256k (25%)`. It includes cached input, counts the draft when idle and shows the active step while running. Percentages appear at 80 columns or wider. A warning appears at 80% usage.

Two optional model IDs use the same provider and credentials.

| Field | Purpose |
| --- | --- |
| `memory_model` | Extract [memories](sessions-and-memory.md). If its window differs from the main model's, configure the smaller window. |
| `classifier_model` | Assess commands in [auto permission mode](permissions.md). Choose a lightweight model that can return a short decision. |

Both default to the main model. Summaries and memory extraction normally reserve one fifth of the context window for output.

## Request failures

Replux shows authentication, rate limit, network and API errors in the conversation. It keeps your draft and leaves retries to you. Connection timeout is 5 seconds. Other network waits default to 600 seconds each. These limits apply to individual waits within a turn.

If startup fails, check the file path, YAML, required fields and availability of `bash` and `rg` on `PATH`.
