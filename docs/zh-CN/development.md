# 开发

[Replux](../../README.zh-CN.md) · [English](../en/development.md)


日常使用参见[快速开始](../../README.zh-CN.md#快速开始)。如果要开发 Replux 本身，请先准备相同的前置工具和模型配置，在 Replux 源码根目录执行下列命令。

```sh
uv sync --dev
uv run replux
```

这样会在开发环境中运行工作区源码。用 `uv run replux --config /path/to/config.yaml` 选择其他配置文件。也可通过模块入口 `uv run python -m replux` 启动。

## 运行检查

```sh
uv run python -m pytest -q
uv run mypy
```

第一条命令运行测试套件。第二条命令检查配置指定范围内的 Python 类型。
