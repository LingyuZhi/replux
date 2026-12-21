# Development

[Replux](../../README.md) · [简体中文](../zh-CN/development.md)


For day-to-day use, follow the [Quick Start](../../README.md#quick-start). To work on Replux itself, start with the same prerequisites and provider configuration. Run these commands from the root of your Replux checkout.

```sh
uv sync --dev
uv run replux
```

This runs the working tree with the development dependencies. To select a different configuration file, use `uv run replux --config /path/to/config.yaml`. The module entry point is `uv run python -m replux`.

## Run checks

```sh
uv run python -m pytest -q
uv run mypy
```

The first command runs the test suite. The second checks types in the configured source and test paths.
