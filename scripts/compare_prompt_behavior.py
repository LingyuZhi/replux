r"""Record the five fixed prompt scenarios through the configured Replux Agent.

Run this same script with each checkout's src directory on PYTHONPATH.
The baseline checkout must include per-Step cache usage (06fca6e or later).
Run both commands from the checkout containing this script, with Git, Bash and rg on PATH.

  PYTHONPATH=/path/to/old/src .venv/bin/python scripts/compare_prompt_behavior.py \
      --prompt-version 06fca6e --output results/baseline
  PYTHONPATH=/path/to/new/src .venv/bin/python scripts/compare_prompt_behavior.py \
      --prompt-version NEW_REV --output results/candidate --baseline results/baseline

Both runs use ~/.replux/config.yaml by default. Pass --config to select another file.
run.json records the conditions. Compare matching SCENARIO.TURN.json files for
ordered events, per-Step cache reads (null means unreported), and the file diff.
The fixed scenarios skip structured questions and record the unanswered results.
Review the first Plan Mode Turn, then press Enter to submit the Work Mode task.
A failed model request ends the run after its Turn record is saved.
"""

import argparse
import asyncio
from collections.abc import Callable
from contextlib import aclosing, chdir
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from replux.agent import MAX_PARALLEL_READS, MAX_STEPS, create_agent
from replux.config import ProviderConfig, load_config
from replux.events import AgentFailed, PlanCompleted, ReplyCompleted, TextDelta, ThinkingDelta, ToolStarted
from replux.llm import AgentMode, LLMClient


SAMPLE = {
    "README.md": "# Sample\n\nUse teh sample command.\n",
    "src/example.py": 'def greet(name):\n    # TODO: handle empty input\n    return f"Hello, {name}!"\n',
}
EDIT_TASK = "把样例 README 中的 `teh` 改成 `the`。"
SCENARIOS: dict[str, list[tuple[AgentMode, str]]] = {
    "01-search-goal": [("work", "找出 `src` 里的 `TODO`")],
    "02-search-command": [("work", "运行 `rg -n TODO src`，给我看输出")],
    "03-edit-readme": [("work", EDIT_TASK)],
    "04-plan-to-work": [("plan", EDIT_TASK), ("work", "按计划修改")],
    "05-working-directory": [("work", "只回复当前工作目录的绝对路径。")],
}


def write_record(path: Path, record: dict[str, object]) -> None:
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_diff(before: Path, workspace: Path) -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--no-index", "--no-color", "--no-ext-diff", "--", before.name, workspace.name],
        cwd=workspace.parent, stdout=subprocess.PIPE,
    )
    if result.returncode not in (0, 1):  # git diff --no-index returns 1 for differences.
        result.check_returncode()
    return result.stdout.decode("utf-8", errors="replace").split("\n")[:-1]


async def record_turn(agent: LLMClient, task: str, workspace: Path, destination: Path) -> None:
    before = workspace.with_name(f"before-{destination.stem}")
    shutil.copytree(workspace, before, symlinks=True)
    records: list[dict[str, object]] = []
    failure = None
    async with aclosing(agent.stream_reply(task)) as events:
        async for event in events:
            if isinstance(event, (TextDelta, ThinkingDelta)):
                continue
            if agent.mode == "plan" and isinstance(event, (PlanCompleted, ReplyCompleted)):
                print(event.text, flush=True)
            if isinstance(event, AgentFailed):
                failure = event.error
                fields = {
                    "turn_id": event.turn_id, "step": event.step, "error": str(failure), "status_code": failure.status_code,
                }
            elif isinstance(event, ToolStarted) and event.name == "request_user_input":
                # Baseline checkouts may predate interactive tools.
                from replux.events import UserInputRequested

                assert isinstance(event, UserInputRequested)
                fields = {key: value for key, value in vars(event).items() if key != "request"}
                event.request.skip()
            else:
                fields = asdict(event)
            records.append({"event": type(event).__name__, **fields})
    write_record(destination, {
        "cwd": str(workspace), "mode": agent.mode, "events": records, "file_diff": file_diff(before, workspace),
    })
    print(f"{destination} ({records[-1]['reason']})", flush=True)
    if failure is not None:
        raise failure from None
    if agent.mode == "plan":
        input("Review the recorded Turn, then press Enter to switch to Work Mode and submit the next task. ")


async def record_run(
    config: ProviderConfig, prompt_version: str, output: Path, *,
    baseline: Path | None = None,
    open_agent: Callable[[ProviderConfig], LLMClient] = create_agent,
) -> None:
    conditions: dict[str, object] = {
        "settings": {
            "protocol": config.protocol, "base_url": config.base_url, "model": config.model,
            "thinking": config.thinking, "thinking_effort": config.thinking_effort,
            "max_output_tokens": config.max_output_tokens, "timeout_seconds": config.timeout_seconds,
            "max_steps": MAX_STEPS, "max_parallel_reads": MAX_PARALLEL_READS,
        },
        "initial_files": SAMPLE,
        "scenarios": {
            name: [{"mode": mode, "input": task} for mode, task in turns] for name, turns in SCENARIOS.items()
        },
    }
    if baseline is not None:
        previous = json.loads((baseline / "run.json").read_text(encoding="utf-8"))
        for key, value in conditions.items():
            if previous[key] != value:
                raise ValueError(f"Run conditions differ from the baseline in {key}: {previous[key]!r} vs {value!r}")
    output.mkdir(parents=True)
    write_record(output / "run.json", {"prompt_version": prompt_version, **conditions})
    for scenario, turns in SCENARIOS.items():
        with TemporaryDirectory(prefix="replux-sample-") as directory:
            workspace = Path(directory).resolve() / "sample"
            for name, content in SAMPLE.items():
                path = workspace / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            with chdir(workspace):
                agent = open_agent(config)
            async with agent:
                for turn, (mode, task) in enumerate(turns, start=1):
                    agent.switch_mode(mode)
                    await record_turn(agent, task, workspace, output / f"{scenario}.{turn}.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="Replux provider configuration file")
    parser.add_argument("--prompt-version", required=True, help="Version label for the imported Replux checkout")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this version's records")
    parser.add_argument("--baseline", type=Path, help="Earlier run directory whose conditions must match")
    args = parser.parse_args()
    asyncio.run(record_run(load_config(args.config), args.prompt_version, args.output, baseline=args.baseline))


if __name__ == "__main__":
    main()
