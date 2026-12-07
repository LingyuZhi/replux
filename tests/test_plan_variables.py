"""Plan variable expansion through the Agent and real Bash results."""

import asyncio
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from replux.agent import create_agent
from replux.events import ToolFinished, ToolStarted, TurnFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_plan_mode import git_fixture, plan_command
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, read_call, result_pairs


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("reference", ['$PLAN_FIXTURE', '${PLAN_FIXTURE}'])
async def test_plan_reads_a_quoted_environment_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, reference: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLAN_FIXTURE", "notes with spaces.txt")
    (tmp_path / "notes with spaces.txt").write_text("TODO variable\nlast\n", encoding="utf-8")
    events, transport = await plan_command(protocol, f'cat "{reference}"')
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\nTODO variable\nlast\n"
    assert result.details["exit_code"] == 0
    assert len([event for event in events if isinstance(event, ToolStarted)]) == 1
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,value,reason", [
    ('$PLAN_VALUE notes.txt', 'touch', "Command 'touch'"),
    ('$PLAN_VALUE', 'python -m pytest', "Command 'python'"),
    ('$PLAN_VALUE', 'npm run build', "Command 'npm'"),
    ('$PLAN_VALUE', 'pip install example', "Command 'pip'"),
    ('$PLAN_VALUE', './project-script', "Command './project-script'"),
    ('$PLAN_VALUE notes.txt', 'catastrophe', "Command 'catastrophe'"),
    ('$PLAN_VALUE notes.txt', '/bin/cat', "Command '/bin/cat'"),
    ('cat notes.txt | $PLAN_VALUE', 'touch written.txt', "Command 'touch'"),
    ('cat notes.txt && ${PLAN_VALUE}', 'git reset --hard', 'git status/diff/log/show/ls-files'),
    ('head -n $PLAN_VALUE notes.txt', 'wrong', 'Unsupported value'),
    ('cat ${PLAN_VALUE} notes.txt', '--unknown', "Option '--unknown'"),
    ('rg $PLAN_VALUE TODO notes.txt', '--pre=helper', "Option '--pre'"),
    ('find . $PLAN_VALUE', '-delete', 'find predicate'),
    ('find . $PLAN_VALUE', '-exec touch written.txt ;', 'find predicate'),
    ('find . $PLAN_VALUE', '-execdir touch written.txt ;', 'find predicate'),
    ('find . $PLAN_VALUE', '-fprint written.txt', 'find predicate'),
    ('git $PLAN_VALUE', 'diff --output=written.txt', "Option '--output'"),
    ('git diff $PLAN_VALUE', '--ext-diff', "Option '--ext-diff'"),
    ('git diff $PLAN_VALUE', '--textconv', "Option '--textconv'"),
    ('git log --format="$PLAN_VALUE"', '%G?', 'Unsupported value'),
    ('git $PLAN_VALUE status', '-c core.fsmonitor=helper', 'git status/diff/log/show/ls-files'),
    ('cat notes.txt >"$PLAN_VALUE"', 'written.txt', 'Redirection'),
    ('cat notes.txt >>"$PLAN_VALUE"', 'written.txt', 'Redirection'),
    ('cat <"$PLAN_VALUE"', '/dev/tcp/localhost/9', 'Special network and descriptor'),
    ('cat <"$PLAN_VALUE"', '/dev/udp/localhost/9', 'Special network and descriptor'),
    ('cat <"$PLAN_VALUE"', '/dev/fd/3', 'Special network and descriptor'),
    ('cat <"$PLAN_VALUE"', '/dev/stdin', 'Special network and descriptor'),
    ('cat < $PLAN_VALUE', 'notes with spaces.txt', 'exactly one word'),
    ('cat < $PLAN_VALUE', '', 'exactly one word'),
    ('cat 2>&$PLAN_VALUE', '3', 'known output descriptor'),
    ('cat 2>&$PLAN_VALUE', '1-', 'known output descriptor'),
    ('cat >&"$PLAN_VALUE"', 'written.txt', 'known output descriptor'),
    ('$PLAN_VALUE', '', 'Expected a command'),
    ('cat $PLAN_VALUE', '*.txt', 'filename expansion'),
    ('cat $PLAN_VALUE', 'notes?.txt', 'filename expansion'),
    ('cat $PLAN_VALUE', '[ab].txt', 'filename expansion'),
    ('cat "${PLAN_VALUE:-notes.txt}"', '', 'Only $NAME and ${NAME}'),
    ('cat "${PLAN_VALUE:=notes.txt}"', '', 'Only $NAME and ${NAME}'),
    ('cat "${!PLAN_VALUE}"', 'PLAN_FIXTURE', 'Only $NAME and ${NAME}'),
    ('cat "${#PLAN_VALUE}"', '', 'Only $NAME and ${NAME}'),
    ('cat "${PLAN_VALUE[0]}"', '', 'Only $NAME and ${NAME}'),
    ('cat "${PLAN_VALUE/old/new}"', '', 'Only $NAME and ${NAME}'),
    ('cat "${PLAN_VALUE"', '', 'Only $NAME and ${NAME}'),
    ('cat "$(touch written.txt)"', '', 'Only $NAME and ${NAME}'),
    ('cat "$((1 + 1))"', '', 'Only $NAME and ${NAME}'),
    ('cat "$?"', '', 'Only $NAME and ${NAME}'),
    ('cat "$@"', '', 'Only $NAME and ${NAME}'),
    ('cat "$PWD"', '', 'Bash-managed variable'),
    ('cat "$SHLVL"', '', 'Bash-managed variable'),
    ('cat "$RANDOM"', '', 'Bash-managed variable'),
    ('cat "$IFS"', '', 'Bash-managed variable'),
    ('cat "$_"', '', 'Bash-managed variable'),
    ('cat "$BASH_VERSION"', '', 'Bash-managed variable'),
    ('for file in $PLAN_VALUE; do cat "$file"; done', 'notes.txt', 'Shell operator'),
])
async def test_plan_refuses_expanded_writes_unknowns_and_uncertainty_before_any_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, value: str, reason: str,
) -> None:
    await assert_plan_refused_before_bash(tmp_path, monkeypatch, protocol, command, value, reason)


async def assert_plan_refused_before_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, value: str, reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLAN_VALUE", value)
    (tmp_path / "notes.txt").write_text("TODO\n", encoding="utf-8")
    bash = shutil.which("bash")
    assert bash is not None
    wrapper = tmp_path / "record-bash"
    wrapper.write_text(f'#!/bin/sh\ntouch bash-started.txt\nexec {shlex.quote(bash)} "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("denied", "pwd && " + command),))),
        ControlledSSE(batch_events(protocol, (read_call("read", "notes.txt"),))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport, bash=str(wrapper)) as agent:
        agent.switch_mode("plan")
        events = [event async for event in agent.stream_reply("explore")]
        assert agent.mode == "plan" and agent.is_idle
    [denied, read] = [event for event in events if isinstance(event, ToolFinished)]
    assert denied.result.error_code == "plan_mode_denied", denied.result
    assert reason in denied.result.output
    assert denied.duration_seconds is None
    assert not (tmp_path / "bash-started.txt").exists()
    assert not (tmp_path / "written.txt").exists()
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "TODO\n"
    assert read.result.output == "1\tTODO"
    assert [event.call_id for event in events if isinstance(event, ToolStarted)] == ["read"]
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == denied.result.output
    assert result_pairs(protocol, transport.requests[2])[-1][1]["output"] == read.result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("word,expected", [
    ('$PLAN_VALUE', ['a', 'b']),
    ('"$PLAN_VALUE"', [' a b ']),
    ("''$PLAN_VALUE", ['a', 'b']),
    ('$PLAN_VALUE""', ['a', 'b']),
    ('""$PLAN_VALUE""', ['a', 'b']),
    ('"$PLAN_EMPTY"$PLAN_VALUE', ['a', 'b']),
    ('$PLAN_VALUE"$PLAN_EMPTY"', ['a', 'b']),
    ('${PLAN_VALUE}${PLAN_VALUE}', ['a', 'b', 'a', 'b']),
    ('"$PLAN_VALUE"$PLAN_VALUE', [' a b ', 'a', 'b']),
    ('"$PLAN_EMPTY"', ['']),
    ('$PLAN_EMPTY', []),
    ('""$PLAN_EMPTY', ['']),
    ('"$PLAN_UNSET"', ['']),
    ('$PLAN_UNSET', []),
    ('""$PLAN_BLANK', []),
    ('$PLAN_BLANK""', []),
    ('" "$PLAN_VALUE', [' ', 'a', 'b']),
    ('$PLAN_VALUE" "', ['a', 'b', ' ']),
    (r'\$PLAN_VALUE', ['$PLAN_VALUE']),
    (r'"\$PLAN_VALUE"', ['$PLAN_VALUE']),
    ("'$PLAN_VALUE'", ['$PLAN_VALUE']),
    ("'${PLAN_VALUE}'", ['${PLAN_VALUE}']),
    ('"${PLAN_VALUE}"suffix', [' a b suffix']),
    ('${PLAN_VALUE}suffix', ['a', 'b', 'suffix']),
    ('$PLAN_VALUE_suffix', ['longest', 'name']),
    ('"$PLAN_LITERAL"', ["$(touch written.txt);`pwd`|&&*?[{}]~!\\\"'\n"]),
    ('$PLAN_BACKSLASH', ['one\\', 'two']),
    ('"$PLAN_BACKSLASH"', ['one\\ two']),
])
async def test_plan_preserves_expanded_argument_boundaries_at_the_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, word: str, expected: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLAN_VALUE", " a b ")
    monkeypatch.setenv("PLAN_EMPTY", "")
    monkeypatch.setenv("PLAN_BLANK", " \t\n")
    monkeypatch.setenv("PLAN_VALUE_suffix", "longest name")
    monkeypatch.setenv("PLAN_LITERAL", "$(touch written.txt);`pwd`|&&*?[{}]~!\\\"'\n")
    monkeypatch.setenv("PLAN_BACKSLASH", "one\\ two")
    monkeypatch.delenv("PLAN_UNSET", raising=False)
    executable = tmp_path / "cat"
    executable.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    events, transport = await plan_command(protocol, "cat " + word)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert json.loads(result.output.split("\n\n", 1)[1]) == expected
    assert not (tmp_path / "written.txt").exists()
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,expected", [
    ('$PLAN_COMMAND "$PLAN_FIXTURE" | grep -nF "${PLAN_PATTERN}"', "1:TODO && literal\n"),
    ('cat <"$PLAN_FIXTURE" | head -n "$PLAN_LINES" && cat $PLAN_SINGLE', "TODO && literal\nsingle\n"),
    ('<"${PLAN_FIXTURE}" "$PLAN_COMMAND" | grep -nF "$PLAN_PATTERN"', "1:TODO && literal\n"),
    ('cat 3<"$PLAN_FIXTURE" <&$PLAN_INPUT 3<&$PLAN_CLOSE', "TODO && literal\nlast\n"),
    ('cat < $PLAN_SINGLE', "single\n"),
    ('cat $PLAN_DIGIT<"$PLAN_FIXTURE"', "numeric operand\n"),
])
async def test_plan_combines_expanded_commands_options_pipelines_and_input_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, expected: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "PLAN_COMMAND": "cat", "PLAN_FIXTURE": "notes with spaces.txt", "PLAN_PATTERN": "TODO && literal",
        "PLAN_LINES": "1", "PLAN_SINGLE": "single.txt", "PLAN_INPUT": "3", "PLAN_CLOSE": "-", "PLAN_DIGIT": "2",
    }.items():
        monkeypatch.setenv(name, value)
    (tmp_path / "notes with spaces.txt").write_text("TODO && literal\nlast\n", encoding="utf-8")
    (tmp_path / "single.txt").write_text("single\n", encoding="utf-8")
    (tmp_path / "2").write_text("numeric operand\n", encoding="utf-8")
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\n" + expected
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("posix", [None, "", "1"])
async def test_plan_redirects_to_the_same_file_as_bash_in_the_inherited_posix_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, posix: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    if posix is None:
        monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    else:
        monkeypatch.setenv("POSIXLY_CORRECT", posix)
    monkeypatch.setenv("PLAN_FIXTURE", " notes.txt ")
    (tmp_path / " notes.txt ").write_text("POSIX target\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("default target\n", encoding="utf-8")
    events, transport = await plan_command(protocol, 'cat <$PLAN_FIXTURE')
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    expected = "default target\n" if posix is None else "POSIX target\n"
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\n" + expected
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("target", ['$PLAN_VALUE', '${PLAN_VALUE}${PLAN_VALUE}'])
@pytest.mark.parametrize("posix", ["", "1"])
async def test_plan_refuses_an_implicit_empty_posix_redirect_before_any_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, target: str, posix: str,
) -> None:
    monkeypatch.setenv("POSIXLY_CORRECT", posix)
    await assert_plan_refused_before_bash(
        tmp_path, monkeypatch, protocol, 'cat <' + target, '', 'exactly one word',
    )


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("word", ['$PLAN_VALUE""', "''$PLAN_VALUE", '"prefix"$PLAN_VALUE', '$PLAN_VALUE"$PLAN_VALUE"'])
async def test_plan_refuses_unquoted_variable_and_quoted_fragments_in_posix_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, word: str,
) -> None:
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    await assert_plan_refused_before_bash(
        tmp_path, monkeypatch, protocol, 'cat ' + word, 'notes.txt ', 'Quote the whole word',
    )


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("posix", ["", "1"])
async def test_plan_keeps_quoted_and_separate_unquoted_environment_references_usable_in_posix_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, posix: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POSIXLY_CORRECT", posix)
    monkeypatch.setenv("PLAN_COMMAND", "cat")
    monkeypatch.setenv("PLAN_VALUE", "notes with spaces.txt")
    monkeypatch.setenv("PLAN_FLAGS", "-n -F")
    (tmp_path / "notes with spaces.txt").write_text("TODO\nlast\n", encoding="utf-8")
    events, transport = await plan_command(protocol, '$PLAN_COMMAND "$PLAN_VALUE" | grep $PLAN_FLAGS TODO')
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\n1:TODO\n"
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,expected", [
    ("$PLAN_COMMAND $PLAN_FILES", "one\ntwo\n"),
    ("${PLAN_COMMAND} ${PLAN_FILES}", "one\ntwo\n"),
    ("cat pre${PLAN_FILES}post", "pre\none\ntwo\npost\n"),
    ("cat pre${PLAN_JOINED}post", "preone\ntwopost\n"),
    ("cat ${PLAN_EMPTY} one", "one\n"),
    ("${PLAN_UNSET} cat one", "one\n"),
    ('grep -n -e "$PLAN_EMPTY" one', "1:one\n"),
    ("cat one${PLAN_EMPTY}", "one\n"),
])
async def test_plan_keeps_bash_field_splitting_concatenation_and_empty_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, expected: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLAN_COMMAND", "cat")
    monkeypatch.setenv("PLAN_FILES", " \tone two \n")
    monkeypatch.setenv("PLAN_JOINED", "one two")
    monkeypatch.setenv("PLAN_EMPTY", "")
    monkeypatch.delenv("PLAN_UNSET", raising=False)
    # Bash initializes IFS rather than trusting an inherited value.
    monkeypatch.setenv("IFS", ":")
    for name in ("pre", "one", "two", "post", "preone", "twopost"):
        (tmp_path / name).write_text(name + "\n", encoding="utf-8")
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\n" + expected
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,expected", [
    ('find "$PLAN_ROOT" -maxdepth "$PLAN_DEPTH" -name "$PLAN_PATTERN" -print', './notes.txt'),
    ('$PLAN_FIND . $PLAN_PREDICATES -name "$PLAN_PATTERN" -print', './notes.txt'),
    ('git -C "$PLAN_ROOT" "$PLAN_SUBCOMMAND" $PLAN_OPTIONS -- notes.txt', ' M notes.txt'),
    ('git -C "$PLAN_ROOT" diff -- notes.txt', '+after'),
    ('git log $PLAN_LOG_OPTIONS', 'fixture'),
    ('git show "$PLAN_REVISION"', 'before\n'),
    ('git ls-files -- "$PLAN_FILE"', 'notes.txt'),
])
async def test_plan_applies_existing_find_and_git_rules_to_expanded_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, expected: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    git_fixture(tmp_path)
    for name, value in {
        'PLAN_ROOT': '.', 'PLAN_DEPTH': '1', 'PLAN_PATTERN': '*.txt', 'PLAN_FIND': 'find',
        'PLAN_PREDICATES': '-maxdepth 1 -type f', 'PLAN_SUBCOMMAND': 'status', 'PLAN_OPTIONS': '--short',
        'PLAN_LOG_OPTIONS': '--oneline -n 1', 'PLAN_REVISION': 'HEAD:notes.txt', 'PLAN_FILE': 'notes.txt',
    }.items():
        monkeypatch.setenv(name, value)
    index = tmp_path / '.git' / 'index'
    before = index.read_bytes(), index.stat().st_mtime_ns
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == 'success' and expected in result.output, result
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    assert not (tmp_path / 'helper-started.txt').exists()
    assert result_pairs(protocol, transport.requests[1])[-1][1]['output'] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_expanded_git_directory_still_checks_filters_before_starting_any_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "selected repo"
    repo.mkdir()
    git_fixture(repo)
    subprocess.run(['git', 'config', 'filter.plan.clean', 'touch filter-started.txt'], cwd=repo, check=True)
    monkeypatch.setenv('PLAN_ROOT', str(repo))
    monkeypatch.setenv('PLAN_SUBCOMMAND', 'diff')
    bash = shutil.which('bash')
    assert bash is not None
    wrapper = tmp_path / 'record-bash'
    wrapper.write_text(f'#!/bin/sh\ntouch bash-started.txt\nexec {shlex.quote(bash)} "$@"\n', encoding='utf-8')
    wrapper.chmod(0o755)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call(
            'denied', 'pwd && cat "selected repo/notes.txt" | git -C "$PLAN_ROOT" "$PLAN_SUBCOMMAND"',
        ),))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport, bash=str(wrapper)) as agent:
        agent.switch_mode('plan')
        events = [event async for event in agent.stream_reply('explore')]
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.error_code == 'plan_mode_denied' and 'clean/process filters' in result.output
    assert not any(isinstance(event, ToolStarted) for event in events)
    assert not (tmp_path / 'bash-started.txt').exists()
    assert not (repo / 'filter-started.txt').exists()
    assert result_pairs(protocol, transport.requests[1])[-1][1]['output'] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_uses_one_environment_snapshot_for_expansion_every_preflight_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PLAN_SNAPSHOT', 'before')
    monkeypatch.setenv('PLAN_FIXTURE', 'before.txt')
    monkeypatch.setenv('GIT_CONFIG_COUNT', '0')
    (tmp_path / 'before.txt').write_text('original file\n', encoding='utf-8')
    (tmp_path / 'after.txt').write_text('changed file\n', encoding='utf-8')
    ready, release, preflights = (tmp_path / name for name in ('ready', 'release', 'preflights'))
    executable = tmp_path / 'git'
    executable.write_text(
        f'#!{sys.executable}\nimport json, os, sys, time\nfrom pathlib import Path\n'
        'snapshot = [os.environ["PLAN_SNAPSHOT"], os.environ["GIT_CONFIG_COUNT"]]\n'
        'if "config" in sys.argv:\n'
        f'    with Path({str(preflights)!r}).open("a") as output:\n'
        '        output.write(json.dumps(snapshot) + "\\n")\n'
        f'    Path({str(ready)!r}).touch()\n'
        f'    while not Path({str(release)!r}).exists():\n        time.sleep(0.01)\n'
        '    raise SystemExit(1)\n'
        'print(json.dumps(snapshot))\n', encoding='utf-8',
    )
    executable.chmod(0o755)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call(
            'command', 'git status && git diff && cat "$PLAN_FIXTURE"',
        ),))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        monkeypatch.setenv('PATH', f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
        agent.switch_mode('plan')
        events = agent.stream_reply('explore')
        try:
            async with asyncio.timeout(3):
                while not ready.exists():
                    await asyncio.sleep(0.01)
            monkeypatch.setenv('PLAN_SNAPSHOT', 'after')
            monkeypatch.setenv('PLAN_FIXTURE', 'after.txt')
            monkeypatch.setenv('GIT_CONFIG_COUNT', '1')
            monkeypatch.setenv('GIT_CONFIG_KEY_0', 'filter.plan.clean')
            monkeypatch.setenv('GIT_CONFIG_VALUE_0', 'touch helper-started.txt')
            release.touch()
            received = [event async for event in events]
        finally:
            release.touch()
            await events.aclose()
    [result] = [event.result for event in received if isinstance(event, ToolFinished)]
    assert result.status == 'success', result
    assert result.output == 'Command finished with exit code 0.\n\n["before", "0"]\n["before", "0"]\noriginal file\n'
    assert [json.loads(line) for line in preflights.read_text().splitlines()] == [['before', '0'], ['before', '0']]
    assert not (tmp_path / 'helper-started.txt').exists()
    assert result_pairs(protocol, transport.requests[1])[-1][1]['output'] == result.output
