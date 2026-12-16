"""Tool Result budgets in native requests and session files."""

import asyncio
import base64
from dataclasses import replace
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.context_budget import message_tokens
from replux.events import ToolFinished, TurnFinished
from replux.tools import ToolRegistry, create_default_registry
from replux.tools.run_command import RunCommandTool
from tests.support import EXPECTED_STEP_LIMIT, RecordingTransport, provider_config
from tests.test_context_budget import budgets
from tests.test_mcp_results import LOOKUP, indexed_results, native_results, page_transport, result_config, screenshot
from tests.test_mcp_tool_calls import call, load
from tests.test_parallel_reads import ControlledRead
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import wait_for_text
from tests.test_tool_batch import open_client, read_call, result_pairs


def fill_read_result(protocol: str, tokens: int, prefix: str, details: dict[str, object]) -> str:
    # The empty native envelope for a four-character call ID takes 25 or 20 tokens.
    frame = 25 if protocol == "anthropic" else 20
    empty = json.dumps({"status": "success", "output": prefix, "details": details}, ensure_ascii=False)
    return "x" * ((tokens - frame) * 3 - len(empty.encode()))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_single_result_keeps_the_exact_limit_and_saves_one_more_byte(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "values"
    config = replace(provider_config(protocol), context_window=16_015)
    first_line = "时间 12:04:11 loss=0.1234567"
    prefix = f"1\t{first_line}\n2\t"
    details = {"path": str(path), "start_line": 1, "end_line": 2}
    value = fill_read_result(protocol, 1000, prefix, details)
    transport = RecordingTransport([])
    async with create_agent(config, transport=transport) as agent:
        for suffix in ("", "!"):
            path.write_text(first_line + "\n" + value + suffix, encoding="utf-8")
            transport.enqueue(tool_response(protocol, read_call("read", path.name)), text_response(protocol, "Read."))
            events = await complete_turn(agent, "Read the measurements.")
            result, = [e.result for e in events if isinstance(e, ToolFinished)]
            assert result.output == prefix + value + suffix
        assert len(transport.requests) == 4
        first, second = result_pairs(protocol, transport.requests[-1])
        assert first == ("read", {"status": "success", "output": prefix + value, "details": details})
        assert second[0] == "read"
        preview = second[1]
        assert preview["output"] == f"1\t{first_line}"
        assert "lines 2-2" in preview["details"]["omitted"]
        saved = Path(preview["details"]["result_path"])
        assert saved.read_text(encoding="utf-8") == prefix + value + "!"
    assert saved.is_file()
    resumed = RecordingTransport(text_response(protocol, "Checked."))
    async with create_agent(config, transport=resumed) as other:
        other.switch_session(agent.session.meta.id)
        await complete_turn(other, "Check the last preview.")
    assert result_pairs(protocol, resumed.requests[0]) == [first, second]
    assert indexed_results(saved)[0]["result_path"] == str(saved)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("sizes,collapsed", [
    ((6000, 5000, 7000), {"c"}),
    ((6000, 6000, 6000), {"a"}),
    ((7800, 7850, 7900), {"b", "c"}),
    ((6000, 9000, 5000), {"b"}),
])
async def test_batch_uses_call_order_and_counts_replacements_before_collapsing_more(
    protocol: str, sizes: tuple[int, ...], collapsed: set[str], tmp_path: Path,
) -> None:
    paths = ("a", "b", "c")
    for name, size in zip(paths, sizes, strict=True):
        (tmp_path / name).write_text(name * (3 * size), encoding="utf-8")
    reader = ControlledRead(tmp_path, paths)
    registry = ToolRegistry()
    registry.register(reader)
    transport = RecordingTransport([
        tool_response(protocol, *(read_call(name, name) for name in paths)), text_response(protocol, "Done."),
    ])
    async with open_client(protocol, transport, registry) as agent, asyncio.timeout(5):
        stream = agent.stream_reply("Read all three.")
        await reader.entered["c"].wait()
        for name in reversed(paths):
            reader.release[name].set()
            async for event in stream:
                if isinstance(event, ToolFinished):
                    assert event.call_id == name
                    break
        _ = [event async for event in stream]
        _, request = transport.requests
        results = result_pairs(protocol, request)
        assert [name for name, _ in results] == list(paths)
        for name, payload in results:
            original = "1\t" + (tmp_path / name).read_text(encoding="utf-8")
            if name in collapsed:
                assert payload["output"] == original[:2999]  # The tab takes two JSON bytes.
                assert Path(payload["details"]["result_path"]).read_text(encoding="utf-8") == original
            else:
                assert payload["output"] == original


@pytest.mark.parametrize("protocol,outer", [("anthropic", 10), ("openai", 0)])
@pytest.mark.parametrize("window,limit", [(32_007, 4000), (256_000, 16_000)])
async def test_exact_batch_limit_includes_one_shared_anthropic_message(
    protocol: str, outer: int, window: int, limit: int, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = replace(provider_config(protocol), context_window=window)
    calls = []
    for name, tokens in [("left", limit // 4), ("same", limit // 4), ("last", limit // 2 - outer)]:
        path = tmp_path / name
        details = {"path": str(path), "start_line": 1, "end_line": 1}
        path.write_text(fill_read_result(protocol, tokens, "1\t", details), encoding="utf-8")
        calls.append(read_call(name, name))
    transport = RecordingTransport([])
    async with create_agent(config, transport=transport) as agent:
        for extra in ("", "!"):
            with (tmp_path / "left").open("a", encoding="utf-8") as file:
                file.write(extra)
            transport.enqueue(tool_response(protocol, *calls), text_response(protocol, "Read."))
            await complete_turn(agent, "Read all three.")
        before = result_pairs(protocol, transport.requests[1])
        after = result_pairs(protocol, transport.requests[3])
        assert after[:3] == before
        assert [key for key, value in after if "omitted" in value["details"]] == ["last"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_batch_can_shorten_previews_without_losing_any_saved_results(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "text").write_text("字" * 2500, encoding="utf-8")
    calls = [read_call(f"read{i}", "text") for i in range(16)]
    transport = RecordingTransport([tool_response(protocol, *calls), text_response(protocol, "Done.")])
    async with create_agent(replace(provider_config(protocol), context_window=32_000), transport=transport) as agent:
        await complete_turn(agent, "Read all results.")
        _, request = transport.requests
        body = json.loads(request.content)
        items = body["messages"][-2:-1] if protocol == "anthropic" else body["input"][-17:-1]
        assert sum(message_tokens(item) for item in items) <= 4000
        results = result_pairs(protocol, request)
        assert [key for key, _ in results] == [key for key, *_ in calls]
        paths = {Path(result["details"]["result_path"]) for _, result in results}
        assert len(paths) == 16 and all(path.read_text(encoding="utf-8") == "1\t" + "字" * 2500 for path in paths)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("limited", [False, True])
async def test_command_budget_reuses_the_log_and_keeps_exit_and_capture_facts(
    protocol: str, limited: bool, tmp_path: Path,
) -> None:
    lines = [f"{n:04d} loss=0.120{n:04d} ms\n" for n in range(1600)]
    (tmp_path / "metrics").write_text("".join(lines), encoding="utf-8")
    captured = "".join(lines[:1200] if limited else lines)
    registry = ToolRegistry()
    limit = len(captured) if limited else 100_000
    registry.register(RunCommandTool(tmp_path, registry.session, log_limit=limit))
    # Keep the producer alive until the capture limit stops its process group.
    command = "echo ran >> runs; cat metrics; " + ("sleep 10" if limited else "exit 17")
    transport = RecordingTransport([
        tool_response(protocol, call("run", "run_command", command=command), read_call("next", "metrics")),
        text_response(protocol, "Stopped."),
    ])
    async with open_client(protocol, transport, registry) as agent:
        events = await complete_turn(agent, "Run the measurements.")
        run, skipped = [value for _, value in result_pairs(protocol, transport.requests[1])]
        assert skipped["status"] == "skipped"
        assert run["status"] == "error"
        assert run["error_code"] == ("output_limit_exceeded" if limited else "command_failed")
        details = run["details"]
        log = Path(details["log_path"])
        entry, = indexed_results(log)
        assert entry["log_path"] == str(log) and entry["status"] == "error"
        assert entry["error_code"] == run["error_code"] and entry["exit_code"] == details["exit_code"]
        assert entry.get("log_contents") == ("captured prefix only" if limited else None)
        assert log.read_text(encoding="utf-8") == captured
        assert "omitted" in details and run["output"].endswith(captured.splitlines()[-1])
        assert details["side_effects"] == "kept"
        actual = next(e.result for e in events if isinstance(e, ToolFinished))
        assert details["exit_code"] == actual.details["exit_code"]
        if limited:
            assert "captured prefix" in str(details)
        else:
            assert details["exit_code"] == 17
        assert (tmp_path / "runs").read_text(encoding="utf-8") == "ran\n"
    assert log.is_file()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelled_command_indexes_a_prefix_when_shutdown_output_exceeds_the_log_limit(
    protocol: str, tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(RunCommandTool(tmp_path, registry.session, log_limit=5))
    command = "trap 'printf closing; exit 0' TERM; printf ready; echo ready > started; sleep 30 & wait"
    transport = RecordingTransport([tool_response(protocol, call("run", "run_command", command=command))])
    async with open_client(protocol, transport, registry) as agent, asyncio.timeout(5):
        stream = agent.stream_reply("Run the measurement.")
        await wait_for_text(tmp_path / "started")
        agent.cancel()
        result, = [e.result async for e in stream if isinstance(e, ToolFinished)]
        assert result.status == "cancelled" and result.log is not None
        log = Path(result.log.path)
        assert log.read_bytes() == b"ready"
        entry, = indexed_results(log)
        assert entry["status"] == "cancelled" and entry["log_contents"] == "captured prefix only"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_mcp_budget_combines_redacted_text_and_distinct_data_and_reuses_the_saved_page(
    protocol: str, tmp_path: Path,
) -> None:
    text = "Metrics\n" + "文" * 4500
    data = {"rows": [f"metric-{i:04d} 0.12{i:04d}" for i in range(800)], "key": "secret-value"}
    config = result_config(tmp_path, protocol, page={
        "content": [{"type": "text", "text": text}, {"type": "text", "text": json.dumps(data)}],
        "structuredContent": data, "isError": True,
    })
    transport = page_transport(protocol, text_response(protocol, "Saved."))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Read the metrics.", page="allow_once")
        page = dict(result_pairs(protocol, transport.requests[-1]))["page"]
        assert page["status"] == "error" and page["error_code"] == "mcp_tool_error"
        assert page["output"] == "Metrics" and "data" not in page["details"]
        saved = Path(page["details"]["path"])
        contents = saved.read_text(encoding="utf-8")
        assert contents.startswith(text) and contents.count("metric-0543 0.120543") == 1
        assert "[redacted]" in contents and "secret-value" not in contents
        row = next(i for i, line in enumerate(contents.splitlines(), 1) if "metric-0543" in line)
        transport.enqueue(
            tool_response(protocol, read_call("all", str(saved))),
            tool_response(protocol, call("row", "read_file", path=str(saved), offset=row, limit=1)),
            text_response(protocol, "Checked."),
        )
        await complete_turn(agent, "Check one value.")
        assert len(transport.requests) == 6
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["page"] == page and results["all"]["details"]["path"] == str(saved)
        assert "metric-0543 0.120543" in results["row"]["output"]
        entry, = indexed_results(saved)
        assert entry["path"] == str(saved) and entry["error_code"] == "mcp_tool_error"
        assert "secret-value" not in str(entry) and "metric-0543" not in str(entry)
    assert saved.is_file()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_file_pages_through_one_long_json_line_without_copying_it(
    protocol: str, tmp_path: Path,
) -> None:
    value = "数值" * 5000 + "0.1200543" + "x" * 6000
    data = {"report": value}
    config = result_config(tmp_path, protocol, page={"content": [], "structuredContent": data})
    transport = page_transport(protocol, text_response(protocol, "Saved."))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Save the report.", page="allow_once")
        page = dict(result_pairs(protocol, transport.requests[-1]))["page"]
        assert "0.1200543" not in str(page)
        path = Path(page["details"]["path"])
        original = path.read_text(encoding="utf-8")
        assert json.loads(original) == data
        line = original.splitlines()[1]
        recovered = ""
        args = {"offset": 2, "limit": 1}
        for _ in range(10):
            transport.enqueue(
                tool_response(protocol, call("read", "read_file", path=str(path), **args)),
                text_response(protocol, "Read."),
            )
            await complete_turn(agent, "Continue the line.")
            _, result = result_pairs(protocol, transport.requests[-1])[-1]
            number, part = result["output"].split("\n", 1)[0].split("\t", 1)
            assert number == "2" and part
            recovered += part
            if "omitted" not in result["details"]:
                break
            args = result["details"]["resume"]
            assert args == {"offset": 2, "limit": 1, "column": len(recovered) + 1}
        assert recovered == line and "0.1200543" in recovered
        entry, = indexed_results(path)
        assert entry["path"] == str(path) and "0.1200543" not in str(entry)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_file_can_page_past_50_kib_on_a_single_command_log_line(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    prefix = '{"report":"' + "测" * 23000
    line = prefix + 'value=0.1254321' + "x" * 6000 + '"}'
    (tmp_path / "metrics").write_text(line, encoding="utf-8")
    transport = RecordingTransport([
        tool_response(protocol, call("run", "run_command", command="cat metrics")), text_response(protocol, "Saved."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Run the command.")
        run = dict(result_pairs(protocol, transport.requests[-1]))["run"]
        log = Path(run["details"]["log_path"])
        assert "0.1254321" not in run["output"]
        transport.enqueue(
            tool_response(
                protocol, call("first", "read_file", path=str(log), column=1, limit=1),
                call("last", "read_file", path=str(log), column=len(prefix) + 1, limit=1),
            ),
            text_response(protocol, "Read."),
        )
        events = await complete_turn(agent, "Read both locations.")
        first = next(e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "first")
        assert first.output.startswith('1\t{"report"') and len(first.output.encode()) <= 50 * 1024
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["first"]["details"]["resume"]["column"] == len(results["first"]["output"][2:]) + 1
        assert results["last"]["output"] == "1\t" + line[len(prefix):]
        entry, = indexed_results(log)
        assert entry["log_path"] == str(log) and "log_contents" not in entry


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("image_input", [False, True])
async def test_image_over_budget_reuses_only_the_original_and_respects_image_input(
    protocol: str, image_input: bool, tmp_path: Path,
) -> None:
    picture = screenshot(2048, 1024, "green")
    config = result_config(tmp_path, protocol, image_input=image_input, page={"content": [picture]})
    transport = page_transport(protocol, text_response(protocol, "Saved."))
    async with create_agent(replace(config, context_window=32_000), transport=transport) as agent:
        events = await complete_turn(agent, "Show the screenshot.", page="allow_once")
        result = next(e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "page")
        original, = [part.path for part in result.content if not isinstance(part, str)]
        assert original.read_bytes() == base64.b64decode(picture["data"])
        entry, = indexed_results(original)
        assert entry["image_paths"] == [str(original)] and picture["data"] not in str(entry)
        sent = native_results(transport.requests[-1])["page"]
        assert isinstance(sent, str) and str(original) in sent and picture["data"] not in sent
        assert ("budget" if image_input else "Image input is disabled") in sent


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_collapsed_image_does_not_evict_earlier_images(protocol: str, tmp_path: Path) -> None:
    config = result_config(
        tmp_path, protocol, page={"content": [screenshot(32, 32, "blue")] * 8},
        large={"content": [screenshot(2048, 1024, "green")]},
    )
    transport = page_transport(
        protocol, tool_response(protocol, call("large", LOOKUP, key="large")), text_response(protocol, "Done."),
    )
    async with create_agent(replace(config, context_window=32_000), transport=transport) as agent:
        await complete_turn(agent, "Compare the views.", page="allow_session")
        before, after = [native_results(request) for request in transport.requests[-2:]]
        assert isinstance(after["large"], str)
        assert len(before["page"]) == 16 and before["page"] == after["page"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_disabled_image_input_notice_survives_a_text_budget_preview(protocol: str, tmp_path: Path) -> None:
    config = result_config(tmp_path, protocol, image_input=False, page={
        "content": [{"type": "text", "text": "x" * 30000}, screenshot(32, 32, "blue")],
    })
    transport = page_transport(protocol, text_response(protocol, "Done."))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Read the caption.", page="allow_once")
        sent = native_results(transport.requests[-1])["page"]
        assert "Image input is disabled" in sent
        details = json.loads(sent)["details"]
        assert "images" not in details["omitted"]
        image, = details["image_paths"]
        assert Path(image).is_file()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_result_budget_counts_only_images_retained_by_the_protocol(protocol: str, tmp_path: Path) -> None:
    # Four images and nine archive paths fit 3,250 tokens. Nine images alone cost 3,600.
    pictures = [screenshot(640, 640, "red")] * 9
    config = result_config(tmp_path, protocol, page={"content": pictures})
    transport = page_transport(protocol, text_response(protocol, "Compared."))
    async with create_agent(replace(config, context_window=52_000), transport=transport) as agent:
        await complete_turn(agent, "Compare the screenshots.", page="allow_once")
        blocks = native_results(transport.requests[-1])["page"]
        assert isinstance(blocks, list)
        assert sum(block["type"].endswith("image") for block in blocks) == 4
        assert sum(".png" in block.get("text", "") for block in blocks) == 9


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("image_input", [False, True])
async def test_mixed_batch_charges_pixels_before_selecting_the_largest_text_result(
    protocol: str, image_input: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "large").write_text("x" * 21000, encoding="utf-8")
    (tmp_path / "small").write_text("x" * 18000, encoding="utf-8")
    config = result_config(tmp_path, protocol, image_input=image_input, page={
        "content": [screenshot(2048, 2048, "blue")],
    })
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, read_call("large", "large"), call("page", LOOKUP, key="page"), read_call("small", "small")),
        text_response(protocol, "Compared."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Compare both sources.", page="allow_once")
        results = native_results(transport.requests[-1])
        assert list(results) == ["load", "large", "page", "small"]
        assert ("result_path" in json.loads(results["large"])["details"]) == image_input
        assert isinstance(results["page"], list) == image_input
        assert json.loads(results["small"])["output"] == "1\t" + "x" * 18000


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_saved_read_and_search_preserve_only_the_selected_rows_and_limits(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    rows = [f"row-{n:03d} " + "x" * 300 for n in range(150)]
    (tmp_path / "metrics").write_text("\n".join(rows), encoding="utf-8")
    transport = RecordingTransport([
        tool_response(
            protocol, call("read", "read_file", path="metrics", offset=11, limit=100),
            call("search", "search_content", path="metrics", pattern="row-"),
        ),
        tool_response(protocol, call("read", "read_file", path="metrics", offset=51, limit=100)),
        text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Read and search.")
        originals = {e.call_id: e.result.output for e in events if isinstance(e, ToolFinished) and e.step == 1}
        read, search, later = [r["details"] for _, r in result_pairs(protocol, transport.requests[-1])]
        assert read["truncated_by"] == "lines" and read["next_offset"] == 111
        assert search["truncated_by"] == "count" and search["count"] == 100
        assert "row-010" in originals["read"] and "row-009" not in originals["read"]
        assert "row-099" in originals["search"] and "row-100" not in originals["search"]
        for key, details in [("read", read), ("search", search)]:
            assert Path(details["result_path"]).read_text(encoding="utf-8") == originals[key]

        path = read["result_path"]
        transport.enqueue(
            tool_response(protocol, call("page", "read_file", path=path, offset=15, limit=85)),
            text_response(protocol, "Read the page."),
        )
        await complete_turn(agent, "Read from line 15.")
        page = dict(result_pairs(protocol, transport.requests[-1]))["page"]
        first_missing = 15 + len(page["output"].splitlines())
        assert page["details"]["resume"] == {"offset": first_missing, "limit": 100 - first_missing}
        assert "result_path" not in page["details"]
        entries = indexed_results(Path(path), Path(search["result_path"]), Path(later["result_path"]))
        assert [(e["step"], e["call"], e["call_id"], e["result_path"]) for e in entries] == [
            (1, 1, "read", path), (1, 2, "search", search["result_path"]), (2, 1, "read", later["result_path"]),
        ]
        assert [e.get("truncated_by") for e in entries] == ["lines", "count", None]
        assert [(e["start_line"], e["end_line"]) for e in entries[::2]] == [(11, 110), (51, 150)]
        assert Path(entries[2]["result_path"]).read_text(encoding="utf-8").startswith("51\trow-050")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("reason", ["cancelled", "step_limit"])
async def test_next_turn_keeps_the_last_batch_even_without_a_follow_up_decision(
    protocol: str, tmp_path: Path, reason: str,
) -> None:
    (tmp_path / "small").write_text("ok", encoding="utf-8")
    (tmp_path / "large").write_text("x" * 30000, encoding="utf-8")
    registry = create_default_registry(tmp_path)
    waiting = ControlledRead(tmp_path, ("wait",))
    waiting.name = "wait"
    registry.register(waiting)
    calls = [call("write", "write_file", path="saved", content="written"), read_call("large", "large")]
    if reason == "cancelled":
        calls.extend([call("blocked", "wait", path="wait"), call("later", "write_file", path="later", content="no")])
    steps = EXPECTED_STEP_LIMIT if reason == "step_limit" else 1
    transport = RecordingTransport([
        *(tool_response(protocol, read_call("small", "small")) for _ in range(steps - 1)),
        tool_response(protocol, *calls), text_response(protocol, "Checked."),
    ])
    async with open_client(protocol, transport, registry) as agent, asyncio.timeout(10):
        async for event in agent.stream_reply("Read and write."):
            if reason == "cancelled" and isinstance(event, ToolFinished) and event.call_id == "large":
                await waiting.entered["wait"].wait()
                agent.cancel()
        assert isinstance(event, TurnFinished) and event.reason == reason and event.step == steps
        assert len(transport.requests) == steps
        await complete_turn(agent, "What happened?")
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["write"]["details"]["bytes"] == 7
        assert (tmp_path / "saved").read_text(encoding="utf-8") == "written"
        path = Path(results["large"]["details"]["result_path"])
        assert path.read_text(encoding="utf-8") == "1\t" + "x" * 30000
        entry, = indexed_results(path)
        assert (entry["step"], entry["call"], entry["result_path"]) == (steps, 2, str(path))
        if reason == "cancelled":
            assert results["blocked"]["status"] == "cancelled" and results["later"]["status"] == "skipped"
            assert not (tmp_path / "later").exists()
    resumed = RecordingTransport([
        *(tool_response(protocol, read_call("again", "small")) for _ in range(steps - 1)),
        text_response(protocol, "Reviewed."),
    ])
    async with open_client(protocol, resumed, create_default_registry(tmp_path)) as other, asyncio.timeout(25):
        turns = other.switch_session(agent.session.meta.id)
        assert turns[0].reason == reason
        follow_up = [event async for event in other.stream_reply("Review again.")]
        assert follow_up[-1] == TurnFinished("completed", turn_id=3, step=steps)
    assert result_pairs(protocol, resumed.requests[0]) == result_pairs(protocol, transport.requests[-1])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_mandatory_fields_stay_in_the_estimate_even_when_no_preview_fits(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    # Leave room for the Skill catalog and absolute paths in all 33 results.
    # Mandatory fields alone still exceed the 1,600-token batch budget.
    config = replace(provider_config(protocol), context_window=12_800)
    skipped = [read_call(f"later{i}", "notes") for i in range(32)]
    transport = RecordingTransport([
        tool_response(protocol, call("run", "run_command", command="printf error; exit 9"), *skipped),
        text_response(protocol, "Failed."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Run it.")
        _, request = transport.requests
        (key, result), *rest = result_pairs(protocol, request)
        assert len(rest) == len(skipped) and all(r["status"] == "skipped" for _, r in rest)
        assert key == "run" and result["status"] == "error" and result["error_code"] == "command_failed"
        assert result["output"] == ""
        assert result["details"]["exit_code"] == 9 and result["details"]["side_effects"] == "kept"
        assert Path(result["details"]["log_path"]).read_text(encoding="utf-8") == "error"
        used, window = budgets(json.loads(request.content))[-1]
        size = sum(len(output.encode()) for output in native_results(request).values())
        assert used > size // 3 > window // 8
