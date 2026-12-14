"""MCP results through the Agent, native model requests and session files."""

import asyncio
import base64
from collections.abc import AsyncIterator
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
from PIL import Image
import pytest
from textual.widgets import Static, TextArea

from replux.agent import create_agent
from replux.config import ProviderConfig, load_config
from replux.events import ToolFinished
from replux.tui import RepluxApp, ToolCallView
from tests.support import ControlledSSE, RecordingTransport
from tests.test_mcp_discovery import config_file, records, server
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import result_pairs


LOOKUP = "mcp__docs__lookup"


def indexed_results(path: Path, *others: Path) -> list[dict[str, Any]]:
    """Check the exact set of saved files, including the single session index."""
    assert path.parent.name == "artifacts"
    index = path.parent.parent / "results.jsonl"
    assert set(path.parent.iterdir()) == {path, *others}
    return [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]


def result_config(root: Path, protocol: str, *, image_input: bool = True, **results: object) -> ProviderConfig:
    (root / "docs.json").write_text(json.dumps(results), encoding="utf-8")
    docs = server(root / "docs", "results", env={"KEY": "secret-value"})
    path = config_file(root / "config.yaml", {"docs": docs}, protocol)
    if not image_input:
        text = path.read_text(encoding="utf-8").replace("mcp_servers:", "    image_input: false\nmcp_servers:")
        path.write_text(text, encoding="utf-8")
    return load_config(path)


def page_transport(protocol: str, *responses: ControlledSSE) -> RecordingTransport:
    return RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, call("page", LOOKUP, key="page")),
        *responses,
    ])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_model_gets_distinct_text_data_and_resources_once(tmp_path: Path, protocol: str) -> None:
    config = result_config(tmp_path, protocol, page={
        "content": [
            {"type": "text", "text": "See the guide."},
            {"type": "text", "text": ' { "key": "secret-value", "id": "page-42" } '},
            {"type": "resource_link", "name": "Guide", "uri": "docs://guide/4"},
            {"type": "resource", "resource": {"uri": "docs://intro", "text": "Embedded introduction."}},
        ],
        "structuredContent": {"id": "page-42", "key": "secret-value"},
    })
    transport = page_transport(protocol, text_response(protocol, "Found it."))
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Find the guide.", page="allow_once")
    result, = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "page"]
    assert result.details["data"] == {"id": "page-42", "key": "[redacted]"}
    assert result.output.startswith("See the guide.")
    assert "Guide" in result.output and "docs://guide/4" in result.output
    assert result.output.endswith("Embedded introduction.")
    request = transport.requests[-1]
    assert dict(result_pairs(protocol, request))["page"] == json.loads(result.to_json())
    assert request.content.count(b"page-42") == 1 and b"secret-value" not in request.content
    methods = [m["method"] for m in records(tmp_path / "docs") if "method" in m]
    assert [method for method in methods if method.startswith(("tools/call", "resources/"))] == ["tools/call"]


@pytest.mark.parametrize("protocol,failed", [("anthropic", False), ("openai", True)])
async def test_one_budget_for_text_and_data_and_read_back_in_same_turn(
    tmp_path: Path, protocol: str, failed: bool,
) -> None:
    description = "Reference\n" + "文" * 9000
    rows = ["entry-" + "a" * 30] * 900 + ["last-known-entry"]
    config = result_config(tmp_path, protocol, page={
        "content": [{"type": "text", "text": description}],
        "structuredContent": {"rows": rows}, "isError": failed,
    })

    class ReadTail(ControlledSSE):
        def __aiter__(self) -> AsyncIterator[bytes]:
            page = dict(result_pairs(protocol, transport.requests[-1]))["page"]
            read = call("tail", "read_file", path=page["details"]["path"], offset=900)
            return tool_response(protocol, read).__aiter__()

    transport = page_transport(protocol, ReadTail(), text_response(protocol, "Read the last entry."))
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Look up the final entry.", page="allow_once")
        result, = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "page"]
        assert result.status == ("error" if failed else "success")
        assert result.error_code == ("mcp_tool_error" if failed else None)
        assert len(result.to_json().encode()) <= 50 * 1024
        assert result.details["truncated_by"] == "bytes"
        assert "Reference" in result.output and "last-known-entry" not in result.to_json()
        path = Path(str(result.details["path"]))
        full = path.read_text(encoding="utf-8")
        assert description in full and full.count("entry-") == 900
        preview, final = transport.requests[2:]
        sent = dict(result_pairs(protocol, preview))["page"]
        assert sent["status"] == result.status and sent.get("error_code") == result.error_code
        assert sent["output"] == "Reference" and "omitted" in sent["details"]
        assert sent["details"] == {**result.details, "omitted": sent["details"]["omitted"]}
        entry, = indexed_results(path)
        assert entry["path"] == str(path) and entry["tool"] == LOOKUP
        assert entry["status"] == result.status and entry.get("error_code") == result.error_code
        assert "truncated_by" not in entry and "last-known-entry" not in str(entry)
        assert "last-known-entry" in dict(result_pairs(protocol, final))["tail"]["output"]
    assert path.read_text() == full


async def test_read_file_reaches_the_end_of_a_single_long_json_value(tmp_path: Path) -> None:
    document = {"document": "章节" * 10000 + "end-of-document"}
    config = result_config(tmp_path, "openai", page={"content": [], "structuredContent": document})
    transport = page_transport("openai", text_response("openai", "Retrieved."))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Get the document.", page="allow_once")
        page = dict(result_pairs("openai", transport.requests[-1]))["page"]
        assert "end-of-document" not in page["output"]
        details = page["details"]
        transport.enqueue(
            tool_response("openai", call("tail", "read_file", path=details["path"], offset=3)),
            text_response("openai", "Read the end."),
        )
        await complete_turn(agent, "Read the rest.")
        assert "end-of-document" in dict(result_pairs("openai", transport.requests[-1]))["tail"]["output"]
        assert json.loads(Path(details["original_path"]).read_text(encoding="utf-8")) == document
        entry, = indexed_results(Path(details["path"]), Path(details["original_path"]))
        assert entry["path"] == details["path"] and entry["original_path"] == details["original_path"]


@pytest.mark.parametrize("data,with_first", [("broken", False), ("bm90IGFuIGltYWdl", True)])
async def test_bad_screenshot_is_a_protocol_error_and_the_turn_recovers(
    tmp_path: Path, data: str, with_first: bool,
) -> None:
    first = screenshot(12, 12, "blue")
    invalid = {"type": "image", "mimeType": "image/png", "data": data}
    config = result_config(tmp_path, "anthropic", page={"content": [first, invalid] if with_first else [invalid]})
    transport = RecordingTransport([
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("page", LOOKUP, key="page"), call("later", LOOKUP, key="page")),
        text_response("anthropic", "Could not read the screenshot."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Inspect the screenshot.", page="allow_once")
    results = dict(result_pairs("anthropic", transport.requests[-1]))
    assert results["page"]["error_code"] == "mcp_protocol_error"
    assert results["later"]["status"] == "skipped"
    if not with_first:
        assert not (agent.session.path / "results.jsonl").exists()
        return
    [path] = (agent.session.path / "artifacts").glob("*.png")
    [entry] = indexed_results(path)
    assert entry["call_id"] == "page" and entry["image_paths"] == [str(path)] and entry["status"] == "error"
    assert path.read_bytes() == base64.b64decode(first["data"])


def screenshot(width: int, height: int, color: str) -> dict[str, str]:
    buffer = BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, "PNG")
    return {"type": "image", "data": base64.b64encode(buffer.getvalue()).decode(), "mimeType": "image/png"}


def native_results(request: httpx.Request) -> dict[str, Any]:
    body = json.loads(request.content)
    if "messages" in body:
        return {
            block["tool_use_id"]: block["content"]
            for message in body["messages"] if isinstance(message["content"], list)
            for block in message["content"] if block["type"] == "tool_result"
        }
    return {
        item["call_id"]: item["output"] for item in body["input"] if item.get("type") == "function_call_output"
    }


def image_bytes(block: dict[str, Any]) -> bytes:
    if block["type"] == "image":
        source = block["source"]
        assert source["type"] == "base64" and source["media_type"] == "image/png"
        return base64.b64decode(source["data"])
    assert block["type"] == "input_image" and block["image_url"].startswith("data:image/png;base64,")
    return base64.b64decode(block["image_url"].split(",", 1)[1])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_screenshots_stay_with_their_call_in_order_across_turns(tmp_path: Path, protocol: str) -> None:
    wide = screenshot(3072, 768, "red")
    small = screenshot(20, 50, "blue")
    config = result_config(tmp_path, protocol, page={
        "content": [
            {"type": "text", "text": "First view"}, wide,
            {"type": "text", "text": "Second view"}, small,
            {"type": "text", "text": "End of page"},
        ],
        "structuredContent": {"title": "Project report"},
    })
    transport = page_transport(protocol, text_response(protocol, "Compared."), text_response(protocol, "Yes."))
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Compare the two views.", page="allow_once")
        await complete_turn(agent, "Did anything change?")
        results = native_results(transport.requests[2])
        assert native_results(transport.requests[3]) == results
        assert list(results) == ["load", "page"] and isinstance(results["load"], str)
        blocks = results["page"]
        prefix = "input_" if protocol == "openai" else ""
        assert [block["type"] for block in blocks] == [prefix + t for t in ("text", "image", "text", "image", "text")]
        assert "First view" in blocks[0]["text"] and "3072x768" in blocks[0]["text"]
        assert "Second view" in blocks[2]["text"] and "End of page" in blocks[4]["text"]
        text = "".join(block.get("text", "") for block in blocks)
        for phrase in ("First view", "Second view", "End of page", "Project report"):
            assert text.count(phrase) == 1
        with Image.open(BytesIO(image_bytes(blocks[1]))) as sent:
            assert sent.size == (2048, 512)
        assert image_bytes(blocks[3]) == base64.b64decode(small["data"])
        result, = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "page"]
        for picture in (wide, small):
            assert picture["data"] not in result.to_json() and picture["data"] not in text
        originals = [part.path for part in result.content if not isinstance(part, str)]
        assert [p.read_bytes() for p in originals] == [base64.b64decode(item["data"]) for item in (wide, small)]
        assert all(str(p) in text for p in originals)
        entry, = indexed_results(*originals)
        assert entry["image_paths"] == [str(p) for p in originals] and "Project report" not in str(entry)
    assert all(p.is_file() for p in originals)
    resumed = RecordingTransport(text_response(protocol, "Reviewed."))
    async with create_agent(replace(config, mcp_servers={}), transport=resumed) as other:
        other.switch_session(agent.session.meta.id)
        await complete_turn(other, "Review the previous result.")
    [request] = resumed.requests
    replay = native_results(request)["page"]
    assert isinstance(replay, str) and all(str(p) in replay for p in originals)
    assert all(picture["data"] not in (agent.session.path / "messages.jsonl").read_text() for picture in (wide, small))


async def test_large_text_cannot_bypass_the_limit_via_an_image_block(tmp_path: Path) -> None:
    rows = ["x" * 80] * 800 + ["hidden-tail"]
    config = result_config(tmp_path, "openai", page={"content": [
        {"type": "text", "text": "Top"}, {"type": "text", "text": json.dumps(rows)},
        screenshot(12, 20, "green"),
    ]})
    transport = page_transport("openai", text_response("openai", "Found it."))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Show the page.", page="allow_once")
        text, picture = native_results(transport.requests[-1])["page"]
        assert picture["type"] == "input_image"
        assert "hidden-tail" not in text["text"] and len(text["text"].encode()) <= 50 * 1024
        preview = json.loads(text["text"])
        assert "Top" in preview["output"] and "12x20" in preview["output"]
        lines = Path(preview["details"]["path"]).read_text(encoding="utf-8").splitlines()
        assert any(line.strip() == '"hidden-tail"' for line in lines)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_text_only_model_gets_a_notice_and_the_original_stays_local(tmp_path: Path, protocol: str) -> None:
    picture = screenshot(32, 16, "red")
    config = result_config(tmp_path, protocol, image_input=False, page={
        "content": [{"type": "text", "text": "A red banner."}, picture],
    })
    transport = page_transport(protocol, text_response(protocol, "Saved."))
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Inspect the banner.", page="allow_once")
        request = transport.requests[-1]
        assert picture["data"].encode() not in request.content
        output = dict(result_pairs(protocol, request))["page"]["output"]
        assert "A red banner." in output and "not sent" in output
        result, = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "page"]
        path, = [part.path for part in result.content if not isinstance(part, str)]
        assert str(path) in output and path.read_bytes() == base64.b64decode(picture["data"])

        # Fill the remaining space using the actual length of the session path.
        at_limit = "A red banner." + "a" * (50 * 1024 - len(result.to_json().encode()))
        (tmp_path / "docs.json").write_text(json.dumps({
            "page": {"content": [{"type": "text", "text": at_limit}, picture]},
        }), encoding="utf-8")
        transport.enqueue(tool_response(protocol, call("next", LOOKUP, key="page")), text_response(protocol, "Saved."))
        await complete_turn(agent, "Check the next banner.", next="allow_once")
        content = native_results(transport.requests[-1])["next"]
        assert len(content.encode()) <= 50 * 1024 and "not sent" in content
        assert json.loads(content)["details"]["truncated_by"] == "bytes"
    assert path.is_file()


@pytest.mark.parametrize("protocol,bound", [("anthropic", False), ("openai", False), ("anthropic", True)])
async def test_history_keeps_recent_screenshots_and_respects_signed_prefixes(
    tmp_path: Path, protocol: str, bound: bool,
) -> None:
    pages = {
        f"view{i}": {"content": [{"type": "text", "text": f"Page {i}."}, screenshot(i, 12, "green")]}
        for i in range(1, 12)
    }
    config = result_config(tmp_path, protocol, image_input=True, **pages)
    if bound:
        config = replace(config, model="claude-opus-5-5")
    calls = [call(name, LOOKUP, key=name) for name in pages]
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")),
        tool_response(protocol, *calls[:8]), text_response(protocol, "First eight."),
        tool_response(protocol, *calls[8:10]), text_response(protocol, "Two more."),
        tool_response(protocol, *calls[10:]), text_response(protocol, "One more."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "First eight.", view1="allow_session")
        events += await complete_turn(agent, "Two more.")
        events += await complete_turn(agent, "One more.")
        results = {e.call_id: e.result for e in events if isinstance(e, ToolFinished)}
        for request, count in zip(transport.requests[2::2], (8, 10, 11), strict=True):
            outputs = native_results(request)
            assert list(outputs) == ["load", *list(pages)[:count]]
            retained = [
                name for name in pages if name in outputs
                and any(block["type"] in {"image", "input_image"} for block in outputs[name])
            ]
            first = 0 if count == 8 or bound else 6
            assert retained == list(pages)[first:count]
        for i, name in enumerate(pages, 1):
            image, = [p for p in results[name].content if not isinstance(p, str)]
            assert image.path.exists()
            text = outputs[name][0]["text"]
            assert f"Page {i}." in text and str(image.path) in text
        if bound:
            before = json.loads(transport.requests[2].content)["messages"]
            after = json.loads(transport.requests[-1].content)["messages"]
            assert after[:len(before)] == before and "tool-signature" in str(after)


@pytest.mark.parametrize("window", [128_000, 32_000])
async def test_tool_details_show_only_recorded_preview_and_original_metadata(tmp_path: Path, window: int) -> None:
    picture = screenshot(64, 32, "blue")
    config = result_config(tmp_path, "anthropic", page={
        "content": [{"type": "text", "text": "Document snapshot"}, picture],
        "structuredContent": {"entries": ["section"] * 6000 + ["outside the preview"]},
    })
    transport = page_transport("anthropic", text_response("anthropic", "Saved."))
    agent = create_agent(replace(config, context_window=window), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(140, 42)) as pilot:
        app.query_one("#prompt", TextArea).text = "Show the document."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        _, view = app.query(ToolCallView).results(ToolCallView)
        assert view.query_one(".tool-preview", Static).content == "└ Truncated · Document snapshot"
        sent = native_results(transport.requests[-1])["page"]
        assert isinstance(sent, str) == (window == 32_000)
        page = json.loads(sent if isinstance(sent, str) else sent[0]["text"])
        path = Path(page["details"]["path"])
        original, = path.parent.glob("*.png")
        raw = base64.b64decode(picture["data"])
        assert original.read_bytes() == raw and "outside the preview" in path.read_text(encoding="utf-8")
        entry, = indexed_results(path, original)
        assert entry["path"] == str(path) and entry["image_paths"] == [str(original)]
        path.write_text("Changed after execution.", encoding="utf-8")
        await pilot.click(view.query_one(".tool-heading"))
        assert view.query_one(".tool-details").display
        text = str(view.query_one(".tool-output", Static).content)
        assert "image/png" in text and f"{len(raw)} bytes" in text and str(original) in text
        assert "Changed after execution." not in text and "outside the preview" not in text
        assert str(path) in str(view.query_one(".tool-result-details", Static).content)
        await pilot.press("enter", "enter")
        assert view.query_one(".tool-output", Static).content == text
        assert len(transport.requests) == 3
        assert sum(m.get("method") == "tools/call" for m in records(tmp_path / "docs")) == 1
    assert path.is_file() and original.read_bytes() == raw
