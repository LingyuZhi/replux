"""A scripted stdio peer. Record the wire messages before answering them."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time


log = Path(sys.argv[1])


def record(**fields: object) -> None:
    with log.open("a", encoding="utf-8") as output:
        print(json.dumps(fields), file=output)


def send(**fields: object) -> None:
    print(json.dumps({"jsonrpc": "2.0", **fields}), flush=True)


args = sys.argv[2:]
if "launcher" in args:
    record(launcher=os.getpid())
    subprocess.run([sys.executable, __file__, str(log), "linger"], check=True)
    sys.exit()
record(pid=os.getpid(), cwd=os.getcwd(), env=dict(os.environ), args=args)
print("server diagnostic", file=sys.stderr, flush=True)
metadata = {"resultType": "complete", "cacheScope": "private", "ttlMs": 0}
info = {"name": "test", "version": "1", "description": "Read project documents."}
legacy = "legacy" in args
if legacy:
    metadata = {}
cancelled_id = None
for line in sys.stdin:
    message = json.loads(line)
    record(**message)
    method = message.get("method")
    if method == "server/discover" and legacy:
        send(id=message["id"], error={"code": -32601, "message": "Method not found"})
        continue
    if method == "server/discover":
        send(id=message["id"], result={
            **metadata, "supportedVersions": ["2026-07-28"],
            "_meta": {"io.modelcontextprotocol/serverInfo": info},
            "capabilities": {} if "no-tools" in args else {"tools": {}},
        })
    elif method == "initialize":
        send(id=message["id"], result={
            "protocolVersion": "unsupported-secret" if "unsupported" in args else "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": info,
        })
    elif method == "tools/list":
        if log.with_suffix(".offline").exists():
            send(id=message["id"], error={"code": -32603, "message": "Service unavailable."})
            continue
        if "catalog" in args:
            tools = json.loads(log.with_suffix(".json").read_text(encoding="utf-8"))
            send(id=message["id"], result={**metadata, "tools": tools})
            continue
        if "slow" in args:
            time.sleep(0.55)
        if "error" in args:
            send(id=message["id"], error={"code": -32603, "message": os.environ["KEY"]})
            continue
        cursor = message.get("params", {}).get("cursor")
        if cursor is not None and ("gate" in args or log.with_suffix(".gate").exists()):
            log.with_suffix(".blocked").touch()
            while not log.with_suffix(".release").exists():
                if select.select([sys.stdin], [], [], 0.01)[0]:
                    break
            if not log.with_suffix(".release").exists():
                continue
        name = "lookup" if cursor is None else "browse"
        if "issues" in args:
            name = "create_issue" if cursor is None else "list_issues"
        page = {**metadata, "tools": [{"name": name, "inputSchema": {"type": "object"}}]}
        if "pages" in args and cursor is None:
            page["nextCursor"] = "opaque token"
            send(method="notifications/tools/list_changed")
            send(id="unrelated", result={**metadata, "tools": [{"name": "unrelated"}]})
        send(id=message["id"], result=page)
        if log.with_suffix(".exit").exists():
            sys.exit()
        if "pause-input" in args:
            while not log.with_suffix(".release").exists():
                time.sleep(0.01)
    elif method == "tools/call":
        arguments = message["params"]["arguments"]
        if "issues" in args:
            issues = log.with_suffix(".issues")
            if message["params"]["name"] == "create_issue":
                with issues.open("a", encoding="utf-8") as output:
                    print(arguments["title"], file=output)
                sys.exit()
            text = issues.read_text(encoding="utf-8") if issues.exists() else "No issues."
            send(id=message["id"], result={**metadata, "content": [{"type": "text", "text": text}]})
            continue
        if "outcomes" in args:
            if cancelled_id is not None:
                send(id=cancelled_id, result=[])
                cancelled_id = None
            query = arguments.get("query")
            if query == "ambiguous":
                send(id=message["id"], result={
                    **metadata, "isError": True,
                    "content": [{"type": "text", "text": "Specify the project name."}],
                })
                continue
            if query == "structured":
                send(id=message["id"], result={
                    **metadata, "isError": True, "content": [],
                    "structuredContent": {"message": "Specify a repository.", "key": os.environ["KEY"]},
                })
                continue
            if query == "explanation":
                send(id=message["id"], result={
                    **metadata, "isError": True, "content": [{"type": "text", "text": "Lookup failed."}],
                    "structuredContent": {"reason": "Add a project ID.", "keys": [os.environ["KEY"]]},
                })
                continue
            if query == "parse":
                send(id=None, error={"code": -32700, "message": "Invalid escape in query."})
                continue
            if query in ("limit", "quota"):
                send(id=message["id"], error={
                    "code": -32000 if query == "limit" else -32001, "message": "Request quota exceeded.",
                })
                continue
            if query == "invalid":
                send(id=message["id"], error={
                    "code": -32602, "message": f"Use a numeric issue ID. Key: {os.environ['KEY']}",
                    "data": {"reason": "Supply the number without a prefix.", "key": os.environ["KEY"]},
                })
                continue
            if query == "malformed":
                send(id=message["id"], result={**metadata, "content": [{"type": "text"}]})
                continue
            if query == "bad-envelope":
                send(id=message["id"], result=[])
                continue
            if query == "bad-json":
                print("{", flush=True)
                continue
            if query == "disconnect":
                sys.exit()
            if query == "pending":
                log.with_suffix(".blocked").touch()
                continue
        if "results" in args:
            results = json.loads(log.with_suffix(".json").read_text(encoding="utf-8"))
            send(id=message["id"], result={**metadata, **results[arguments["key"]]})
            continue
        text = json.dumps(arguments)
        send(id="unrelated", result={**metadata, "content": [{"type": "text", "text": "unrelated result"}]})
        send(id=message["id"], result={**metadata, "content": [{"type": "text", "text": text}]})
    elif method == "notifications/cancelled" and "outcomes" in args:
        cancelled_id = message["params"]["requestId"]
record(eof=True)
if "linger" in args:
    time.sleep(4)
