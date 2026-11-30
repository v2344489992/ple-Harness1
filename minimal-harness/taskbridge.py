"""Serve-protocol plumbing for a PLEBench harness (Protocol Version 1).

Provides the WebSocket server, one `Session` per task, and an `MCPClient` for
the task's MCP servers:

    import taskbridge

    async def solve(session):
        result = await session.exec("ls -la")
        ...
        return "Wrote /app/output/report.md: ..."

    taskbridge.run(solve)

Uses only the Python standard library plus `websockets`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import math
import os
import re
import secrets
import signal
import sys
import time
import urllib.parse
from typing import Any

from websockets.asyncio.server import serve as _ws_serve
from websockets.exceptions import ConnectionClosed

# Limits the evaluator enforces (Protocol Version 1).
MAX_FRAME = 16 << 20  # 16 MiB per message
MAX_HTTP_BYTES = 10_000_000
MAX_WRITE_BYTES = 10_000_000
MAX_TIMEOUT_SEC = 600
HTTP_METHODS = ("GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS")

# This file's own limits.
MAX_FINAL_CHARS = 1_000_000
WRITE_CHUNK = 4 << 20
MAX_LINE = 32 << 20
MAX_HEAD = 64 << 10
MAX_BODY = 64 << 20


class Cancelled(Exception):
    """Raised when the evaluator cancels the task or closes the connection."""


class TaskError(Exception):
    """Raised when the evaluator returns `ok: false` or a request is invalid."""


class Session:
    """One task session; requests may run concurrently and await their results."""

    def __init__(self, ws: Any, task: dict[str, Any]):
        self.ws = ws
        self.task = task
        self.instruction: str = task["instruction"]
        self.workdir: str = task.get("workdir") or "/"
        limits = task.get("limits")
        servers = task.get("mcp_servers")
        self.limits: dict[str, Any] = limits if isinstance(limits, dict) else {}
        self.mcp_servers: list[dict[str, Any]] = (
            [s for s in servers if isinstance(s, dict)]
            if isinstance(servers, list)
            else []
        )
        budget = self.limits.get("agent_timeout_sec")
        self.deadline = (
            time.monotonic() + budget
            if isinstance(budget, (int, float)) and budget > 0
            else None
        )
        self.final_message = ""
        self.cancelled = asyncio.Event()
        self._ids = itertools.count(1)
        self._waiting: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    def time_left(self) -> float | None:
        """Returns remaining seconds before the task deadline, or `None`."""
        return None if self.deadline is None else self.deadline - time.monotonic()

    async def send(self, message: dict[str, Any]) -> None:
        """Serializes `message` and sends it over the WebSocket."""
        await self._send(_frame(message))

    async def _send(self, frame: str) -> None:
        """Sends a pre-serialized JSON frame over the WebSocket under a lock."""
        async with self._lock:
            await self.ws.send(frame)

    async def _read(self) -> None:
        """Reads evaluator frames and dispatches results to waiting futures."""
        try:
            async for frame in self.ws:
                try:
                    msg = json.loads(frame)
                except ValueError:
                    msg = None
                if not isinstance(msg, dict):
                    continue
                rid = msg.get("id")
                if (
                    msg.get("type") == "result"
                    and isinstance(rid, str)
                    and rid in self._waiting
                ):
                    future = self._waiting.pop(rid)
                    if not future.done():
                        future.set_result(msg)
                elif msg.get("type") == "cancel":
                    break
        except ConnectionClosed:
            pass
        except Exception as exc:
            print(
                f"taskbridge: stopped reading: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            self.cancelled.set()
            for future in self._waiting.values():
                if not future.done():
                    future.set_exception(Cancelled())
            self._waiting.clear()

    async def request(self, kind: str, **fields: Any) -> dict[str, Any]:
        """Sends one protocol request and awaits its matching result frame."""
        if self.cancelled.is_set():
            raise Cancelled()
        rid = str(next(self._ids))
        message = {
            "type": kind,
            "id": rid,
            **{k: v for k, v in fields.items() if v is not None},
        }
        frame = _frame(message)
        future = asyncio.get_running_loop().create_future()
        self._waiting[rid] = future
        try:
            try:
                await self._send(frame)
            except ConnectionClosed:
                self.cancelled.set()
                raise Cancelled() from None
            return await future
        finally:
            self._waiting.pop(rid, None)

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        """Runs `bash -c command` inside the task container in `workdir`."""
        result = await self.request(
            "exec",
            command=_text("exec: the command", command),
            timeout_sec=_seconds(timeout_sec),
        )
        if not result.get("ok", True):
            raise TaskError(result.get("error"))
        return result

    async def read_file(self, path: str) -> bytes:
        """Reads the entire contents of `path` from the task container."""
        result = await self.read_result(path)
        if not result.get("ok"):
            raise TaskError(result.get("error"))
        if result.get("truncated"):
            raise TaskError(
                f"{path} is {result.get('size')} bytes, over the 10 MB limit"
            )
        return base64.b64decode(result["content_b64"])

    async def read_result(self, path: str) -> dict[str, Any]:
        """Sends a `read_file` request and returns the raw evaluator result."""
        return await self.request("read_file", path=_text("read_file: the path", path))

    async def write_file(
        self, path: str, data: bytes | str, append: bool = False
    ) -> int:
        """Writes `data` to `path` in the task container in `WRITE_CHUNK` parts."""
        path = _text("write_file: the path", path)
        if not isinstance(data, (bytes, bytearray, str)):
            raise TaskError("write_file: the data is bytes or text")
        data = data.encode() if isinstance(data, str) else bytes(data)
        size = 0
        for start in range(0, max(len(data), 1), WRITE_CHUNK):
            chunk = data[start : start + WRITE_CHUNK]
            result = await self.request(
                "write_file",
                path=path,
                append=bool(append) or start > 0,
                content_b64=base64.b64encode(chunk).decode(),
            )
            if not result.get("ok"):
                raise TaskError(result.get("error"))
            size = result.get("size", size)
        return size

    async def http(
        self,
        url: str,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        timeout_sec: int = 120,
    ) -> dict[str, Any]:
        """Performs an HTTP request inside the task container to an MCP server."""
        url = _text("http: the url", url)
        if not mcp_allows(url, self.mcp_servers):
            raise TaskError(
                f"http: {url} is not one of the task's MCP servers"
            )
        method = str(method or "GET").upper()
        if method not in HTTP_METHODS:
            raise TaskError(f"http: the method is one of {', '.join(HTTP_METHODS)}")
        headers = headers or {}
        if not isinstance(headers, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
        ):
            raise TaskError("http: the headers are names and values, as text")
        if not isinstance(body, (bytes, bytearray)):
            raise TaskError("http: the body is bytes")
        if len(body) > MAX_HTTP_BYTES:
            raise TaskError(
                f"http: the body is {len(body)} bytes, over the {MAX_HTTP_BYTES} limit"
            )
        result = await self.request(
            "http",
            url=url,
            method=method,
            headers=headers,
            timeout_sec=_seconds(timeout_sec),
            body_b64=base64.b64encode(body).decode(),
        )
        if not result.get("ok", True):
            raise TaskError(result.get("error"))
        return {
            "status": result["status"],
            "headers": result.get("headers") or {},
            "body": base64.b64decode(result.get("body_b64") or ""),
            "truncated": bool(result.get("truncated")),
        }

    async def log(self, text: str) -> None:
        """Sends a progress log message (up to 20,000 characters) to the evaluator."""
        with contextlib.suppress(ConnectionClosed):
            await self.send({"type": "log", "text": text[:20000]})

    async def usage(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        """Reports token usage for a model call to the evaluator."""
        with contextlib.suppress(ConnectionClosed):
            await self.send({
                "type": "usage",
                "model": model,
                "input_tokens": positive_int(input_tokens, 0),
                "output_tokens": positive_int(output_tokens, 0),
                "cache_read_tokens": positive_int(cache_read_tokens, 0),
            })


def _frame(message: dict[str, Any]) -> str:
    """Serializes `message` as JSON and checks that it fits within `MAX_FRAME`."""
    frame = json.dumps(message)
    if len(frame) > MAX_FRAME:
        hint = (
            "write a long script with write_file and run that"
            if message.get("type") == "exec"
            else "send less"
        )
        raise TaskError(
            f"{message.get('type')}: the message is {len(frame)} bytes, over the "
            f"protocol's {MAX_FRAME >> 20} MiB; {hint}"
        )
    return frame


def _final(text: str) -> str:
    """Truncates `text` to `MAX_FINAL_CHARS` so `done` fits in one frame."""
    if len(text) <= MAX_FINAL_CHARS:
        return text
    return text[:MAX_FINAL_CHARS] + "\n[... the rest of this message was cut]"


def _text(what: str, value: Any) -> str:
    """Validates that `value` is a non-empty UTF-8 string without NUL bytes."""
    if not isinstance(value, str) or not value:
        raise TaskError(f"{what} is empty or not text")
    if "\x00" in value:
        raise TaskError(f"{what} holds a NUL byte")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise TaskError(f"{what} is not valid UTF-8 (an unpaired surrogate)") from None
    return value


def _seconds(value: Any) -> int:
    """Clamps a timeout value to `1..MAX_TIMEOUT_SEC` (or `120` when `None`)."""
    if value is None:
        return 120
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        raise TaskError("timeout_sec is a number of seconds")
    return min(max(1, int(value)), MAX_TIMEOUT_SEC)


def positive_int(value: Any, default: int = 0) -> int:
    """Returns `value` as a non-negative integer, or `default`."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return v if v >= 0 else default


def mcp_allows(url: str, servers: list[dict[str, Any]]) -> bool:
    """Checks whether `url` is permitted by the evaluator's MCP server rules."""
    try:
        path = urllib.parse.urlsplit(url).path
    except ValueError:
        return False
    decoded = urllib.parse.unquote(path)
    if (
        "%2f" in path.lower()
        or "%5c" in path.lower()
        or "\\" in path
        or ";" in decoded
        or {".", ".."} & set(decoded.split("/"))
    ):
        return False
    for server in servers:
        base = str(server.get("url") or "")
        if base and (
            url == base
            or ("?" not in base and url.startswith(base + "?"))
            or url.startswith(base.rstrip("/") + "/")
        ):
            return True
    return False


async def _session(ws: Any, handler: Any) -> None:
    """Handles a single evaluator WebSocket connection from `task` to `done`."""
    try:
        task = json.loads(await ws.recv())
    except ConnectionClosed:
        return
    except ValueError:
        task = None
    if (
        not isinstance(task, dict)
        or task.get("type") != "task"
        or not isinstance(task.get("instruction"), str)
    ):
        with contextlib.suppress(ConnectionClosed):
            await ws.send(
                json.dumps(
                    {"type": "error", "message": "expected a task message first"}
                )
            )
        return
    session = Session(ws, task)
    reader = asyncio.create_task(session._read())
    work = asyncio.create_task(handler(session))
    stop = asyncio.create_task(session.cancelled.wait())
    try:
        done, _ = await asyncio.wait(
            {work, stop}, return_when=asyncio.FIRST_COMPLETED
        )
        exc = (
            work.exception()
            if work in done and not work.cancelled()
            else Cancelled()
        )
        if exc is None:
            answer = work.result()
            await session.send({
                "type": "done",
                "final_message": _final(
                    answer
                    if isinstance(answer, str) and answer
                    else session.final_message
                ),
            })
        elif not isinstance(exc, Cancelled):
            print(
                f"harness error: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if session.final_message:
                await session.log(
                    f"harness error after its summary: {type(exc).__name__}: {exc}"[
                        :2000
                    ]
                )
                await session.send(
                    {"type": "done", "final_message": _final(session.final_message)}
                )
            else:
                await session.send(
                    {"type": "error", "message": f"{type(exc).__name__}: {exc}"[:2000]}
                )
        else:
            await asyncio.wait({work}, timeout=2)
            if not work.done():
                work.cancel()
                await asyncio.wait({work}, timeout=6)
            answer = (
                work.result()
                if work.done() and not work.cancelled() and work.exception() is None
                else None
            )
            final = (
                answer
                if isinstance(answer, str) and answer
                else session.final_message
            )
            await session.send({
                "type": "done",
                "final_message": _final(final or "(stopped: time is up)"),
            })
    except ConnectionClosed:
        pass
    finally:
        for t in (work, stop, reader):
            t.cancel()


async def serve_forever(handler: Any, port: int | None = None) -> None:
    """Listens for evaluator WebSocket connections on `port` indefinitely."""
    port = int(port or os.environ.get("PORT", 8765))

    async def on_connect(ws):
        await _session(ws, handler)

    async with _ws_serve(
        on_connect, "0.0.0.0", port, max_size=MAX_FRAME, ping_interval=None
    ):
        print(f"listening on {port}", flush=True)
        await asyncio.Future()


def run(handler: Any, port: int | None = None) -> None:
    """Serves `handler(session)` on `$PORT` until interrupted."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve_forever(handler, port))


class MCPError(RuntimeError):
    """Raised when an MCP server returns an HTTP/JSON-RPC error or bad reply."""


class MCPClient:
    """Streamable-HTTP MCP client calling a task's MCP server via `Session.http`."""

    VERSION = "2025-06-18"

    def __init__(
        self,
        session: Session,
        url: str,
        *,
        client: str = "harness",
        timeout_sec: int = 300,
    ):
        self.session, self.url, self.client, self.timeout_sec = (
            session,
            url,
            client,
            timeout_sec,
        )
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        self._ids = itertools.count(1)

    async def rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        notify: bool = False,
    ) -> dict[str, Any] | None:
        """Sends a JSON-RPC request or notification to the MCP server."""
        message = {
            "jsonrpc": "2.0",
            "method": method,
            **({"params": params} if params is not None else {}),
        }
        if not notify:
            message["id"] = next(self._ids)
        reply = await self.session.http(
            self.url,
            "POST",
            dict(self.headers),
            json.dumps(message).encode(),
            timeout_sec=self.timeout_sec,
        )
        if reply.get("truncated"):
            raise MCPError(f"{method}: the answer is larger than the protocol carries")
        for key, value in reply["headers"].items():
            if key.lower() == "mcp-session-id":
                self.headers["Mcp-Session-Id"] = value
        if notify:
            return None
        body = reply["body"].decode("utf-8", "replace")
        if reply["status"] >= 400:
            raise MCPError(f"{method}: HTTP {reply['status']}: {body[:300]!r}")
        for answer in self.messages(body):
            if answer.get("id") == message["id"]:
                if "error" in answer:
                    raise MCPError(f"{method}: {answer['error']}")
                return (
                    answer["result"] if isinstance(answer.get("result"), dict) else {}
                )
        raise MCPError(f"{method}: no answer in {body[:300]!r}")

    @staticmethod
    def messages(body: str) -> list[dict[str, Any]]:
        """Extracts JSON-RPC message objects from a JSON or SSE response body."""
        text = body.strip()
        if text.startswith(("{", "[")):
            chunks = [text]
        else:
            chunks = [
                "\n".join(
                    line[5:].lstrip()
                    for line in block.splitlines()
                    if line.startswith("data:")
                )
                for block in re.split(r"\r?\n\r?\n", text)
            ]
        found = []
        for chunk in filter(None, chunks):
            try:
                data = json.loads(chunk)
            except ValueError:
                continue
            found += [
                m
                for m in (data if isinstance(data, list) else [data])
                if isinstance(m, dict)
            ]
        return found

    async def initialize(self) -> dict[str, Any]:
        """Performs the MCP `initialize` handshake and records the protocol version."""
        result = await self.rpc(
            "initialize",
            {
                "protocolVersion": self.VERSION,
                "capabilities": {},
                "clientInfo": {"name": self.client, "version": "1.0"},
            },
        )
        version = result.get("protocolVersion")
        self.headers["MCP-Protocol-Version"] = (
            version if isinstance(version, str) and version else self.VERSION
        )
        await self.rpc("notifications/initialized", notify=True)
        return result

    async def list_tools(self, max_pages: int = 100) -> list[dict[str, Any]]:
        """Lists all named tools exposed by the MCP server across paginated results."""
        tools, cursor = [], None
        for _ in range(max_pages):
            page = await self.rpc("tools/list", {"cursor": cursor} if cursor else {})
            found = page.get("tools") if isinstance(page.get("tools"), list) else []
            tools += [
                {
                    **t,
                    "description": str(t.get("description") or ""),
                    "inputSchema": (
                        t["inputSchema"]
                        if isinstance(t.get("inputSchema"), dict)
                        else {}
                    ),
                }
                for t in found
                if isinstance(t, dict)
                and isinstance(t.get("name"), str)
                and t["name"]
            ]
            cursor = page.get("nextCursor")
            if not cursor:
                break
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Invokes tool `name` on the MCP server with `arguments`."""
        return await self.rpc("tools/call", {"name": name, "arguments": arguments})


def time_share(total: float | None, divisor: int) -> float:
    """Returns `total / divisor` when `total` is not `None`, else a large value."""
    return total / divisor if total is not None else 1e9