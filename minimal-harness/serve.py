"""Minimal tool-calling harness for any OpenAI-compatible model endpoint.

Connects to MODEL_BASE_URL using MODEL_API_KEY and MODEL_NAME.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "16000"))
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "90000"))
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "high")
FINISH_MARGIN_SEC = 180

_client: openai.AsyncOpenAI | None = None


def get_client() -> openai.AsyncOpenAI:
    """Returns a lazily-initialized OpenAI client (allows import without credentials)."""
    global _client
    if _client is None:
        _client = openai.AsyncOpenAI(
            base_url=os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            api_key=os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            max_retries=0,
            timeout=1800,
        )
    return _client

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
- Work in small, verified steps. Compute numbers with code rather than by hand, and check units.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then \
improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the \
container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) \
and the key results. That answer is graded together with your files."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""

TOOL_RESULT_CHARS = 30_000
KEEP_RECENT_RESULTS = 12
RETRY_WAITS = (5, 15, 30, 60, 120)


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
    """Builds an OpenAI function-tool definition dictionary."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": "Stop the command after this many seconds (default 120).",
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": "Add to the end of the file instead (write a large file in parts).",
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]

MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
    """Truncates `text` in the middle if it exceeds `limit` characters."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return (
        f"{text[:head]}\n[... {len(text) - limit} characters cut"
        f" ...]\n{text[-(limit - head):]}"
    )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
    """Parses a tool call's arguments into a dict or returns an error string."""
    try:
        args = json.loads(call["arguments"] or "{}")
        if not isinstance(args, dict):
            raise ValueError("the arguments must be a JSON object")
        call["arguments"] = json.dumps(args, ensure_ascii=False)
        return args
    except ValueError as exc:
        call["arguments"] = "{}"
        return (
            f"error: the arguments are not a valid JSON object ({exc}); send the"
            " call again"
        )


class Reply:
    """Accumulates a streamed chat-completion response and its tool calls."""

    def __init__(self):
        self.text = ""
        self.reasoning = ""
        self.calls: dict[int, dict[str, Any]] = {}
        self.usage = None
        self.finish = None
        self.extra = {}

    def add_call(self, part: Any) -> None:
        """Adds one streamed tool-call delta to the accumulated calls."""
        index = getattr(part, "index", None)
        call_id = getattr(part, "id", None) or ""
        function = getattr(part, "function", None)
        name = (getattr(function, "name", None) or "") if function else ""

        key = None
        if index is not None:
            key = next((k for k, v in self.calls.items() if v.get("_index") == index), None)
        if key is None and call_id:
            key = next((k for k, v in self.calls.items() if v.get("id") == call_id), None)

        if key is None:
            key = len(self.calls)
            self.calls[key] = {
                "id": "",
                "name": "",
                "arguments": "",
                "_index": index,
            }

        call = self.calls[key]
        call["id"] = call["id"] or call_id
        call["name"] = call["name"] or name
        if function:
            call["arguments"] += getattr(function, "arguments", None) or ""

    def message(self) -> dict[str, Any]:
        """Builds the assistant message dict for the conversation history."""
        message = {"role": "assistant", "content": self.text or None}
        if self.calls:
            message["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": c["arguments"],
                    },
                }
                for c in self.calls.values()
            ]
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return message


class OutOfTime(Exception):
    """Raised when retrying a failed model call would exceed the time budget."""


class StreamCut(Exception):
    """Raised when an SSE stream ends before reporting a finish reason."""


class Agent:
    """Manages the conversation, tool execution, and context compaction loop."""

    def __init__(self, session: taskbridge.Session):
        self.session = session
        self.tools = list(TOOLS)
        self.mcp: dict[str, tuple[taskbridge.MCPClient, dict[str, Any]]] = {}
        self.messages: list[dict[str, Any]] = []
        self.prompt_tokens = 0
        self.output_ceiling = MAX_OUTPUT_TOKENS
        self.max_output = self.output_ceiling
        self.token_limit = "max_completion_tokens"
        self.effort = {"reasoning_effort": REASONING_EFFORT}
        self.finish_margin = FINISH_MARGIN_SEC

    async def run(self) -> str:
        """Runs the agent tool-calling loop until the task is complete."""
        mcp = await self.connect_mcp()
        left = self.session.time_left()
        self.finish_margin = (
            FINISH_MARGIN_SEC
            if left is None
            else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
        )
        self.messages = [
            {
                "role": "system",
                "content": SYSTEM.format(
                    workdir=self.session.workdir,
                    mcp=mcp,
                    minutes=int(left / 60) if left else "unlimited",
                ),
            },
            {"role": "user", "content": self.session.instruction},
        ]

        while True:
            left = self.session.time_left()
            if left is not None and left < self.finish_margin:
                return await self.finish("Time is almost up.")

            reply = await self.complete()
            if reply.text or reply.calls:
                self.messages.append(reply.message())

            if not reply.calls:
                if reply.text and reply.finish == "length":
                    self.messages.append({
                        "role": "user",
                        "content": (
                            f"Your reply was cut off at the {self.max_output}-token"
                            " output limit. Continue where it stopped, and put long"
                            " content in files with write_file rather than in a reply."
                        ),
                    })
                    continue
                return reply.text or self.session.final_message

            for call, args in zip(reply.calls.values(), [parse_arguments(c) for c in reply.calls.values()]):
                result = (
                    await self.run_tool(call["name"], args)
                    if isinstance(args, dict)
                    else args
                )
                self.messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": result}
                )

            if self.prompt_tokens > COMPACT_AT_TOKENS:
                await self.compact()

    async def finish(self, why: str) -> str:
        """Prompts the model for a final summary without tools when time is up."""
        self.messages.append({
            "role": "user",
            "content": (
                f"{why} Stop working now and answer with your final "
                "summary: what you delivered, where, and the key results."
            ),
        })
        left = self.session.time_left()
        reserve = 0 if left is None else left - max(5, taskbridge.time_share(left, 30))
        try:
            text = (
                await self.complete(tool_choice="none", reserve=reserve)
            ).text
        except (StreamCut, openai.OpenAIError, OutOfTime):
            text = ""
        return text or self.session.final_message

    async def connect_mcp(self) -> str:
        """Connects to the task's MCP servers and registers their tools."""
        for spec in self.session.mcp_servers:
            server = taskbridge.MCPClient(self.session, spec["url"], client="minimal-harness")
            try:
                await server.initialize()
            except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
                await self.session.log(f"MCP server {spec['name']} unavailable: {exc}")
                continue
            tools = await server.list_tools()
            for t in tools:
                name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{spec['name']}__{t['name']}")
                self.mcp[name] = (server, t)
            await self.session.log(f"MCP server {spec['name']}: {len(tools)} tools")

        if not self.mcp:
            return ""

        functions = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": (t.get("description") or t["name"])[:1024],
                    "parameters": (
                        {
                            k: v
                            for k, v in (t.get("inputSchema") or {}).items()
                            if k != "$schema"
                        }
                        or {"type": "object", "properties": {}}
                    ),
                },
            }
            for name, (_, t) in self.mcp.items()
        ]
        if len(json.dumps(functions)) <= 40_000 and len(self.tools) + len(functions) <= 128:
            self.tools += functions
            return MCP_DIRECT

        self.tools += MCP_TOOLS
        servers: dict[str, list[str]] = {}
        for name, (server, _) in self.mcp.items():
            servers.setdefault(server.url, []).append(name)
        return MCP_CATALOG.format(
            catalog="\n".join(
                f"{s}: {', '.join(names)}" for s, names in servers.items()
            )
        )

    def find_mcp(self, query: str) -> str:
        """Finds MCP tools matching `query` and formats their schemas."""
        words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

        def score(item):
            name, (_, t) = item
            text = f"{name} {t.get('description') or ''}".lower()
            return (
                (query == name) * 100
                + sum(w in name.lower() for w in words) * 3
                + sum(w in text for w in words)
            )

        best = [
            item
            for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
            if score(item) > 0
        ]
        if not best:
            return (
                f"no tool matches {query!r}; the names are listed in the system"
                " prompt"
            )
        found = [
            f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
            f" {json.dumps(t.get('inputSchema') or {})}"
            for name, (_, t) in best
        ]
        while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
            found.pop()
        return "\n\n".join(found)

    async def complete(
        self,
        tool_choice: str = "auto",
        reserve: float | None = None,
    ) -> Reply:
        """Streams one model completion with retries."""
        reserve = self.finish_margin if reserve is None else reserve
        waits = iter(RETRY_WAITS)

        while True:
            try:
                reply = await self.stream(self.messages, tool_choice, reserve)
                if reply.finish is None:
                    raise StreamCut("the stream ended without a finish reason")
                await self.record(reply)
                return reply
            except openai.APIStatusError as exc:
                if exc.status_code == 400 and await self.remedy(str(exc)):
                    continue
                if exc.status_code not in (408, 409, 429) and exc.status_code < 500:
                    raise
                failure = exc
                await self.session.log(f"model call failed (status {exc.status_code}): {exc}")
            except (openai.APIError, StreamCut) as exc:
                failure = exc
                await self.session.log(f"model call failed: {exc}")

            wait = next(waits, None)
            if wait is None:
                raise failure
            left = self.session.time_left()
            if left is not None and left - wait < reserve:
                await self.session.log(
                    f"model call failed; no time left to wait {wait}s"
                )
                raise OutOfTime() from failure
            await self.session.log(f"model call failed; again in {wait}s")
            await asyncio.sleep(wait)

    async def remedy(self, error: str) -> bool:
        """Adjusts request parameters for the next call after a bad request."""
        if "context" in error.lower() or "length" in error.lower() or "token" in error.lower():
            # Try compaction first
            return await self.compact(force=True)
        return False

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_choice: str,
        reserve: float,
    ) -> Reply:
        """Streams a single chat completion call."""
        left = self.session.time_left()
        self.max_output = min(self.output_ceiling, left * 1000 if left else self.output_ceiling)
        reply = Reply()

        async def read():
            stream = await get_client().chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=self.tools,
                tool_choice=tool_choice,
                stream=True,
                stream_options={"include_usage": True},
                **self.effort,
                **{self.token_limit: self.max_output},
            )
            async for chunk in stream:
                reply.usage = chunk.usage or reply.usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reply.finish = chunk.choices[0].finish_reason or reply.finish
                reply.text += delta.content or ""
                reply.reasoning += (
                    getattr(delta, "reasoning_content", None)
                    or getattr(delta, "reasoning", None)
                    or ""
                )
                for part in delta.tool_calls or []:
                    reply.add_call(part)

        try:
            await asyncio.wait_for(read(), None if left is None else left - reserve)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise StreamCut() from None

        for n, call in reply.calls.items():
            call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
        return reply

    async def record(self, reply: Reply) -> None:
        """Updates prompt_tokens from reply and reports token usage."""
        if reply.usage is None:
            self.prompt_tokens = self.estimate_prompt_tokens()
            return
        self.prompt_tokens = reply.usage.prompt_tokens or 0
        await self.report(reply)

    async def report(self, reply: Reply) -> None:
        """Reports token usage from reply to the evaluator session."""
        usage = reply.usage
        if usage is None:
            return
        cached = (
            getattr(
                getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
            )
            or 0
        )
        await self.session.usage(
            MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
        )

    async def run_tool(self, name: str, args: dict[str, Any]) -> str:
        """Dispatches a tool call by name and returns its clipped text output."""
        await self.session.log(f"{name} {json.dumps(args)[:400]}")
        try:
            if name == "mcp_call":
                name = str(args.get("tool", ""))
                args = args.get("arguments") or {}
                args = json.loads(args) if isinstance(args, str) else args
                if name not in self.mcp:
                    return f"error: no tool named {name!r}; use mcp_find"
            if name in self.mcp:
                server, t = self.mcp[name]
                result = await server.call_tool(t["name"], args)
                return clip(json.dumps(result) if not isinstance(result, str) else result)
            if name == "mcp_find":
                return self.find_mcp(str(args.get("query", "")))
            handler = {
                "bash": self.bash,
                "read_file": self.read_file,
                "write_file": self.write_file,
                "edit_file": self.edit_file,
            }.get(name)
            return (
                clip(await handler(**args))
                if handler
                else f"error: there is no tool named {name}"
            )
        except taskbridge.TaskError as exc:
            return f"error: {exc}"
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            return f"error: {type(exc).__name__}: {exc}"

    def path(self, path: str) -> str:
        """Resolves path relative to workdir if not absolute."""
        return path if path.startswith("/") else os.path.join(self.session.workdir, path)

    async def bash(self, command: str, timeout_sec: int = 120) -> str:
        """Executes command with bash in the task container."""
        cap = int(self.session.limits.get("exec_timeout_sec") or 600)
        left = self.session.time_left()
        if left is not None:
            cap = min(cap, max(1, int(left - self.finish_margin)))
        result = await self.session.exec(
            command, taskbridge.positive_int(timeout_sec, 120, cap)
        )
        note = " (timed out)" if result.get("timed_out") else ""
        return (
            "exit code"
            f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
        )

    async def read_file(self, path: str) -> str:
        """Reads a UTF-8 text file from path in the task container."""
        data = await self.session.read_file(self.path(path))
        if b"\0" in data[:8192]:
            return (
                f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
                " (python3, unzip -l, ...)"
            )
        return data.decode("utf-8", "replace") or "(empty file)"

    async def write_file(
        self, path: str, content: str, append: bool = False
    ) -> str:
        """Writes or appends content to path in the task container."""
        size = await self.session.write_file(
            self.path(path), content, append=bool(append)
        )
        return f"{path} now holds {size} bytes"

    async def edit_file(
        self, path: str, old_text: str, new_text: str, replace_all: bool = False
    ) -> str:
        """Replaces old_text with new_text in path inside the task container."""
        text = (await self.session.read_file(self.path(path))).decode("utf-8")
        count = text.count(old_text) if old_text else 0
        if count == 0:
            return f"error: old_text was not found in {path}"
        if count > 1 and not replace_all:
            return (
                f"error: old_text occurs {count} times in {path}; add context to make"
                " it unique, or set replace_all"
            )
        await self.session.write_file(
            self.path(path),
            text.replace(old_text, new_text, -1 if replace_all else 1),
        )
        return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

    def unread(self) -> list[dict[str, Any]]:
        """Returns tool result messages appended after the last assistant turn."""
        last = max(
            (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
            default=0,
        )
        return [m for m in self.messages[last:] if m["role"] == "tool"]

    async def compact(self, force: bool = False) -> bool:
        """Compacts conversation history without modifying unread tool results."""
        unread = {id(m) for m in self.unread()}
        results = [
            (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
        ]
        cuts, size = [], max(
            self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
        )
        for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
            if force and self.prompt_tokens <= COMPACT_AT_TOKENS:
                break
            if len(m["content"]) > 600 and id(m) not in unread:
                size -= (len(m["content"]) - 400) // 4
                m["content"] = (
                    m["content"][:400]
                    + "\n[... removed to save context; run the tool again if needed"
                    " ...]"
                )
                cuts.append(n)
        if cuts:
            await self.session.log(f"context: cut {len(cuts)} old tool results")
            self.prompt_tokens = self.estimate_prompt_tokens()
            return True
        return False

    def estimate_prompt_tokens(self) -> int:
        """Estimates prompt token count at four JSON characters per token."""
        return sum(len(json.dumps(m)) for m in self.messages) // 4


async def solve(session: taskbridge.Session) -> str:
    """Runs Agent on session and returns the final answer."""
    print(
        f"task: workdir {session.workdir}, model {MODEL},"
        f" {len(session.mcp_servers)} MCP server(s)",
        file=sys.stderr,
    )
    return await Agent(session).run()


if __name__ == "__main__":
    taskbridge.run(solve)