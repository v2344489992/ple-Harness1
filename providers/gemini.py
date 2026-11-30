"""Google Gemini generateContent adapter."""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import errors, types
import httpx

import config
from providers.common import (
    call_delta,
    normalize_error,
    openai_tools,
    token_usage,
)


def _contents(history: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
  system = ""
  contents: list[dict[str, Any]] = []
  call_names: dict[str, str] = {}
  for message in history:
    role = message.get("role")
    if role == "system":
      system = str(message.get("content") or "")
    elif role == "tool":
      tool_id = message.get("tool_call_id", "")
      tool_name = call_names.get(tool_id, tool_id)
      part = {
          "functionResponse": {
              "name": tool_name,
              "response": {"result": message.get("content", "")},
          }
      }
      if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"].append(part)
      else:
        contents.append({"role": "user", "parts": [part]})
    elif role in ("user", "assistant"):
      parts: list[dict[str, Any]] = []
      if message.get("content"):
        parts.append({"text": message["content"]})
      for call in message.get("tool_calls", []):
        function = call.get("function", {})
        call_names[call.get("id", "")] = function.get("name", "")
        try:
          args = json.loads(function.get("arguments") or "{}")
        except ValueError:
          args = {}
        part: dict[str, Any] = {
            "functionCall": {
                "name": function.get("name", ""),
                "args": args,
            }
        }
        signature = function.get("thought_signature")
        if signature:
          part["thoughtSignature"] = signature
        parts.append(part)
      if parts:
        contents.append({
            "role": "model" if role == "assistant" else "user",
            "parts": parts,
        })
  return system, contents


def _tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
  declarations = [
      {
          "name": tool.get("name", ""),
          "description": tool.get("description", ""),
          "parameters": tool.get("parameters") or {
              "type": "object",
              "properties": {},
          },
      }
      for tool in openai_tools(tools)
  ]
  return [{"function_declarations": declarations}] if declarations else []


async def stream(
    reply: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str,
    max_tokens: int,
    effort: str,
) -> None:
  """Streams a Gemini response and converts it to the shared Reply shape."""
  system, contents = _contents(messages)
  kwargs: dict[str, Any] = {
      "max_output_tokens": min(max_tokens, 65536),
  }
  if effort in ("low", "medium", "high"):
    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=effort)
  if tool_choice == "none":
    kwargs["tool_config"] = types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="NONE")
    )
  client = genai.Client(
      api_key=config.api_key("gemini"),
      http_options=types.HttpOptions(
          base_url=config.base_url("gemini"), timeout=900_000
      ),
  )
  try:
    stream = await client.aio.models.generate_content_stream(
        model=config.model_name(),
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system or None,
            tools=_tools(tools),
            **kwargs,
        ),
    )
    index = 0
    async for chunk in stream:
      usage = getattr(chunk, "usage_metadata", None)
      if usage:
        reply.usage = token_usage(
            getattr(usage, "prompt_token_count", 0) or 0,
            getattr(usage, "candidates_token_count", 0) or 0,
            getattr(usage, "cached_content_token_count", 0) or 0,
        )
      candidates = getattr(chunk, "candidates", None) or []
      if not candidates:
        continue
      candidate = candidates[0]
      finish = getattr(candidate, "finish_reason", None)
      finish = str(getattr(finish, "name", finish or "")).upper()
      if finish:
        reply.finish = "length" if "MAX_TOKENS" in finish else (
            "tool_calls" if "TOOL" in finish else "stop"
        )
      content = getattr(candidate, "content", None)
      for part in getattr(content, "parts", None) or []:
        text = getattr(part, "text", None)
        if text:
          reply.text += text
        call = getattr(part, "function_call", None)
        if call:
          signature = getattr(part, "thought_signature", None)
          extra = {"thought_signature": signature} if signature else {}
          reply.add_call(call_delta(
              index,
              f"gemini_{index}",
              call.name,
              json.dumps(dict(call.args or {}), ensure_ascii=False),
              extra=extra,
          ))
          index += 1
  except (errors.APIError, httpx.TimeoutException, httpx.NetworkError) as exc:
    raise normalize_error(exc) from exc
  finally:
    await client.aio.aclose()
