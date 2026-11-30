"""Anthropic Messages API adapter for Claude models."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx

import config
from providers.common import (
    call_delta,
    normalize_error,
    openai_tools,
    token_usage,
)


def _messages(history: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
  system = ""
  messages: list[dict[str, Any]] = []
  for message in history:
    role = message.get("role")
    if role == "system":
      system = str(message.get("content") or "")
      continue
    if role == "tool":
      result = {
          "type": "tool_result",
          "tool_use_id": message.get("tool_call_id", ""),
          "content": str(message.get("content") or ""),
      }
      if messages and messages[-1]["role"] == "user":
        messages[-1]["content"].append(result)
      else:
        messages.append({"role": "user", "content": [result]})
      continue
    content: list[dict[str, Any]] = []
    for block in message.get("thinking_blocks", []):
      if isinstance(block, dict) and (block.get("signature") or block.get("data")):
        content.append(block)
    text = message.get("content")
    if text:
      content.append({"type": "text", "text": text})
    for call in message.get("tool_calls", []):
      function = call.get("function", {})
      try:
        arguments = json.loads(function.get("arguments") or "{}")
      except ValueError:
        arguments = {}
      content.append({
          "type": "tool_use",
          "id": call.get("id", ""),
          "name": function.get("name", ""),
          "input": arguments,
      })
    if role in ("user", "assistant"):
      messages.append({
          "role": role,
          "content": content or [{"type": "text", "text": ""}],
      })
  return system, messages


def _tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
  return [
      {
          "name": tool.get("name", ""),
          "description": tool.get("description", ""),
          "input_schema": tool.get("parameters") or {
              "type": "object",
              "properties": {},
          },
      }
      for tool in openai_tools(tools)
  ]


async def stream(
    reply: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str,
    max_tokens: int,
    effort: str,
) -> None:
  """Streams a Claude response and converts it to the shared Reply shape."""
  del effort  # Claude's thinking budget is intentionally not set.
  kwargs: dict[str, Any] = {
      "model": config.model_name(),
      "max_tokens": min(max_tokens, 32000)
      if "opus-5-5" in config.model_name()
      else max_tokens,
      "messages": _messages(messages)[1],
  }
  system, kwargs["messages"] = _messages(messages)
  if system:
    kwargs["system"] = [{
        "type": "text",
        "text": system,
        "cache_control": {"type": "ephemeral"},
    }]
  if kwargs["messages"]:
    latest = kwargs["messages"][-1]
    blocks = latest["content"]
    if blocks and isinstance(blocks[-1], dict):
      blocks[-1]["cache_control"] = {"type": "ephemeral"}
  declared = _tools(tools)
  if declared:
    if "claude" in config.model_name().lower():
      declared[-1]["cache_control"] = {"type": "ephemeral"}
    kwargs["tools"] = declared
  if tool_choice == "none":
    kwargs["tool_choice"] = {"type": "none"}
  elif declared:
    kwargs["tool_choice"] = {"type": "auto"}

  client = anthropic.AsyncAnthropic(
      api_key=config.api_key("anthropic"),
      base_url=config.base_url("anthropic"),
      max_retries=0,
      timeout=900,
  )
  current_block: dict[str, Any] | None = None
  calls: dict[int, dict[str, str]] = {}
  try:
    async with client.messages.stream(**kwargs) as response:
      async for event in response:
        kind = getattr(event, "type", "")
        if kind == "message_start":
          usage = event.message.usage
          reply.usage = token_usage(
              usage.input_tokens or 0, usage.output_tokens or 0,
              getattr(usage, "cache_read_input_tokens", 0) or 0,
          )
        elif kind == "content_block_start":
          block = event.content_block
          current_block = {"type": getattr(block, "type", "")}
          if current_block["type"] == "tool_use":
            current_block.update(
                id=getattr(block, "id", ""),
                name=getattr(block, "name", ""),
                arguments="",
            )
            calls[event.index] = current_block
          elif current_block["type"] in ("thinking", "redacted_thinking"):
            current_block["thinking"] = getattr(block, "thinking", "")
            if getattr(block, "data", None):
              current_block["data"] = block.data
        elif kind == "content_block_delta":
          delta = event.delta
          delta_kind = getattr(delta, "type", "")
          if delta_kind == "text_delta":
            reply.text += delta.text or ""
          elif delta_kind == "input_json_delta" and current_block is not None:
            current_block["arguments"] += delta.partial_json or ""
          elif delta_kind == "thinking_delta" and current_block is not None:
            current_block["thinking"] += delta.thinking or ""
          elif delta_kind == "signature_delta" and current_block is not None:
            current_block["signature"] = delta.signature
        elif kind == "content_block_stop":
          if current_block and current_block.get("type") in (
              "thinking", "redacted_thinking"
          ):
            reply.extra.setdefault("thinking_blocks", []).append(current_block)
          current_block = None
        elif kind == "message_delta":
          stop = getattr(event.delta, "stop_reason", None)
          reply.finish = {
              "end_turn": "stop",
              "tool_use": "tool_calls",
              "max_tokens": "length",
          }.get(stop, "stop")
          usage = getattr(event, "usage", None)
          if usage:
            current = reply.usage
            reply.usage = token_usage(
                getattr(current, "prompt_tokens", 0),
                getattr(usage, "output_tokens", 0),
                getattr(current.prompt_tokens_details, "cached_tokens", 0),
            )
  except (anthropic.APIError, httpx.TimeoutException, httpx.NetworkError) as exc:
    raise normalize_error(exc) from exc
  finally:
    await client.close()
  for index, call in calls.items():
    reply.add_call(call_delta(
        index, call["id"], call["name"], call["arguments"]
    ))
