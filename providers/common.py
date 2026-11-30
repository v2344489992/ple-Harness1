"""Shared conversions used by native model API adapters."""

from __future__ import annotations

import json
import types
from typing import Any


class ProviderAPIError(Exception):
  """Normalized error from a native model provider."""

  def __init__(self, message: str, status_code: int | None = None):
    super().__init__(message)
    self.status_code = status_code


def normalize_error(exc: Exception) -> ProviderAPIError:
  """Converts a provider SDK error to the harness retry/error contract."""
  status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
  try:
    status = int(status) if status is not None else None
  except (TypeError, ValueError):
    status = None
  return ProviderAPIError(str(exc), status)


def openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns function-tool definitions without their OpenAI wrapper."""
  return [
      dict(tool.get("function", {}))
      for tool in tools
      if tool.get("type") == "function"
  ]


def call_delta(
    index: int,
    call_id: str,
    name: str,
    arguments: str,
    extra: dict[str, Any] | None = None,
) -> Any:
  """Creates a compatible tool-call delta for the existing Reply accumulator."""
  function = types.SimpleNamespace(
      name=name,
      arguments=arguments,
      model_extra=extra or {},
  )
  return types.SimpleNamespace(
      index=index,
      id=call_id,
      type="function",
      function=function,
      model_extra={},
  )


def tool_args(value: Any) -> str:
  """Serializes provider tool arguments into the canonical JSON string."""
  if isinstance(value, str):
    try:
      parsed = json.loads(value)
    except ValueError:
      return "{}"
    return json.dumps(parsed, ensure_ascii=False)
  return json.dumps(value or {}, ensure_ascii=False)


def token_usage(prompt: int, completion: int, cached: int = 0) -> Any:
  """Builds usage in the shape consumed by serve.py's reporting code."""
  return types.SimpleNamespace(
      prompt_tokens=prompt,
      completion_tokens=completion,
      prompt_tokens_details=types.SimpleNamespace(cached_tokens=cached),
  )
