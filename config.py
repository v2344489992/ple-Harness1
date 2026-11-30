"""Runtime model configuration supplied by the PLE submission kit."""

from __future__ import annotations

import os


def model_api() -> str:
  """Returns the configured model API identifier."""
  return os.environ.get("MODEL_API", "")


def model_name() -> str:
  """Returns the model name passed to the provider."""
  return os.environ.get("MODEL_NAME", "")


def provider_family(api: str | None = None) -> str:
  """Maps a kit model identifier to its native API family."""
  api = api if api is not None else model_api()
  provider, _, name = api.partition("/")
  if provider == "google-cloud":
    if name.startswith("claude"):
      return "anthropic"
    if name.startswith("gemini"):
      return "gemini"
    return "openai"
  if provider in ("anthropic", "gemini"):
    return provider
  return "openai"


def api_key(family: str) -> str:
  """Returns the native provider key, falling back to the kit's common key."""
  names = {
      "anthropic": ("ANTHROPIC_API_KEY",),
      "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
      "openai": ("MODEL_API_KEY", "OPENAI_API_KEY"),
  }
  for name in names[family]:
    if os.environ.get(name):
      return os.environ[name]
  return "none"


def base_url(family: str) -> str | None:
  """Returns the native API URL when the kit provides one."""
  names = {
      "anthropic": "ANTHROPIC_BASE_URL",
      "gemini": "GOOGLE_GEMINI_BASE_URL",
      "openai": None,
  }
  name = names[family]
  return (
      os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
      if name is None
      else os.environ.get(name)
  )
