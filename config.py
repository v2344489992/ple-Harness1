"""Runtime model configuration supplied by the PLE submission kit."""

from __future__ import annotations

import json
import os
from pathlib import Path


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
  if family == "openai" and model_api().startswith("openai-compatible/"):
    return _local_nvidia_key() or "none"
  return "none"


def _local_nvidia_key() -> str:
  """Reads NVIDIA_KEY from the user's external local key file, if present."""
  path = Path(
      os.environ.get("PLE_LOCAL_KEYS_FILE", "~/.config/ple/key.json")
  ).expanduser()
  try:
    keys = json.loads(path.read_text(encoding="utf-8"))
  except FileNotFoundError:
    return ""
  if not isinstance(keys, dict):
    raise ValueError(f"Local key file must contain a JSON object: {path}")
  key = keys.get("NVIDIA_KEY", "")
  if not isinstance(key, str):
    raise ValueError(f"NVIDIA_KEY must be a string in local key file: {path}")
  return key


def base_url(family: str) -> str | None:
  """Returns the native API URL when the kit provides one."""
  names = {
      "anthropic": "ANTHROPIC_BASE_URL",
      "gemini": "GOOGLE_GEMINI_BASE_URL",
      "openai": None,
  }
  name = names[family]
  if name is not None:
    return os.environ.get(name)
  configured = (
      os.environ.get("MODEL_BASE_URL")
      or os.environ.get("OPENAI_BASE_URL")
  )
  if configured or not model_api().startswith("openai-compatible/"):
    return configured
  nvidia_url = os.environ.get("NVIDIA_BASE_URL")
  if nvidia_url:
    return nvidia_url
  if _local_nvidia_key():
    return "https://integrate.api.nvidia.com/v1"
  return None
