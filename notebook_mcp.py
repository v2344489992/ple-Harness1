"""MCP endpoint metadata helpers for the standalone Kaggle notebooks."""

from __future__ import annotations

from collections.abc import Mapping
from urllib.parse import urlsplit
from typing import Any


def _entries(value: Any) -> list[dict[str, Any] | Any]:
  if isinstance(value, list):
    return value
  if not isinstance(value, Mapping):
    return []
  if any(key in value for key in ("url", "command", "args", "transport")):
    return [dict(value)]
  entries = []
  for name, spec in value.items():
    if isinstance(spec, Mapping):
      entries.append({**spec, "name": spec.get("name") or str(name)})
    elif isinstance(spec, str):
      entries.append({"name": str(name), "url": spec})
    else:
      entries.append(spec)
  return entries


def _mcp_json_entries(config: Any) -> list[dict[str, Any] | Any]:
  if not isinstance(config, Mapping):
    return []
  servers = config.get("mcpServers", config.get("mcp_servers", config))
  return _entries(servers)


def collect_mcp_servers(
    task_config: Mapping[str, Any],
    target_task: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
  """Collects unique Streamable HTTP servers from task metadata and mcp.json.

  Harbor's nested `environment.mcp_servers` declarations take precedence.
  The downloaded `environment/tools/mcp.json` and legacy top-level/dataset-row
  declarations fill in missing servers. Non-HTTP and malformed entries are
  counted and skipped; command-based MCP configurations are never executed.
  """
  environment = task_config.get("environment")
  sources = [
      environment.get("mcp_servers") if isinstance(environment, Mapping) else None,
      task_config.get("mcp_servers"),
      _mcp_json_entries(task_config.get("_mcp_json")),
      target_task.get("mcp_servers") if isinstance(target_task, Mapping) else None,
  ]

  servers: list[dict[str, Any]] = []
  names: dict[str, str] = {}
  skipped = 0
  fallback_index = 0
  for source in sources:
    for candidate in _entries(source):
      fallback_index += 1
      if not isinstance(candidate, Mapping):
        skipped += 1
        continue
      spec = dict(candidate)
      url = spec.get("url")
      if not isinstance(url, str):
        skipped += 1
        continue
      try:
        parsed = urlsplit(url)
      except ValueError:
        skipped += 1
        continue
      transport = spec.get("transport")
      if (
          parsed.scheme not in ("http", "https")
          or not parsed.hostname
          or str(transport).lower().replace("_", "-")
          not in {"none", "http", "streamable-http"}
      ):
        skipped += 1
        continue

      name = spec.get("name")
      if not isinstance(name, str) or not name.strip():
        name = f"mcp-{fallback_index}"
      name = name.strip()
      existing_url = names.get(name)
      if existing_url is not None:
        if existing_url != url:
          skipped += 1
        continue
      names[name] = url
      servers.append({**spec, "name": name, "url": url})

  return servers, skipped
