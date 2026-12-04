import unittest

from notebook_mcp import collect_mcp_servers


class CollectMcpServersTest(unittest.TestCase):
  def test_reads_harbor_environment_servers_and_mcp_json(self):
    servers, skipped = collect_mcp_servers({
        "environment": {
            "mcp_servers": [
                {
                    "name": "apps",
                    "url": "http://127.0.0.1:8000/mcp/",
                    "transport": "streamable-http",
                },
                {"name": "stdio-only", "command": "node"},
            ],
        },
        "_mcp_json": {
            "mcpServers": {
                "apps": {"url": "http://127.0.0.1:8000/mcp/"},
                "word": {"url": "http://127.0.0.1:8001/mcp/"},
            },
        },
    })

    self.assertEqual(
        [(server["name"], server["url"]) for server in servers],
        [
            ("apps", "http://127.0.0.1:8000/mcp/"),
            ("word", "http://127.0.0.1:8001/mcp/"),
        ],
    )
    self.assertEqual(skipped, 1)

  def test_supports_legacy_and_dataset_row_metadata(self):
    servers, skipped = collect_mcp_servers(
        {"mcp_servers": {"legacy": {"url": "https://mcp.example/mcp"}}},
        {"mcp_servers": [{"name": "row", "url": "https://row.example/mcp"}]},
    )

    self.assertEqual([server["name"] for server in servers], ["legacy", "row"])
    self.assertEqual(skipped, 0)

  def test_skips_invalid_urls_and_non_http_transports(self):
    servers, skipped = collect_mcp_servers({
        "environment": {
            "mcp_servers": [
                {"name": "missing-url"},
                {"name": "bad-url", "url": "not a URL"},
                {
                    "name": "stdio",
                    "url": "http://localhost:8000",
                    "transport": "stdio",
                },
            ],
        },
    })

    self.assertEqual(servers, [])
    self.assertEqual(skipped, 3)


if __name__ == "__main__":
  unittest.main()
