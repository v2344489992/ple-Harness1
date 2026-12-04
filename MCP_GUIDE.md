# MCP (Model Context Protocol) Access Guide

The PLE harness includes built-in support for MCP servers through the task protocol. Here's how it works:

## How MCP Works in PLE

1. **Task Definition**: When a PLE task starts, it can include a list of MCP servers in the `mcp_servers` field
2. **HTTP Relay**: The harness runs a local HTTP relay (`Relay` class in `taskbridge.py`) that proxies requests to MCP servers
3. **MCP Client**: The `MCPClient` class in `taskbridge.py` provides a JSON-RPC client for MCP servers
4. **Tool Integration**: The `serve.py` integrates MCP tools as `mcp_find` and `mcp_call` functions

The main harness shares MCP discovery and dispatch across OpenAI-compatible endpoints (including custom and local models), Anthropic, and Gemini. Provider adapters translate the same function tools and results to each API.

## Architecture

```
┌─────────────────┐     WebSocket      ┌──────────────────┐
│   PLE Evaluator │ ◄────────────────► │   Harness        │
│   (Task Server) │                    │   (serve.py)     │
└─────────────────┘                    └────────┬─────────┘
                                                │
                                                │ taskbridge.Session.http()
                                                ▼
                                    ┌───────────────────────┐
                                    │   Task Container      │
                                    │   (MCP Servers run    │
                                    │    inside here)       │
                                    └───────────┬───────────┘
                                                │
                    ┌───────────────────────────┼───────────────────────────┐
                    ▼                           ▼                           ▼
            ┌───────────────┐           ┌───────────────┐           ┌───────────────┐
            │ MCP Server 1  │           │ MCP Server 2  │           │ MCP Server N  │
            │ (e.g.         │           │ (e.g.         │           │ (e.g.         │
            │  OpenProject) │           │  Word)        │           │  Custom)      │
            └───────────────┘           └───────────────┘           └───────────────┘
```

## Using MCP Tools in the Harness

The harness exposes two MCP tools to the model:

### `mcp_find`
Find tools by name or description:
```json
{
  "name": "mcp_find",
  "arguments": {"query": "search for issues"}
}
```

### `mcp_call`
Call an MCP tool:
```json
{
  "name": "mcp_call",
  "arguments": {
    "tool": "openproject__list_issues",
    "arguments": {"project_id": "my-project"}
  }
}
```

## Local Development with MCP Servers

### 1. Using Docker Compose

Add MCP servers to `docker-compose.yml`:

```yaml
services:
  harness:
    # ... existing config ...
    depends_on:
      - mcp-openproject

  mcp-openproject:
    image: ghcr.io/openproject/mcp:latest
    environment:
      - OPENPROJECT_URL=http://host.docker.internal:8080
      - OPENPROJECT_API_KEY=${OPENPROJECT_API_KEY}
    networks:
      - ple-network
```

### 2. Accessing MCP Servers from the Harness

The harness container can reach MCP servers via Docker network:
- `http://mcp-openproject:8000/mcp/` (for OpenProject MCP)

### 3. Configuring MCP Servers in Task

When running with `eval/run.py`, the PLE kit automatically configures MCP servers from the task definition. For local testing, you can simulate this:

```python
import taskbridge

async def solve(session):
    # MCP servers are available via session.mcp_servers
    for server in session.mcp_servers:
        print(f"MCP Server: {server['name']} at {server['url']}")

    # Use the relay to access MCP servers
    async with taskbridge.Relay(session) as relay:
        mcp_url = relay.mcp_url("openproject")
        # Now you can make HTTP requests to mcp_url

taskbridge.run(solve)
```

## MCP Client Usage

The `MCPClient` class provides a high-level interface:

```python
from taskbridge import Session, MCPClient

async def solve(session: Session):
    # Get MCP server URL from task
    server_spec = session.mcp_servers[0]  # first MCP server
    
    # Create client
    client = MCPClient(session, server_spec["url"])
    
    # Initialize connection
    await client.initialize()
    
    # List available tools
    tools = await client.list_tools()
    for tool in tools:
        print(f"  {tool['name']}: {tool['description']}")
    
    # Call a tool
    result = await client.call_tool("tool_name", {"param": "value"})
    print(result)
```

## Environment Variables for MCP

| Variable | Description |
|----------|-------------|
| `OPENPROJECT_URL` | OpenProject instance URL |
| `OPENPROJECT_API_KEY` | OpenProject API key |
| `WORD_MCP_URL` | Word MCP server URL |
| `CUSTOM_MCP_URL` | Custom MCP server URL |

## Testing MCP Locally

1. Start MCP servers:
   ```bash
   docker compose up -d mcp-openproject mcp-word
   ```

2. Run harness with MCP access:
   ```bash
   docker compose up harness
   ```

3. Test MCP connection:
   ```bash
   python test_local.py --task "List available MCP tools using mcp_find"
   ```

### Standalone Kaggle notebooks

The Kaggle notebooks download task files and static `task.toml` metadata; they
do not connect to a live PLE task session. PLE sends MCP endpoint URLs in the
live task message, and those endpoints are reachable only from inside that
task container. Static metadata may list MCP servers without URLs, so the
notebooks cannot discover or call those servers from a standalone Kaggle run.
Use the live PLE task/evaluator environment for MCP tools and grading; otherwise
the notebooks correctly continue in inference-only mode and must not report
checks as passed.

## Troubleshooting

### MCP Server Not Accessible
- Check Docker network: `docker network inspect ple-network`
- Verify MCP server health: `curl http://localhost:8000/mcp/`
- Check harness logs: `docker compose logs harness`

### Tool Call Fails
- Verify tool name matches exactly (including server prefix: `server__tool`)
- Check tool arguments match the schema from `mcp_find`
- Ensure MCP session is initialized (`initialize()` called)

### Connection Refused
- MCP servers must be on the same Docker network as harness
- Use service names (not localhost) for inter-container communication
- Check firewall/security group settings