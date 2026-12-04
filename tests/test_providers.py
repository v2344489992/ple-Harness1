import json
import os
import tempfile
import unittest
from unittest import mock

import config
import serve
from providers.anthropic import _messages as anthropic_messages
from providers.anthropic import _tools as anthropic_tools
from providers.gemini import _contents as gemini_contents
from providers.gemini import _tools as gemini_tools


class FakeSession:
  instruction = "Create report.txt."

  async def log(self, message):
    pass


class ProviderConfigTest(unittest.TestCase):
  def test_native_provider_routes(self):
    self.assertEqual(config.provider_family("anthropic/claude-3"), "anthropic")
    self.assertEqual(config.provider_family("gemini/gemini-3"), "gemini")
    self.assertEqual(
        config.provider_family("google-cloud/claude-opus-5-5"), "anthropic"
    )
    self.assertEqual(
        config.provider_family("google-cloud/gemini-4-argon"), "gemini"
    )
    self.assertEqual(
        config.provider_family("google-cloud/gpt-oss-120b"), "openai"
    )
    self.assertEqual(
        config.provider_family("openai-compatible/model"), "openai"
    )

  def test_openai_compatible_environment_key_precedes_local_key_file(self):
    with tempfile.TemporaryDirectory() as directory:
      key_file = os.path.join(directory, "key.json")
      with open(key_file, "w", encoding="utf-8") as file:
        json.dump({"NVIDIA_KEY": "file-key"}, file)
      with mock.patch.dict(os.environ, {
          "MODEL_API": "openai-compatible/model",
          "PLE_LOCAL_KEYS_FILE": key_file,
          "MODEL_API_KEY": "injected-key",
      }, clear=True):
        self.assertEqual(config.api_key("openai"), "injected-key")

  def test_openai_compatible_uses_external_nvidia_key_file(self):
    with tempfile.TemporaryDirectory() as directory:
      key_file = os.path.join(directory, "key.json")
      with open(key_file, "w", encoding="utf-8") as file:
        json.dump({"NVIDIA_KEY": "file-key"}, file)
      with mock.patch.dict(os.environ, {
          "MODEL_API": "openai-compatible/model",
          "PLE_LOCAL_KEYS_FILE": key_file,
      }, clear=True):
        self.assertEqual(config.api_key("openai"), "file-key")

  def test_regular_openai_does_not_read_nvidia_key_file(self):
    with mock.patch.dict(os.environ, {
        "MODEL_API": "openai/model",
        "PLE_LOCAL_KEYS_FILE": "missing-key-file.json",
    }, clear=True):
      self.assertEqual(config.api_key("openai"), "none")

  def test_openai_compatible_uses_nvidia_url_when_local_key_exists(self):
    with tempfile.TemporaryDirectory() as directory:
      key_file = os.path.join(directory, "key.json")
      with open(key_file, "w", encoding="utf-8") as file:
        json.dump({"NVIDIA_KEY": "file-key"}, file)
      with mock.patch.dict(os.environ, {
          "MODEL_API": "openai-compatible/model",
          "PLE_LOCAL_KEYS_FILE": key_file,
      }, clear=True):
        self.assertEqual(
            config.base_url("openai"), "https://integrate.api.nvidia.com/v1"
        )

  def test_openai_compatible_url_environment_takes_precedence(self):
    with mock.patch.dict(os.environ, {
        "MODEL_API": "openai-compatible/model",
        "MODEL_BASE_URL": "https://custom.example/v1",
        "NVIDIA_BASE_URL": "https://nim.example/v1",
    }, clear=True):
      self.assertEqual(
          config.base_url("openai"), "https://custom.example/v1"
      )


class NativeHistoryConversionTest(unittest.TestCase):
  def test_anthropic_conversion_keeps_signed_thinking_and_tool_results(self):
    system, messages = anthropic_messages([
        {"role": "system", "content": "instructions"},
        {"role": "assistant", "content": "checking",
         "thinking_blocks": [{"type": "thinking", "thinking": "reason",
                              "signature": "signed"}],
         "tool_calls": [{"id": "call-1", "function": {
             "name": "bash", "arguments": "{\"command\":\"pwd\"}"
         }}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "/workspace"},
    ])
    self.assertEqual(system, "instructions")
    self.assertEqual(messages[0]["content"][0]["signature"], "signed")
    self.assertEqual(messages[0]["content"][2]["type"], "tool_use")
    self.assertEqual(messages[1]["content"][0]["type"], "tool_result")
    self.assertEqual(messages[1]["content"][0]["content"], "/workspace")

  def test_gemini_conversion_maps_tool_result_and_replays_signature(self):
    _, contents = gemini_contents([
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call-1",
            "function": {
                "name": "lookup",
                "arguments": "{\"key\":\"value\"}",
                "thought_signature": "signature",
            },
        }]},
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
    ])
    call = contents[0]["parts"][0]
    self.assertEqual(call["functionCall"]["name"], "lookup")
    self.assertEqual(call["thoughtSignature"], "signature")
    self.assertEqual(
        contents[1]["parts"][0]["functionResponse"]["name"], "lookup"
    )


class NativeToolDeclarationTest(unittest.TestCase):
  def test_mcp_functions_are_declared_for_native_providers(self):
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Call {name}",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
        for name in ("mcp_find", "mcp_call", "docs__search")
    ]

    anthropic = anthropic_tools(functions)
    self.assertEqual(
        [tool["name"] for tool in anthropic],
        ["mcp_find", "mcp_call", "docs__search"],
    )
    self.assertEqual(
        anthropic[0]["input_schema"], functions[0]["function"]["parameters"]
    )

    gemini = gemini_tools(functions)
    declarations = gemini[0]["function_declarations"]
    self.assertEqual(
        [tool["name"] for tool in declarations],
        ["mcp_find", "mcp_call", "docs__search"],
    )
    self.assertEqual(
        declarations[1]["parameters"],
        functions[1]["function"]["parameters"],
    )


class AgentToolStateTest(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.agent = serve.Agent(FakeSession())

  async def test_agent_registers_and_dispatches_mcp_tools(self):
    class FakeMCPServer:
      name = "docs"
      tools = [{
          "name": "search",
          "description": "Search docs",
          "inputSchema": {
              "type": "object",
              "properties": {"query": {"type": "string"}},
          },
      }]

      def __init__(self, session, spec):
        del session
        self.name = spec["name"]

      async def start(self):
        pass

      async def call(self, name, arguments):
        return f"{name}: {arguments['query']}"

    self.agent.session.mcp_servers = [{
        "name": "docs",
        "url": "https://mcp.example.test/",
    }]
    with mock.patch.object(serve, "MCPServer", FakeMCPServer):
      prompt = await self.agent.connect_mcp()
      result = await self.agent.run_tool("docs__search", {"query": "PLE"})

    self.assertEqual(prompt, serve.MCP_DIRECT)
    self.assertEqual(result, "search: PLE")
    self.assertTrue(any(
        tool["function"]["name"] == "docs__search"
        for tool in self.agent.tools
    ))

  async def test_save_plan_keeps_notes_for_compaction(self):
    result = await self.agent.run_tool("save_plan", {
        "deliverables": ["report.pdf (SI units)"],
        "key_facts": ["mass balance closes"],
        "dead_ends": ["initial solver diverged"],
    })
    self.assertEqual(result, "Pinned task notes saved.")
    self.assertIn("report.pdf (SI units)", self.agent.pinned_notes)
    self.assertIn("mass balance closes", self.agent.pinned_notes)
    self.assertIn("initial solver diverged", self.agent.pinned_notes)

  async def test_repeated_identical_tool_errors_get_reset_hint(self):
    call = {"name": "unknown_tool", "arguments": {}}
    results = [await self.agent.run_tool(call["name"], call["arguments"])
               for _ in range(3)]
    self.assertTrue(results[0].startswith("error:"))
    self.assertNotIn("HARNESS", results[1])
    self.assertIn("HARNESS", results[2])

  async def test_distinct_error_breaks_the_repetition_streak(self):
    repeated = {"name": "unknown_tool", "arguments": {}}
    different = {"name": "another_unknown_tool", "arguments": {}}
    await self.agent.run_tool(repeated["name"], repeated["arguments"])
    await self.agent.run_tool(repeated["name"], repeated["arguments"])
    await self.agent.run_tool(different["name"], different["arguments"])
    result = await self.agent.run_tool(repeated["name"], repeated["arguments"])
    self.assertNotIn("HARNESS", result)
    await self.agent.run_tool(repeated["name"], repeated["arguments"])
    result = await self.agent.run_tool(repeated["name"], repeated["arguments"])
    self.assertIn("HARNESS", result)

  async def test_verifier_uses_fresh_context_and_reports_defects(self):
    audit = mock.AsyncMock(return_value="audit output")
    response = serve.Reply()
    response.text = "DEFECTS: report.txt is missing."
    response.finish = "stop"
    stream = mock.AsyncMock(return_value=response)
    self.agent.messages = [{"role": "assistant", "content": "worker history"}]
    self.agent.bash = audit
    self.agent.stream = stream

    defects = await self.agent.verify("I created report.txt.")

    self.assertEqual(defects, "report.txt is missing.")
    self.assertFalse(self.agent.verified)
    messages = stream.await_args.args[0]
    self.assertEqual(len(messages), 2)
    self.assertNotIn("worker history", str(messages))
    self.assertIn("Create report.txt.", messages[1]["content"])
    self.assertIn("audit output", messages[1]["content"])


if __name__ == "__main__":
  unittest.main()
