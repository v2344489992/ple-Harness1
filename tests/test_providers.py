import unittest

import config
from providers.anthropic import _messages as anthropic_messages
from providers.gemini import _contents as gemini_contents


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


if __name__ == "__main__":
  unittest.main()
