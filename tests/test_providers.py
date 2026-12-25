"""
Provider conversion tests: no network. We monkeypatch ``providers._post_json``
to capture the exact request payloads and assert the normalised transcript is
converted correctly for a full tool-calling round trip.
"""
import json
import unittest

from greyhound_insights import providers, GreyhoundInsights, OpenAIProvider, AnthropicProvider
from tests.test_insights import FakeClient


class OpenAIConversionTests(unittest.TestCase):
    def setUp(self):
        self._orig = providers._post_json
        self.payloads = []

    def tearDown(self):
        providers._post_json = self._orig

    def test_full_loop_payload_shape(self):
        payloads = self.payloads

        def fake(url, headers, payload, timeout):
            payloads.append(payload)
            if len(payloads) == 1:
                return {"choices": [{"message": {"content": None, "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "find_trainer", "arguments": "{\"name\": \"Test\"}"}}]}}]}
            return {"choices": [{"message": {"content": "Answer.", "tool_calls": []}}]}

        providers._post_json = fake
        gi = GreyhoundInsights(OpenAIProvider(model="gpt-x", api_key="k"), client=FakeClient())
        res = gi.ask("q")

        self.assertEqual(res.answer, "Answer.")
        # first request offered tools in OpenAI function shape
        self.assertIn("tools", payloads[0])
        self.assertEqual(payloads[0]["tools"][0]["type"], "function")
        self.assertIn("parameters", payloads[0]["tools"][0]["function"])
        # second request replayed the assistant tool_call and the tool result
        roles = [m["role"] for m in payloads[1]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])
        self.assertEqual(payloads[1]["messages"][2]["tool_calls"][0]["function"]["name"], "find_trainer")
        self.assertEqual(json.loads(payloads[1]["messages"][3]["content"])["data"][0]["trainer_id"], 7)


class AnthropicConversionTests(unittest.TestCase):
    def setUp(self):
        self._orig = providers._post_json
        self.payloads = []

    def tearDown(self):
        providers._post_json = self._orig

    def test_tool_result_becomes_user_message(self):
        payloads = self.payloads

        def fake(url, headers, payload, timeout):
            payloads.append(payload)
            if len(payloads) == 1:
                return {"content": [{"type": "tool_use", "id": "c1", "name": "find_trainer", "input": {"name": "Test"}}]}
            return {"content": [{"type": "text", "text": "Answer."}]}

        providers._post_json = fake
        gi = GreyhoundInsights(AnthropicProvider(model="claude-x", api_key="k"), client=FakeClient())
        res = gi.ask("q")

        self.assertEqual(res.answer, "Answer.")
        self.assertIn("tools", payloads[0])
        self.assertIn("input_schema", payloads[0]["tools"][0])
        self.assertTrue(isinstance(payloads[1]["system"], str) and payloads[1]["system"])
        msgs = payloads[1]["messages"]
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[1]["content"][0]["type"], "tool_use")
        # tool result must ride in a following USER message as a tool_result block
        self.assertEqual(msgs[2]["role"], "user")
        self.assertEqual(msgs[2]["content"][0]["type"], "tool_result")
        self.assertEqual(msgs[2]["content"][0]["tool_use_id"], "c1")

    def test_a_thinking_model_and_a_spent_budget(self):
        payloads = []
        thought = [{"type": "thinking", "thinking": "hm", "signature": "sig"},
                   {"type": "tool_use", "id": "c1", "name": "find_trainer", "input": {"name": "Test"}}]

        def fake(url, headers, payload, timeout):
            payloads.append(payload)
            return {"content": [{"type": "text", "text": "Answer."}] if payload.get("tool_choice") else thought}

        providers._post_json = fake
        gi = GreyhoundInsights(AnthropicProvider(model="claude-x", api_key="k"), client=FakeClient(), max_steps=2)
        self.assertEqual(gi.ask("q").answer, "Answer.")
        # Its own blocks go back unchanged, and the tools are still named on the last call.
        self.assertEqual(payloads[1]["messages"][1]["content"], thought)
        self.assertEqual(payloads[2]["tool_choice"], {"type": "none"})
        self.assertTrue(payloads[2]["tools"])


if __name__ == "__main__":
    unittest.main()
