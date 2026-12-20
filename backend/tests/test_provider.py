import json
import unittest
from unittest.mock import patch

import httpx2 as httpx

from agents.college_data.agent import CollegeDataAgent
from llm.provider import create_model, ProviderConfigError
from tests.test_college_tools import test_engine as fixture_engine


class ProviderTest(unittest.TestCase):
    def setUp(self):
        self.config = {"LLM_PROVIDER": "openrouter", "OPENAI_API_KEY": "dummy-openai"}
        settings = patch("llm.provider.setting", side_effect=self.config.get)
        settings.start()
        self.addCleanup(settings.stop)

    def test_no_fallback(self):
        with self.assertRaisesRegex(ProviderConfigError, "OPENROUTER_API_KEY"):
            create_model()
        self.config["LLM_PROVIDER"] = "unknown"
        with self.assertRaises(ProviderConfigError):
            create_model()

    def test_openai(self):
        self.config["LLM_PROVIDER"] = "openai"
        self.config["OPENAI_MODEL"] = "example-model"
        model = create_model()
        self.assertEqual(model.openai_api_base, "https://api.openai.com/v1")
        self.assertEqual(model.max_retries, 0)
        self.assertEqual(model.model_name, "example-model")

    def test_openrouter_tool_roundtrip(self):
        self.config["OPENROUTER_API_KEY"] = "dummy-router"
        engine = fixture_engine()
        self.addCleanup(engine.dispose)
        agent = CollegeDataAgent(engine=engine)
        self.addCleanup(agent.close)

        def respond(request, **kwargs):
            self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer dummy-router")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "openrouter/free")
            self.assertFalse(body["parallel_tool_calls"])
            self.assertEqual(len(body["tools"]), 5)
            last = body["messages"][-1]
            if last["role"] == "user":
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "lookup", "type": "function", "function": {
                        "name": "get_admission_stats", "arguments": '{"colleges":["Stanford"]}'}}]}
                reason = "tool_calls"
            else:
                self.assertEqual(last["tool_call_id"], "lookup")
                self.assertIn("10.25", last["content"])
                message = {"role": "assistant", "content": "10.25%"}
                reason = "stop"
            return httpx.Response(200, request=request, json={
                "id": "example", "object": "chat.completion", "created": 1,
                "model": "example", "choices": [{"index": 0, "message": message, "finish_reason": reason}]})

        with patch.object(httpx.Client, "send", side_effect=respond) as send:
            self.assertEqual(agent.ask("Stanford acceptance rate?"), "10.25%")
            self.assertEqual(send.call_count, 2)
