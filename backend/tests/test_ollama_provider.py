import json
import unittest
from unittest.mock import patch

import httpx
from langchain_ollama import ChatOllama

from agents.conversation_orchestrator.agent import ConversationOrchestrator
from llm.provider import ProviderConfigError, create_model
from tests.test_college_tools import test_engine as fixture


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.settings = {}
        self.enterContext(patch("llm.provider.setting", side_effect=self.settings.get))
        self.cloud = self.enterContext(patch("llm.provider.ChatOpenAI"))

    def test_defaults_and_failure(self):
        model = create_model()
        self.assertIsInstance(model, ChatOllama)
        self.assertEqual(model.model, "qwen3.5:4b")
        self.assertTrue(model.reasoning)
        with patch.object(httpx.Client, "send", side_effect=httpx.ConnectError("offline")):
            with self.assertRaises((ConnectionError, httpx.ConnectError)):
                model.invoke("hello")
        self.cloud.assert_not_called()

    def test_cloud_tag_rejected(self):
        self.settings.update(LLM_PROVIDER="ollama", OLLAMA_MODEL="qwen3.5:cloud")
        with self.assertRaises(ProviderConfigError):
            create_model()
        self.cloud.assert_not_called()

    def test_route_and_tool(self):
        self.settings.update(LLM_PROVIDER="ollama", OLLAMA_MODEL="qwen3.5:4b")
        db = fixture()
        self.addCleanup(db.dispose)
        agent = ConversationOrchestrator(engine=db)
        self.addCleanup(agent.close)

        def respond(request, **kwargs):
            body = json.loads(request.content)
            self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
            self.assertIs(body["think"], True)
            self.assertNotIn("parallel_tool_calls", body)
            message = {"role": "assistant", "thinking": "private test marker"}
            if body.get("format"):
                self.assertIn("route", body["format"]["properties"])
                message["content"] = json.dumps({"route": "data", "question": "Stanford admissions?"})
            elif body["messages"][-1]["role"] == "user":
                self.assertEqual(len(body["tools"]), 5)
                message.update(content="", tool_calls=[{"function": {
                    "name": "get_admission_stats", "arguments": {"colleges": ["Stanford"]}}}])
            else:
                self.assertIn("10.25", body["messages"][-1]["content"])
                message["content"] = "10.25%"
            return httpx.Response(200, request=request, json={
                "model": body["model"], "message": message, "done": True, "done_reason": "stop"})

        with patch.object(httpx.Client, "send", side_effect=respond) as send:
            self.assertEqual(agent.ask("Stanford admissions?"), "10.25%")
            self.assertEqual(send.call_count, 3)
        self.cloud.assert_not_called()
