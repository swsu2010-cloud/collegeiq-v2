import json
import unittest
from unittest.mock import patch

import httpx2 as httpx

from agents.college_data.agent import CollegeDataAgent
from agents.conversation_orchestrator.agent import ConversationOrchestrator
from agents.major_discovery.agent import MajorDiscoveryAgent
from llm.diagnostics import error_details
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

    def test_openrouter_rejects_other_routes(self):
        self.config["OPENROUTER_API_KEY"] = "dummy-router"
        for other in ("nvidia/nemotron-3.5-super-vl", "prime-intellect/intellect-4",
                      "google/gemma-4-31b-it", "google/gemma-4-26b-a4b-it",
                      "openrouter/free", "other:free"):
            self.config["OPENROUTER_MODEL"] = other
            with self.assertRaises(ProviderConfigError):
                create_model()

    def test_gemma_26b_is_explicitly_selectable(self):
        self.config.update(OPENROUTER_API_KEY="dummy-router", OPENROUTER_MODEL="google/gemma-4-26b-a4b-it:free")
        model = create_model()
        self.assertEqual(model.model_name, self.config["OPENROUTER_MODEL"])
        self.assertEqual(model.max_retries, 0)

    def test_gemma_preserves_forced_decision_and_direct_headings(self):
        self.config.update(OPENROUTER_API_KEY="dummy-router", OPENROUTER_MODEL="google/gemma-4-26b-a4b-it:free")
        engine = fixture_engine()
        self.addCleanup(engine.dispose)
        router = ConversationOrchestrator(engine=engine)
        self.addCleanup(router.close)
        bodies = []

        def respond(request, **kwargs):
            body = json.loads(request.content)
            bodies.append(body)
            message = {"role": "assistant", "content": "Ideas for studying computer science"}
            if body.get("tools"):
                message.update(content=None, tool_calls=[{"id": "route", "type": "function",
                    "function": {"name": "Decision", "arguments": json.dumps(
                        dict(route="collect", clarification="What do you enjoy?"))}}])
            return httpx.Response(200, request=request, json={
                "id": "example", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if body.get("tools") else "stop"}]})

        with patch.object(httpx.Client, "send", side_effect=respond):
            self.assertEqual(router.ask("Hello"), "What do you enjoy?")
            title = MajorDiscoveryAgent.matches_title(["Computer Science"], model=router.model)
        self.assertEqual(title, "Ideas for studying computer science")
        decision, direct = bodies
        self.assertEqual(decision["tool_choice"]["function"]["name"], "Decision")
        self.assertEqual(direct["max_completion_tokens"], 256)
        for body in bodies:
            self.assertEqual(body["model"], self.config["OPENROUTER_MODEL"])
            self.assertNotIn("parallel_tool_calls", body)
            self.assertEqual(body["reasoning"], {"enabled": False, "exclude": True})

    def test_diagnostics_only_use_reported_metadata(self):
        error = RuntimeError("sensitive")
        error.status_code = 429
        self.assertEqual(error_details(error)["error_source"], "unknown")
        error.body = {"error": {"message": "Rate limit exceeded: free-models-per-day",
                                "metadata": {"provider_name": "sensitive", "headers": {
                                    "Retry-After": "sensitive", "X-RateLimit-Remaining": "0"}}}}
        details = error_details(error)
        self.assertEqual(details["error_source"], "openrouter")
        self.assertEqual(details["rate_limit_remaining"], 0)
        self.assertNotIn("sensitive", str(details))
        error.status_code = 404
        error.body = {"message": "No endpoints matching your data policy"}
        self.assertIn("privacy", error_details(error)["error_message"])

    def test_default_openrouter_model(self):
        self.config["OPENROUTER_API_KEY"] = "dummy-router"
        model = create_model()
        self.assertEqual(model.model_name, "nvidia/nemotron-3.5-super-vl:free")
        self.assertEqual(model.max_retries, 0)

    def test_gemma_tool_roundtrip(self):
        self.config.update(OPENROUTER_API_KEY="dummy-router", OPENROUTER_MODEL="google/gemma-4-31b-it:free")
        engine = fixture_engine()
        self.addCleanup(engine.dispose)
        agent = CollegeDataAgent(engine=engine)
        self.addCleanup(agent.close)

        def respond(request, **kwargs):
            self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer dummy-router")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "google/gemma-4-31b-it:free")
            self.assertEqual(body["provider"], dict(require_parameters=True, data_collection="allow",
                                                   allow_fallbacks=False))
            self.assertEqual(body["reasoning"], dict(enabled=False, exclude=True))
            self.assertNotIn("parallel_tool_calls", body)
            last = body["messages"][-1]
            if last["role"] == "user":
                self.assertEqual(len(body["tools"]), 5)
                self.assertEqual(body["max_completion_tokens"], 1024)
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "lookup", "type": "function", "function": {
                        "name": "get_admission_stats", "arguments": '{"colleges":["Stanford"]}'}}]}
                reason = "tool_calls"
            else:
                self.assertEqual(last["tool_call_id"], "lookup")
                self.assertIn("10.25", last["content"])
                self.assertEqual(body["max_completion_tokens"], 2048)
                self.assertNotIn("tools", body)
                self.assertEqual(body["response_format"], {"type": "json_object"})
                message = {"role": "assistant", "content": json.dumps(
                    dict(answer="10.25%", card_title="A look at Stanford admissions"))}
                reason = "stop"
            return httpx.Response(200, request=request, json={
                "id": "example", "object": "chat.completion", "created": 1,
                "model": "example", "choices": [{"index": 0, "message": message, "finish_reason": reason}]})

        with patch.object(httpx.Client, "send", side_effect=respond) as send:
            self.assertEqual(agent.ask("Stanford acceptance rate?"), "10.25%")
            self.assertEqual(agent.card_title, "A look at Stanford admissions")
            self.assertEqual(send.call_count, 2)
