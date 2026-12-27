import json
import os
import unittest
from unittest.mock import patch

import httpx
from langchain_ollama import ChatOllama

from agents.conversation_orchestrator.agent import ConversationOrchestrator, direct_card_title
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
        self.assertIs(model.reasoning, False)
        with patch.object(httpx.Client, "send", side_effect=httpx.ConnectError("offline")):
            with self.assertRaises((ConnectionError, httpx.ConnectError)):
                model.invoke("hello")
        self.cloud.assert_not_called()

    def test_cloud_tag_rejected(self):
        self.settings.update(LLM_PROVIDER="ollama", OLLAMA_MODEL="qwen3.5:cloud")
        with self.assertRaises(ProviderConfigError):
            create_model()
        self.cloud.assert_not_called()

    def test_local_profile_pick_skips_routing_only_after_learning_question(self):
        db = fixture()
        self.addCleanup(db.dispose)
        agent = ConversationOrchestrator(engine=db)
        self.addCleanup(agent.close)
        agent.set_profile({"interests": "coding"})

        def respond(request, **kwargs):
            body = json.loads(request.content)
            self.assertIs(body["think"], False)
            decision = dict(route="collect", acknowledgement="Got it.", changes={"academic_preferences": None})
            return httpx.Response(200, request=request, json={
                "model": body["model"], "done": True,
                "message": {"role": "assistant", "content": json.dumps(decision)}})

        with patch.object(httpx.Client, "send", side_effect=respond) as send:
            agent.ask("Research", history=[("Hi", "Which campus?")])
            self.assertEqual(agent.profile, {"interests": "coding"})
            prompt = "Would you prefer building projects, research, or an internship?"
            agent.ask("Research", history=[("I like coding", f"Great! **{prompt}**")])
            self.assertEqual(agent.profile, {"interests": "coding", "academic_preferences": "Research"})
            self.assertEqual(send.call_count, 1)

    def test_route_and_tool(self):
        self.settings.update(LLM_PROVIDER="ollama", OLLAMA_MODEL="qwen3.5:4b")
        db = fixture()
        self.addCleanup(db.dispose)
        agent = ConversationOrchestrator(engine=db)
        self.addCleanup(agent.close)

        def respond(request, **kwargs):
            body = json.loads(request.content)
            self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
            self.assertIs(body["think"], False)
            self.assertNotIn("parallel_tool_calls", body)
            message = {"role": "assistant", "thinking": "private test marker"}
            if body.get("format"):
                self.assertIn("route", body["format"]["properties"])
                message["content"] = json.dumps({"route": "data", "specialist_request": "Stanford admissions?"})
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

    def test_selective_thinking_in_requests_and_traces(self):
        self.enterContext(patch.dict(os.environ, DEBUG_ENABLED="true", DEBUG_LLM="true",
                                     DEBUG_LEVEL="DETAILED", DEBUG_LOG_TO_FILE="false",
                                     DEBUG_METRICS="true", DEBUG_PROMPTS="false"))
        sink = self.enterContext(patch("observability.formatter.write"))
        search = self.enterContext(patch("agents.college_research.agent.search"))
        rank = self.enterContext(patch("agents.college_recommendation.tools.recommend"))
        db = fixture()
        self.addCleanup(db.dispose)
        agent = ConversationOrchestrator(engine=db)
        self.addCleanup(agent.close)
        profile = dict(interests="coding", academic_preferences="research",
                       preferred_states=["CA"], budget=30000, residency="CA")
        agent.set_profile(profile)
        bodies = []

        def respond(request, **kwargs):
            body = json.loads(request.content)
            bodies.append(body)
            self.assertEqual(body["model"], "qwen3.5:4b")
            message = {"role": "assistant", "content": "Your college options"}
            if body.get("format"):
                # The router may reword the request and omit its comparison terms.
                message["content"] = json.dumps(dict(route=route, specialist_request="College options"))
            elif body.get("tools") and body["messages"][-1]["role"] == "user":
                tool = body["tools"][0]["function"]["name"]
                args = (dict(question="Programs", major="Computer Science")
                        if route == "research" else dict(profile=profile))
                message.update(content="", tool_calls=[{"function": {"name": tool, "arguments": args}}])
            return httpx.Response(200, request=request, json={
                "model": body["model"], "message": message, "done": True, "done_reason": "stop"})

        self.enterContext(patch.object(httpx.Client, "send", side_effect=respond))
        search.side_effect = [[{"content": "Evidence"}], [{"content": "Evidence"}], [], ValueError("failed")]
        rank.side_effect = [{"recommendations": [{"college": "Purdue"}]}] * 2 + [{"recommendations": []}]
        for route, question, thinking in [
            ("research", "Compare Stanford and Purdue CS.", True),
            ("research", "List Stanford CS courses.", False),
            ("research", "Compare CS programs with no evidence.", False),
            ("research", "Compare CS programs after an error.", False),
            ("recommend", "Why did Purdue rank higher?", True),
            ("recommend", "Find my top three.", False),
            ("recommend", "Explain my empty shortlist.", False),
        ]:
            with self.subTest(question=question):
                start = len(bodies)
                self.assertEqual(agent.ask(question), "Your college options")
                self.assertEqual([b["think"] for b in bodies[start:]], [False, False, thinking])
                if thinking:
                    self.assertFalse(bodies[-1].get("tools"))
        events = [call.args[0] for call in sink.call_args_list]
        self.assertEqual([r["details"]["think_mode"] for r in events if r["event"] == "llm.start"],
                         [b["think"] for b in bodies])
        self.assertEqual([r["details"]["done_reason"] for r in events if r["event"] == "llm.end"],
                         ["stop"] * len(bodies))
        self.assertEqual(direct_card_title("college", ["Purdue"], model=agent.model), "Your college options")
        self.assertFalse(bodies[-1]["think"])
        for body in bodies:
            options = body["options"]
            self.assertEqual(options["num_ctx"], 8192)
            self.assertEqual(options["num_predict"], 2048 if body["think"] else 1024)
            self.assertEqual(options["temperature"], 0.6 if body["think"] else 0.1)
        self.cloud.assert_not_called()
