"""Run the real router, middleware, specialist tools and presenter with offline HTTP."""
import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx2 as httpx
from openai import RateLimitError

from services.collegeiq import CollegeIQ
from services.presenter import card_group_title
from tests.test_college_tools import test_engine as fixture


def tool(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"call_{name}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}]}


def answer(text):
    return {"role": "assistant", "content": text}


class OpenRouterCards(unittest.TestCase):
    model = "nvidia/nemotron-3.5-super-vl:free"
    upstream = "Nvidia"
    provider_label = "NVIDIA"
    routine = {"enabled": False, "exclude": True}
    deep = {"enabled": True, "exclude": True}
    trace_setting = "think_mode"
    reasoning_field = "enabled"
    parallel_parameter = False

    def setUp(self):
        self.enterContext(patch.dict(os.environ, LLM_PROVIDER="openrouter", OPENROUTER_MODEL=self.model,
                                     OPENROUTER_API_KEY="dummy", DEBUG_ENABLED="true",
                                     DEBUG_LEVEL="DETAILED", DEBUG_LOG_TO_FILE="false",
                                     DEBUG_LLM="true"))
        self.sink = self.enterContext(patch("observability.formatter.write"))
        self.enterContext(patch.object(httpx.Client, "send", side_effect=self.respond))
        self.queue = []
        self.bodies = []
        self.app = CollegeIQ()
        self.app.engine = fixture()
        self.addCleanup(self.app.close)
        self.app.change(interests="robotics", academic_preferences="projects", budget=32789,
                        residency="CA", preferred_states=["CA"])
        self.recommendations = dict(majors_considered=["Computer Science"], recommendations=[
            dict(college="Stanford", discipline="Computer Science", score=81)])

    def respond(self, request, **kwargs):
        body = json.loads(request.content)
        self.bodies.append(body)
        self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(body["model"], self.model)
        self.assertNotIn("models", body)
        if self.parallel_parameter and body.get("tools"):
            self.assertIs(body["parallel_tool_calls"], False)
        else:
            self.assertNotIn("parallel_tool_calls", body)
        self.assertNotIn("reasoning_effort", body)
        self.assertIn(body["reasoning"], (self.routine, self.deep))
        self.assertTrue(body["reasoning"]["exclude"])
        self.assertFalse(body["provider"]["allow_fallbacks"])
        self.assertTrue(body["provider"]["require_parameters"])
        self.assertEqual(body["provider"]["data_collection"], "allow")
        message = self.queue.pop(0)
        if message == 429:
            return httpx.Response(429, request=request, headers={"Retry-After": "20",
                "X-RateLimit-Remaining": "0", "Authorization": "Bearer hidden-header"},
                json={"error": {"message": "Rate-limited upstream hidden-message", "metadata": {
                    "provider_name": self.upstream, "provider_code": 429, "raw": "hidden-body"}}})
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        return httpx.Response(200, request=request, json={
            "id": "example", "object": "chat.completion", "created": 1, "model": self.model, "provider": self.upstream,
            "choices": [{"index": 0, "message": message, "finish_reason": reason}]})

    def turn(self, question, route, lookup, reply):
        self.queue.extend([tool("Decision", route=route, specialist_request="Explore options",
                                card_title="A heading from the router"), lookup, answer(reply)])
        start = len(self.bodies)
        self.app.ask(question)
        router, selection, final = self.bodies[start:]
        self.assertEqual(router["tool_choice"]["function"]["name"], "Decision")
        for body in (router, selection):
            self.assertEqual(body["reasoning"], self.routine)
            self.assertEqual(body["max_completion_tokens"], 1024)
            self.assertNotIn("response_format", body)
        self.assertEqual(selection["messages"][-1]["role"], "user")
        self.assertEqual(final["messages"][-1]["role"], "tool")
        self.assertEqual(final["response_format"]["type"], "json_schema")
        spec = final["response_format"]["json_schema"]
        self.assertTrue(spec["strict"])
        self.assertFalse(spec["schema"]["additionalProperties"])
        self.assertEqual(set(spec["schema"]["required"]), {"answer", "card_title"})
        for field in ("answer", "card_title"):
            self.assertIn(f'"{field}"', final["messages"][0]["content"])
        self.assertFalse(self.queue)
        return final

    def test_all_specialists_generate_headings_in_answer_call(self):
        self.enterContext(patch("agents.college_research.agent.search", return_value=[
            dict(college="Stanford", discipline="Computer Science", source_url="https://example.org")]))
        self.enterContext(patch("agents.college_recommendation.tools.recommend",
                                return_value=self.recommendations))
        for question, route, lookup, heading, thinking, tokens in [
            ("Stanford admissions?", "data", tool("get_admission_stats", colleges=["Stanford"]),
             "Admission rates at Stanford University", False, 2048),
            ("Tell me about computer science", "majors", tool("get_major_details", major="Computer Science"),
             "What computer science students study", False, 2048),
            ("Stanford CS requirements?", "research", tool("search_college_programs",
             question="Courses", major="Computer Science"), "Computer science coursework at Stanford", True, 4096),
            ("Find my choices", "recommend", tool("recommend_colleges", profile=self.app.profile),
             "College matches for your interests", False, 2048),
            ("Why did Stanford rank higher?", "recommend", tool("recommend_colleges", profile=self.app.profile),
             "How Stanford fits your goals", True, 4096),
        ]:
            with self.subTest(route=route, thinking=thinking):
                reply = json.dumps({"answer": "See the program details.", "card_title": heading})
                final = self.turn(question, route, lookup, reply)
                self.assertEqual(final["reasoning"], self.deep if thinking else self.routine)
                self.assertEqual(final["max_completion_tokens"], tokens)
                self.assertEqual(self.app.turns[-1][1], "See the program details.")
                self.assertEqual(self.app.cards[len(self.app.turns)-1].title, heading)
        self.assertEqual(self.app.cards[4].items[0]["score"], 81)
        starts = [c.args[0]["details"] for c in self.sink.call_args_list if c.args[0]["event"] == "llm.start"]
        self.assertEqual([r[self.trace_setting] for r in starts],
                         [b["reasoning"][self.reasoning_field] for b in self.bodies])
        ends = [c.args[0]["details"] for c in self.sink.call_args_list if c.args[0]["event"] == "llm.end"]
        self.assertEqual([r["upstream_provider"] for r in ends], [self.provider_label] * len(self.bodies))
        self.assertEqual([r["token_limit"] for r in starts], [b["max_completion_tokens"] for b in self.bodies])

    def test_invalid_headings_preserve_cards_and_use_current_fallback(self):
        lookup = tool("get_admission_stats", colleges=["Stanford"])
        for heading in ("Stanford", "<b>Untrusted heading for you</b>", None, 42):
            self.turn("Stanford admissions?", "data", lookup,
                      json.dumps({"answer": "Result", "card_title": heading}))
            card = self.app.cards[len(self.app.turns)-1]
            self.assertEqual(card.title, "A heading from the router")
            self.assertEqual(card.answer, "Result")
            self.assertEqual(card.items[0]["admissions"]["acceptance_rate_pct"], 10.25)
        self.turn("Stanford admissions?", "data", lookup, '{"answer": "truncated')
        self.assertNotIn('{"answer"', self.app.turns[-1][1])
        self.assertIn(4, self.app.cards)

    def test_research_selection_updates_learning_preference_without_inference(self):
        self.app.change(interests="Math, Biology", academic_preferences=None, budget=None)
        self.app.turns = [("I enjoy Math and Biology.", "Here are your majors.")]
        self.app.ask("Research")
        self.assertFalse(self.bodies)
        self.assertFalse(self.app.chat.specialists)
        self.assertEqual(self.app.profile["academic_preferences"], "Research")
        self.assertIn("yearly budget", self.app.transcript[-1][1])

    def test_budget_and_location_replies_skip_inference(self):
        self.app.change(budget=None, residency=None, preferred_states=[])
        self.app.turns = [("Research", "Got it.")]
        self.app.ask("$40,000")
        self.assertEqual(self.app.profile["budget"], 40000)
        self.app.ask("California")
        self.assertEqual(self.app.profile["residency"], "CA")
        self.app.ask("Arizona, California, AZ")
        self.assertEqual(self.app.profile["preferred_states"], ["AZ", "CA"])
        self.assertFalse(self.bodies)
        self.assertFalse(self.app.chat.specialists)

    def test_stanford_card_resumes_unanswered_budget_with_no_extra_calls(self):
        self.app.change(interests="coding and robotics", academic_preferences=None,
                        budget=None, residency=None, preferred_states=[])
        self.app.turns = [("I like coding and robotics", "Thanks for sharing.")]
        self.queue.extend([
            tool("Decision", route="collect", changes={"academic_preferences": "Research"},
                 acknowledgement="Thanks for sharing.", follow_up={
                     "field": "budget", "text": "What is your target annual tuition and fees in dollars?"}),
            tool("Decision", route="data", specialist_request="What is Stanford's acceptance rate?",
                 acknowledgement="None", clarification="None", card_title="None", changes={}, follow_up=None),
            tool("get_admission_stats", colleges=["Stanford University"], year=2023),
            answer(json.dumps(dict(answer="Stanford admissions. https://example.org/?year=2023",
                                   card_title="A look at Stanford admissions"))),
        ])
        self.app.ask("Alright, I like to do research")
        self.app.ask("what is the acceptance rate at standford?")
        self.assertEqual(self.app.cards[2].kind, "colleges")
        self.assertIn("target annual tuition", self.app.transcript[1][1])
        self.assertTrue(self.app.transcript[2][1].endswith("**What’s your yearly budget for tuition and fees?**"))
        self.app.ask("$25,000")
        self.assertEqual(self.app.profile["budget"], 25000)
        self.assertIn("live in", self.app.transcript[-1][1])
        self.assertEqual(len(self.bodies), 4)
        events = [c.args[0] for c in self.sink.call_args_list if c.args[0]["event"] == "service.follow_up"]
        self.assertEqual([(r["name"], r["details"]["field"], r["details"]["source"]) for r in events],
                         [("displayed", "budget", "router"), ("displayed", "budget", "template"),
                          ("displayed", "residency", "template")])

    def test_placeholder_decision_still_returns_recommendation_cards(self):
        decision = dict(route="recommend", specialist_request="Rank my top three colleges.",
                        acknowledgement="None", clarification="None", changes={}, follow_up=None,
                        card_title="None")
        self.queue.extend([tool("Decision", **decision), tool("recommend_colleges", profile=self.app.profile),
                           answer(json.dumps(dict(answer="Here are your matches.", card_title="null")))])
        with patch("agents.college_recommendation.tools.recommend", return_value=self.recommendations) as rank:
            self.app.ask("What are my top 3 colleges?")
        rank.assert_called_once()
        self.assertEqual(len(self.bodies), 3)
        self.assertEqual(self.app.cards[0].items[0]["college"], "Stanford")
        self.assertEqual(card_group_title(self.app.cards[0]), "Your top college match")
        records = [c.args[0] for c in self.sink.call_args_list]
        self.assertFalse(any(r["event"] == "graph.validation_error" for r in records))
        raw = next(r["details"]["response"] for r in records if r["event"] == "llm.end")
        self.assertEqual(raw["tool_calls"][0]["args"], decision)
        self.assertEqual(records[-1]["details"]["status"], "success")

    def test_bad_optional_question_keeps_usable_request(self):
        self.queue.extend([tool("Decision", route="data", specialist_request="Stanford admissions?",
                                clarification="No clarification needed."),
                           tool("get_admission_stats", colleges=["Stanford"]),
                           answer(json.dumps(dict(answer="Admission rate is 10.25%.", card_title=None)))])
        self.app.ask("Stanford admissions?")
        self.assertEqual(len(self.bodies), 3)
        self.assertIn(0, self.app.cards)
        fallbacks = [c.args[0]["details"] for c in self.sink.call_args_list
                     if c.args[0]["event"] == "service.fallback"]
        self.assertIn(dict(field="clarification", reason="invalid_question"), fallbacks)

    def test_invalid_decisions_report_field_and_do_not_delegate(self):
        for field, args in [
            ("clarification", dict(route="collect", clarification="Missing question mark")),
            ("specialist_request", dict(route="recommend", specialist_request="  NuLL ")),
            ("route", dict(route="unknown")),
        ]:
            with self.subTest(field=field):
                self.sink.reset_mock()
                self.queue.append(tool("Decision", **args))
                self.app.ask("What are my options?")
                error, = [c.args[0]["details"] for c in self.sink.call_args_list
                          if c.args[0]["event"] == "graph.validation_error"]
                self.assertEqual(error["field"], field)
                self.assertIn("rephrase", self.app.turns[-1][1])
                self.assertFalse(self.app.chat.specialists)

    def test_invalid_router_state_is_logged_and_can_be_corrected(self):
        self.app.change(residency=None, preferred_states=[])
        self.queue.append(tool("Decision", route="collect", acknowledgement="Got it.",
                               changes={"residency": "private-invalid-value"}))
        self.app.ask("Let me update my home state")
        self.assertNotIn("residency", self.app.profile)
        self.assertEqual(self.app.transcript[-1][1], "Which US state do you currently live in?")
        records = [call.args[0] for call in self.sink.call_args_list]
        error, = [r["details"] for r in records if r["event"] == "graph.validation_error"]
        self.assertEqual(error["field"], "changes.residency")
        self.assertEqual(error["error_type"], "value_error")
        self.assertEqual(error["reason"], "invalid_state_code")
        self.assertEqual(error["provider"], "openrouter")
        self.assertEqual(error["input"], "private-invalid-value")
        self.assertEqual(records[-1]["details"]["status"], "recovered")
        self.assertEqual(records[-1]["details"]["errors"], 1)
        self.app.ask("California")
        self.assertEqual(self.app.profile["residency"], "CA")
        self.assertIn("study in", self.app.transcript[-1][1])
        self.assertEqual(len(self.bodies), 1)

    def test_custom_home_state_question_uses_local_answer(self):
        self.app.change(budget=None, residency=None, preferred_states=[])
        self.queue.append(tool("Decision", route="collect", acknowledgement="Got it. What's your home state?",
                               changes={"budget": 15000},
                               follow_up={"field": "residency", "text": "What's your home state?"}))
        self.app.ask("My annual tuition budget is fifteen thousand dollars.")
        self.app.ask("California")
        self.assertEqual(self.app.profile["residency"], "CA")
        self.assertEqual(len(self.bodies), 1)

    def test_interest_cards_and_one_follow_up_share_a_single_routing_call(self):
        self.app.change(interests=None, academic_preferences=None, budget=None,
                        residency=None, preferred_states=[])
        prompt = "What kind of academic experience appeals to you—hands-on projects, research, internships, or something else?"
        title = "Majors for coding and robotics"
        self.queue.append(tool("Decision", route="collect", changes={"interests": "coding and robotics"},
                               acknowledgement="Thanks for sharing! Coding and robotics are great interests. " + prompt,
                               follow_up={"field": "academic_preferences", "text": prompt}, card_title=title))
        codes = ["14.1001", "14.1901", "11.0701"]
        with patch("services.collegeiq.search", return_value=[{"cip_code": c} for c in codes]) as lookup:
            self.app.ask("I like coding and robotics")
            self.assertEqual(self.app.cards[0].items, codes)
            self.assertEqual(self.app.cards[0].title, title)
            self.assertEqual(self.app.transcript[-1][1].count(prompt), 1)
            self.assertNotIn("?", self.app.cards[0].answer)
            self.app.ask("Research")
            lookup.assert_called_once_with(self.app.engine, "coding and robotics")
        self.assertEqual(self.app.profile["academic_preferences"], "Research")
        self.assertEqual(len(self.app.cards), 1)
        self.assertFalse(self.app.chat.specialists)
        body, = self.bodies
        schema = body["tools"][0]["function"]["parameters"]["properties"]
        self.assertNotIn("question", schema)
        self.assertTrue({"specialist_request", "acknowledgement", "clarification"} <= schema.keys())
        events = [c.args[0] for c in self.sink.call_args_list if c.args[0]["event"] == "service.card"]
        self.assertEqual([(r["name"], r["details"]["reason"]) for r in events],
                         [("displayed", "interests changed"), ("suppressed", "no new interests")])

    def test_research_timestamps_and_long_titles(self):
        stamp = datetime(2026, 12, 20, 19, 21, 20, 510183, tzinfo=timezone.utc)
        row = dict(title="Research", retrieved_at=stamp, source_url="https://example.org",
                   section="Opportunities", content="Program details", similarity=0.8)
        self.enterContext(patch("agents.college_research.tools.search.generate_embeddings",
                                return_value=[[0.1] * 1024]))
        self.enterContext(patch("agents.college_research.tools.search.read_rows", return_value=[row, row]))
        self.app.change(academic_preferences=None)
        self.app.turns = [("I like coding.", "Here are your majors.")]
        for majors, heading in [
            (["Mathematics"], "Mathematics Research Opportunities at Stanford, UC Berkeley, UCLA, Purdue, and ASU"),
            (["Electrical Engineering", "Mechanical Engineering", "Computer Science"],
             "Undergraduate research in Electrical Engineering, Mechanical Engineering, and Computer Science"),
        ]:
            with self.subTest(majors=majors):
                question = "What undergraduate research opportunities are available?"
                calls = []
                for i, major in enumerate(majors):
                    call = tool("search_college_programs", question=question, major=major)["tool_calls"][0]
                    call["id"] = f"lookup_{i}"
                    calls.append(call)
                self.queue.extend([tool("Decision", route="research", specialist_request=question, card_title=None),
                                   dict(role="assistant", content=None, tool_calls=calls),
                                   answer(json.dumps(dict(answer="See the programs.", card_title=heading)))])
                self.sink.reset_mock()
                self.app.ask(question)
                self.assertNotIn("academic_preferences", self.app.profile)
                final = self.bodies[-1]
                self.assertEqual(final["reasoning"], self.deep)
                self.assertEqual(final["max_completion_tokens"], 4096)
                card = self.app.cards[len(self.app.turns) - 1]
                self.assertEqual(len(card.items), 10 * len(majors))
                self.assertEqual(card.items[0]["retrieved_at"], stamp.isoformat())
                self.assertEqual(card.kind, "research")
                self.assertIsNone(card.title)
                events = [c.args[0] for c in self.sink.call_args_list if c.args[0]["event"] == "service.title"]
                self.assertEqual([e["name"] for e in events], ["missing", "rejected", "selected"])
                self.assertEqual(events[1]["details"]["reason"], "character_count")
                self.assertEqual(events[2]["details"]["source"], "fallback")
                self.assertEqual(events[2]["details"]["title"], card_group_title(card))
                self.assertIn("Mathematics" if len(majors) == 1 else "programs", card_group_title(card))
                self.assertFalse(self.queue)
        self.assertEqual(len(self.bodies), 6)

    def test_malformed_tool_result_is_reported_without_leaking_payload(self):
        with patch("agents.college_research.agent.search", return_value=[{"bad": {"invalid-payload"}}]):
            self.turn("Stanford CS requirements?", "research", tool("search_college_programs",
                      question="Courses", major="Computer Science"),
                      json.dumps(dict(answer="Cannot verify.", card_title=None)))
        self.assertFalse(self.app.cards)
        records = [c.args[0] for c in self.sink.call_args_list]
        error, = [r for r in records if r["event"] == "service.error"]
        self.assertEqual(error["details"]["tool"], "search_college_programs")
        self.assertNotIn("invalid-payload", json.dumps(error))
        self.assertEqual(records[-1]["details"]["status"], "recovered")

    def test_direct_actions_have_one_request_per_new_deck(self):
        self.queue.extend([answer("Majors for building intelligent systems"),
                           answer("Colleges for future computer scientists")])
        with patch("services.collegeiq.search", return_value=[dict(cip_code="11.0701", name="Computer Science")]):
            self.app.choose(["Coding"])
            self.app.choose(["Coding"])
        self.app.results = self.recommendations
        self.app.shortlist(in_chat=True)
        self.app.shortlist(in_chat=True)
        self.assertEqual(len(self.bodies), 2)
        self.assertIn("returned majors", self.bodies[0]["messages"][0]["content"])
        self.assertIn("shortlisted colleges", self.bodies[1]["messages"][0]["content"])
        for body in self.bodies:
            self.assertEqual(body["max_completion_tokens"], 512)
            self.assertEqual(body["reasoning"], self.routine)
            self.assertNotIn("32789", str(body))
            self.assertNotIn("robotics", str(body))
            self.assertNotIn("tools", body)
        self.assertEqual(self.app.cards[1].title, "Majors for building intelligent systems")
        self.assertEqual(self.app.cards[3].title, "Colleges for future computer scientists")

    def test_empty_research_does_not_enable_thinking_or_create_cards(self):
        with patch("agents.college_research.agent.search", return_value=[]):
            final = self.turn("Compare CS programs", "research", tool("search_college_programs",
                              question="Programs", major="Computer Science"),
                              json.dumps({"answer": "No evidence found.", "card_title": None}))
        self.assertEqual(final["reasoning"], self.routine)
        self.assertEqual(final["max_completion_tokens"], 2048)
        self.assertFalse(self.app.cards)

    def test_rate_limit_does_not_retry_or_switch_models(self):
        self.queue.append(429)
        with self.assertRaises(RateLimitError):
            self.app.ask("Stanford admissions?")
        self.assertEqual(len(self.bodies), 1)
        records = [c.args[0] for c in self.sink.call_args_list]
        error, = [r["details"] for r in records if r["event"] == "llm.error"]
        self.assertEqual(error["model"], self.model)
        self.assertEqual(error["provider"], "openrouter")
        self.assertEqual(error["upstream_provider"], self.provider_label)
        self.assertEqual(error["error_category"], "rate_limit")
        self.assertEqual(error["error_source"], "upstream")
        self.assertEqual(error["retry_after"], 20)
        self.assertEqual(error["rate_limit_remaining"], 0)
        self.assertNotIn("hidden-", json.dumps(records))


class IntellectCards(OpenRouterCards):
    model = "prime-intellect/intellect-4:free"
    upstream = provider_label = "PrimeIntellect"
    routine = {"effort": "low", "exclude": True}
    deep = {"effort": "high", "exclude": True}
    trace_setting = "reasoning_effort"
    reasoning_field = "effort"
    parallel_parameter = True
