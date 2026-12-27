import os
import unittest
from unittest.mock import patch

from services.collegeiq import CollegeIQ
from tests.test_college_tools import test_engine as fixture


class SimulatedChatTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LLM_PROVIDER="simulated"))
        self.hosted = self.enterContext(patch("llm.provider.ChatOpenAI", side_effect=AssertionError))
        self.local = self.enterContext(patch("llm.provider.ChatOllama", side_effect=AssertionError))
        self.app = CollegeIQ()
        self.app.engine = fixture()
        self.addCleanup(self.app.close)

    def tearDown(self):
        self.hosted.assert_not_called()
        self.local.assert_not_called()

    def test_guided_chat_and_real_tool_dispatch(self):
        with patch("services.collegeiq.search", return_value=[
                dict(name="Computer Science", cip_code="11.0701")]) as lookup:
            self.app.ask("I like coding and robotics")
            lookup.assert_called_once()
        self.assertFalse(self.app.chat.specialists)
        self.assertEqual(self.app.cards[0].kind, "majors")
        self.assertEqual(self.app.matches, ["11.0701"])
        self.assertIn("building projects", self.app.transcript[-1][1])
        for message in ["I like hands-on projects", "$40k", "I live in California", "CA and Arizona"]:
            self.app.ask(message)
        self.assertEqual(self.app.profile, dict(interests="coding and robotics",
                         academic_preferences="I like hands-on projects", budget=40000,
                         residency="CA", preferred_states=["CA", "AZ"]))
        result = dict(majors_considered=["Computer Science"], recommendations=[
            dict(college="Stanford", discipline="Computer Science")])
        with patch("agents.college_recommendation.tools.recommend", return_value=result) as rank:
            self.app.ask("Show my top 3")
            rank.assert_called_once()
        self.assertEqual(self.app.results, result)
        self.assertIn("Stanford", self.app.turns[-1][1])

    def test_explicit_major_request_uses_specialist(self):
        with patch("agents.major_discovery.tools.search", return_value=[
                dict(name="Computer Science", cip_code="11.0701")]) as search:
            self.app.ask("What majors suit my interest in robotics?")
        search.assert_called_once()
        self.assertEqual(set(self.app.chat.specialists), {"majors"})
        self.assertEqual(self.app.cards[0].items, ["11.0701"])

    def test_ambiguous_cost_resolves_after_clarification(self):
        self.app.change(interests="coding", academic_preferences="Research")
        self.app.ask("How much does it cost?")
        self.assertEqual(self.app.transcript[-1][1], "Which college do you mean?")
        self.assertFalse(self.app.cards)
        self.assertFalse(self.app.chat.specialists)
        self.app.ask("Stanford")
        self.assertIsNone(self.app.chat.clarification)
        self.assertEqual(self.app.cards[1].items[0]["college"], "Stanford")
        self.assertIn("yearly budget", self.app.transcript[-1][1])
        self.app.ask("How much does it cost?")
        self.assertEqual(self.app.cards[2].items[0]["college"], "Stanford")
        self.assertIn("yearly budget", self.app.transcript[-1][1])

    def test_skip_with_a_side_question_still_answers_and_leaves_interests_open(self):
        self.app.ask("Skip this for now. What is Stanford's acceptance rate?")
        self.assertEqual(self.app.cards[0].kind, "colleges")
        self.assertIn("10.25%", self.app.turns[-1][1])
        self.assertIn("subjects or activities", self.app.transcript[-1][1])
        self.assertEqual(self.app.profile, {})

    def test_data_and_major_questions_do_not_fill_profile(self):
        for question, expected in [
            ("What was Stanford’s fall 2023 acceptance rate?", "10.25%"),
            ("Stanford tuition?", "$21"),
            ("What is Computer Science?", "Computer Science"),
            ("What was Stanford's 2025 acceptance rate?", "2023 reporting year only"),
        ]:
            self.app.ask(question)
            self.assertIn(expected, self.app.turns[-1][1])
            self.assertEqual(self.app.profile, {})

    def test_research_uses_the_requested_campus(self):
        with patch("agents.college_research.agent.search", return_value=[
                dict(college="Stanford", discipline="Computer Science", source_url="https://example.org")]) as lookup:
            self.app.ask("What are Stanford CS degree requirements?")
            self.assertEqual(lookup.call_args.kwargs["schools"], ["stanford"])
            self.assertEqual(lookup.call_args.kwargs["major"], "Computer Science")
            self.assertIn("https://example.org", self.app.turns[-1][1])
