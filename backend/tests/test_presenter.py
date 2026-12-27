"""Offline card lifecycle tests. Database rows are synthetic."""
import os
from unittest import TestCase
from unittest.mock import patch

from services.collegeiq import CollegeIQ
from services.presenter import present
from tests.test_college_tools import test_engine as fixture


class CardTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LLM_PROVIDER="simulated", DEBUG_ENABLED="false"))
        self.app = CollegeIQ()
        self.app.engine = fixture()
        self.addCleanup(self.app.close)

    def test_comparison_before_profile_and_no_stale_results(self):
        self.app.ask("Compare Stanford and ASU")
        card = self.app.cards[0]
        self.assertEqual(card.kind, "colleges")
        schools = {row["college"]: row for row in card.items}
        self.assertEqual(set(schools), {"Stanford", "Arizona State University"})
        self.assertEqual(schools["Stanford"]["admissions"]["acceptance_rate_pct"], 10.25)
        self.assertEqual(schools["Stanford"]["costs"]["in_state_tuition_plus_fees"], 21)
        self.assertNotIn("admissions", schools["Arizona State University"])
        self.app.ask("What was Stanford's 2025 acceptance rate?")
        self.app.ask("Hello")
        self.assertEqual(self.app.cards, {0: card})
        self.assertEqual(self.app.profile, {})

    def test_chip_and_major_detail_use_different_turns(self):
        with patch("services.collegeiq.search", return_value=[{"cip_code": "11.0701", "name": "Computer Science"}]):
            self.app.choose(["Coding"])
        self.app.ask("What is Mechanical Engineering?")
        self.assertEqual(self.app.cards[0].items, ["11.0701"])
        self.assertEqual(self.app.cards[1].items, ["14.1901"])
        self.assertEqual(self.app.matches, ["11.0701"])
        self.app.change(interests="biology")
        self.assertIsNone(self.app.matches)
        self.assertEqual(self.app.cards[0].items, ["11.0701"])

    def test_research_then_ranking(self):
        hit = dict(college="Stanford", discipline="Computer Science", source_url="https://example.org/")
        with patch("agents.college_research.agent.search", return_value=[hit]) as fetch:
            self.app.ask("What are Stanford CS degree requirements?")
        fetch.assert_called_once()
        self.assertEqual(self.app.cards[0].kind, "research")
        self.assertEqual(self.app.cards[0].items, [hit])
        self.app.change(interests="Coding", academic_preferences="Research", budget=0,
                        residency="CA", preferred_states=["CA"])
        result = dict(majors_considered=["Computer Science"], recommendations=[dict(
            college="Stanford", discipline="Computer Science", score=82.5)])
        with patch("agents.college_recommendation.tools.recommend", return_value=result) as rank:
            self.app.ask("My top 3")
        rank.assert_called_once()
        self.assertEqual(self.app.cards[1].kind, "ranking")
        self.app.change(budget=22000)
        self.assertIsNone(self.app.results)
        self.assertEqual(self.app.cards[1].items[0]["score"], 82.5)

    def test_empty_results_and_unsupported_data_use_text(self):
        self.assertIsNone(present("research", [("search_college_programs", [])], "No evidence"))
        self.assertIsNone(present("majors", [("get_major_details", {})], "Unknown"))
        self.assertIsNone(present("data", [("get_admission_stats", {"admissions": []})], "Unknown"))
