"""Streamlit regression tests. Use a scripted router and offline lookups."""
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
from tests.test_collegeiq_service import MajorRouter
from tests.test_college_tools import test_engine as fixture


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.engine = fixture()
        self.addCleanup(self.engine.dispose)
        self.enterContext(patch("services.collegeiq.connect", return_value=self.engine))
        self.model = MajorRouter()
        self.enterContext(patch("agents.conversation_orchestrator.agent.create_model", return_value=self.model))
        self.app = AppTest.from_file(str(HERE / "app.py"), default_timeout=12).run()
        self.assertFalse(self.app.exception)

    def test_chat_and_rerun(self):
        prompt = "Would you prefer a software internship or a team coding project?"
        self.model.queue.append(dict(route="majors", question="Explore coding", changes={"interests": "coding"},
                                     follow_up={"field": "academic_preferences", "text": prompt}))
        with patch("agents.major_discovery.tools.search", return_value=[
                dict(cip_code="11.0701", name="Computer Science")]) as lookup:
            self.app.text_input(key="message").set_value("I love coding")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.warning)
            self.assertEqual(self.app.session_state["service"].profile["interests"], "coding")
            self.assertTrue(any(prompt in item.value for item in self.app.markdown))
            self.assertFalse(self.app.pills)
            self.app.button(key="savematch11.0701").click().run()
            self.app.button(key="topSaved").click().run()
            self.assertEqual(self.app.session_state["favorite_majors"], ["11.0701"])
            self.assertFalse(self.app.exception)
            lookup.assert_called_once()
            self.assertEqual(len(self.model.requests), 1)

    def test_pre_transcript_session_survives_service_reload(self):
        previous = SimpleNamespace(
            provider=self.app.session_state["service"].provider,
            profile={"interests": "Coding"}, turns=[("I enjoy Coding.", "Try Computer Science.")],
            matches=["11.0701"], chat=None, close=Mock(),
        )
        self.app.session_state["service"] = previous
        self.app.run()
        self.assertFalse(self.app.exception)
        previous.close.assert_called_once()
        service = self.app.session_state["service"]
        self.assertEqual(service.profile, previous.profile)
        self.assertEqual(service.turns, previous.turns)
        self.assertIn("building projects", service.transcript[-1][1])
        self.assertEqual(len(self.app.text_input), 1)
        self.assertFalse(self.model.requests)

    def test_chips_only_skip_chat_provider(self):
        with patch("services.collegeiq.search", return_value=[
                dict(cip_code="11.0701", name="Computer Science")]) as lookup:
            self.app.pills(key="interests").set_value(["Coding", "Robotics"])
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.warning)
            service = self.app.session_state["service"]
            self.assertEqual(service.profile["interests"], "Coding, Robotics")
            self.assertEqual(len(service.turns), 1)
            self.assertEqual(service.matches, ["11.0701"])
            self.assertFalse(self.app.pills)
            self.assertEqual(self.app.text_input(key="message").placeholder, "Ask a follow-up…")
            self.app.button(key="nav2").click().run()
            self.app.button(key="nav1").click().run()
            self.assertFalse(self.app.pills)
            lookup.assert_called_once()
            self.assertFalse(self.model.requests)

    def test_chips_and_question_share_one_turn(self):
        self.model.queue.append(dict(route="majors", question="What could I study?",
                                     changes={"interests": "Robotics"}))
        with patch("agents.major_discovery.tools.search", return_value=[
                dict(cip_code="14.1001", name="Electrical Engineering")]):
            self.app.pills(key="interests").set_value(["Robotics"])
            self.app.text_input(key="message").set_value("What could I study?")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.warning)
            self.assertEqual(len(self.model.requests), 1)
            self.assertEqual(self.model.requests[0]["message"], "I enjoy Robotics. What could I study?")

    def test_major_carousel(self):
        from services.collegeiq import MAJORS
        for key in (None, "nav2"):
            if key:
                self.app.button(key=key).click().run()
            titles = [b.label for b in self.app.button if (b.key or "").startswith("catalog")]
            self.assertCountEqual(titles, [major["name"] for major in MAJORS.values()])
            self.assertFalse(any(b.label.startswith("Explore") for b in self.app.button))
        self.app.button(key="savecatalog45.1001").click().run()
        self.app.button(key="topSaved").click().run()
        self.assertEqual(self.app.button(key="favorite45.1001").label, "Political Science")
        self.assertFalse(self.app.exception)
        self.assertFalse(self.model.requests)

    def test_journey_navigation(self):
        for key, title, page in [
            ("nav2", "Find your major", "Majors"),
            ("nav3", "Research colleges", "Colleges"),
            ("nav1", "Discover your interests", "Discover"),
        ]:
            link = self.app.button(key=key)
            self.assertEqual(link.label, title)
            link.click().run()
            self.assertEqual(self.app.session_state["page"], page)
            self.assertFalse(self.app.exception)
        self.assertFalse(self.model.requests)

    def test_top_three_requires_all_fields(self):
        service = self.app.session_state["service"]
        def check(disabled):
            self.app.run()
            self.assertFalse(self.app.exception)
            for key in ("find_top", "nav4"):
                self.assertEqual(self.app.button(key=key).disabled, disabled)

        check(True)
        full = dict(interests="Coding", academic_preferences="Research", budget=0,
                    residency="CA", preferred_states=["CA"])
        service.change(**full)
        check(False)
        for key, value in full.items():
            service.change(**{key: [] if key == "preferred_states" else None})
            check(True)
            service.change(**{key: value})
            check(False)
        service.results = {"recommendations": [], "skipped_missing_data": []}
        self.app.button(key="find_top").click().run()
        self.assertEqual(self.app.session_state["page"], "My Top 3")
        service.change(budget=None)
        check(True)
        self.assertEqual(self.app.session_state["page"], "Discover")
        self.assertFalse(self.model.requests)

    def test_colleges_comparison(self):
        self.app.button(key="nav3").click().run()
        self.app.button(key="addstanfordStanford").click().run()
        self.app.button(key="topCompare").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.dataframe[0].value["College"][0], "Stanford")
        self.assertFalse(self.model.requests)


if __name__ == "__main__":
    unittest.main()
