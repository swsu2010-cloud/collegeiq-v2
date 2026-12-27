"""Streamlit regression tests. Use a scripted router and offline lookups."""
import os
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
        self.enterContext(patch.dict(os.environ, COLLEGEIQ_SHOW_DEBUG="0"))
        self.engine = fixture()
        self.addCleanup(self.engine.dispose)
        self.enterContext(patch("services.collegeiq.connect", return_value=self.engine))
        self.model = MajorRouter()
        self.enterContext(patch("agents.conversation_orchestrator.agent.create_model", return_value=self.model))
        self.enterContext(patch("agents.card_response.create_model", return_value=self.model))
        self.app = AppTest.from_file(str(HERE / "app.py"), default_timeout=12).run()
        self.assertFalse(self.app.exception)

    def test_welcome_and_progress(self):
        def page():
            return " ".join(el.proto.body for el in self.app.get("html"))

        self.assertIn("What sparks your curiosity?", page())
        self.assertIn("0 of 5 complete", page())
        self.assertTrue(self.app.pills)
        self.app.session_state["service"].change(interests="Art", budget=0)
        self.app.run()
        self.assertIn("2 of 5 complete", page())
        self.assertNotIn("What sparks your curiosity?", page())
        self.assertFalse(self.app.pills)
        self.assertFalse(self.model.requests)

    def test_learning_question_offers_study_preferences(self):
        from chat_replies import reply_choices
        choices = reply_choices("How would you like to learn in college?", None, [], [])
        self.assertEqual(choices, ["Hands-on projects", "Research", "Internships"])

    def test_chat_and_rerun(self):
        prompt = "Would you prefer a software internship or a team coding project?"
        self.model.queue.append(dict(route="majors", specialist_request="Explore coding", changes={"interests": "coding"},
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
            self.app.button(key="heart_turn0_11.0701").click().run()
            self.assertEqual(self.app.button(key="heart_turn0_11.0701").label, "♥")
            self.assertEqual(self.app.session_state["favorite_majors"], ["11.0701"])
            self.assertFalse(self.app.exception)
            lookup.assert_called_once()
            self.assertEqual(len(self.model.requests), 1)

    def test_free_route_limit_shows_notice_without_retry(self):
        error = RuntimeError("provider details")
        error.status_code = 429
        error.response = SimpleNamespace(headers={"retry-after": "25"})
        with patch.dict(os.environ, LLM_PROVIDER="openrouter", OPENROUTER_MODEL="nvidia/nemotron-3.5-super-vl:free"), \
             patch("services.collegeiq.CollegeIQ.ask", side_effect=error) as ask:
            self.app.run()
            self.assertFalse(any("OpenRouter" in c.value for c in self.app.caption))
            os.environ["COLLEGEIQ_SHOW_DEBUG"] = "1"
            self.app.run()
            self.assertTrue(any("nvidia/nemotron-3.5-super-vl:free" in c.value for c in self.app.caption))
            self.app.text_input(key="message").set_value("Stanford tuition?")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertTrue(any("request limit" in w.value for w in self.app.warning))
            self.assertTrue(any("25 seconds" in w.value for w in self.app.warning))
            ask.assert_called_once()

    def test_trace_ends_before_streamlit_rerun(self):
        self.model.queue.append(dict(route="majors", specialist_request="Explore coding", changes={"interests": "coding"}))
        with patch.dict(os.environ, DEBUG_ENABLED="true", DEBUG_LEVEL="DETAILED"), \
             patch("observability.formatter.write") as write, \
             patch("agents.major_discovery.tools.search", return_value=[
                 dict(cip_code="11.0701", name="Computer Science")]):
            self.app.text_input(key="message").set_value("I love coding")
            self.app.button(key="send").click().run()
            self.app.run()
        self.assertFalse(self.app.exception)
        rows = [call.args[0] for call in write.call_args_list]
        self.assertEqual(len({r["request_id"] for r in rows}), 1)
        self.assertEqual([r["event"] for r in rows if r["event"].startswith(("frontend.", "request."))],
                         ["request.start", "frontend.input", "frontend.response", "request.summary"])
        self.assertEqual(rows[-1]["details"]["agents"], 2)
        self.assertEqual(rows[-1]["details"]["tools"], 1)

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

    def test_chips_only_skip_routing(self):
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
            self.assertEqual(self.app.text_input(key="message").placeholder, "Ask about a major or college…")
            self.app.button(key="heart_stanford").click().run()
            self.app.button(key="favStanford").click().run()
            next(b for b in self.app.button if b.label == "Compare").click().run()
            self.app.button(key="back").click().run()
            self.assertFalse(self.app.pills)
            lookup.assert_called_once()
            self.assertFalse(self.model.requests)

    def test_chips_and_question_share_one_turn(self):
        self.model.queue.append(dict(route="majors", specialist_request="What could I study?",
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

    def test_biology_has_one_heading_above_the_major_cards(self):
        from llm.simulated import SimulatedChat
        rows = [dict(cip_code="26.0101", name="Biology"), dict(cip_code="42.0101", name="Psychology")]
        with patch("agents.conversation_orchestrator.agent.create_model", return_value=SimulatedChat()), \
             patch("services.collegeiq.search", return_value=rows):
            self.app.text_input(key="message").set_value("I like Biology.")
            self.app.button(key="send").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len([b for b in self.app.button if (b.key or "").startswith("open_choice_")]), 2)
        headings = [el.proto.body for el in self.app.get("html") if 'class="card-group-title"' in el.proto.body]
        self.assertEqual(len(headings), 1)
        self.assertIn("Majors for your interest in biology", headings[0])
        self.assertIn('data-deck="turn0_" data-count="2"', headings[0])
        self.assertIn("?", self.app.markdown[-1].value)

    def test_follow_up_does_not_hide_coding_and_robotics_cards(self):
        prompt = "Would you prefer hands-on projects, research or internships?"
        self.model.queue.append(dict(route="collect", changes={"interests": "coding and robotics"},
                                     acknowledgement="Thanks for sharing! " + prompt,
                                     follow_up={"field": "academic_preferences", "text": prompt},
                                     card_title="Majors for coding and robotics"))
        codes = ["14.1001", "14.1901", "11.0701"]
        with patch("services.collegeiq.search", return_value=[{"cip_code": c} for c in codes]) as lookup:
            self.app.text_input(key="message").set_value("I like coding and robotics")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(sum(m.value.count(prompt) for m in self.app.markdown), 1)
            for code in codes:
                self.assertTrue(self.app.button(key="open_choice_turn0_" + code).label)
            self.app.button(key="reply_Research").click().run()
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertIn("yearly budget", self.app.markdown[-1].value)
            lookup.assert_called_once()
        self.assertEqual(len(self.model.requests), 1)

    def test_research_pick_advances_to_budget_without_a_new_deck(self):
        with patch("services.collegeiq.search", return_value=[dict(cip_code="27.0101", name="Mathematics")]):
            self.app.pills(key="interests").set_value(["Math", "Biology"])
            self.app.button(key="send").click().run()
        self.app.button(key="reply_Research").click().run()
        self.app.button(key="send").click().run()
        self.assertFalse(self.app.exception)
        service = self.app.session_state["service"]
        self.assertEqual(service.profile["academic_preferences"], "Research")
        self.assertEqual(list(service.cards), [0])
        self.assertFalse(self.model.requests)
        self.assertIn("yearly budget", self.app.markdown[-1].value)

    def test_research_group_without_a_generated_heading(self):
        from services.presenter import present
        hits = [dict(college=name, discipline="Mathematics", source_url="https://example.org")
                for name in ("Stanford", "Stanford", "Purdue")]
        service = self.app.session_state["service"]
        service.turns = [("Math research opportunities?", "Program details.")]
        service.cards[0] = present("research", [("search_college_programs", hits)], "Program details.")
        self.app.run()
        self.assertFalse(self.app.exception)
        heading, = [el.proto.body for el in self.app.get("html") if 'class="card-group-title"' in el.proto.body]
        self.assertIn("Mathematics", heading)
        self.assertIn('data-deck="turn0_" data-count="2"', heading)
        self.assertIn("Stanford", self.app.button(key="open_choice_turn0_0").label)
        self.assertIn("Purdue", self.app.button(key="open_choice_turn0_1").label)

    def test_compact_major_card_and_removed_navigation(self):
        keys = [b.key or "" for b in self.app.button]
        self.assertFalse(any(k.startswith(("catalog", "topDiscover", "topCompare")) for k in keys))
        with patch("services.collegeiq.search", return_value=[dict(cip_code="45.1001", name="Political Science")]):
            self.app.pills(key="interests").set_value(["Politics"])
            self.app.button(key="send").click().run()
        self.assertFalse(self.app.expander)
        self.app.button(key="heart_turn0_45.1001").click().run()
        self.assertEqual(self.app.button(key="fav45.1001").label, "Political Science")
        self.app.button(key="heart_rail45.1001").click().run()
        self.assertEqual(self.app.session_state["favorite_majors"], [])
        self.assertFalse(self.app.exception)
        self.assertFalse(self.model.requests)

    def test_college_navigation_and_favourite(self):
        self.assertFalse(any((b.key or "").startswith("nav") for b in self.app.button))
        self.assertEqual(len([b for b in self.app.button if (b.key or "").startswith("visit_")]), 5)
        self.app.button(key="heart_stanford").click().run()
        self.assertEqual(self.app.button(key="favStanford").label, "Stanford")
        self.assertFalse(any(b.label == "Compare favourites" for b in self.app.button))
        self.app.button(key="favStanford").click().run()
        next(b for b in self.app.button if b.label == "Unsave").click().run()
        self.assertEqual(self.app.session_state["page"], "Discover")
        self.assertEqual(self.app.button(key="heart_stanford").label, "♡")
        self.assertFalse(self.app.session_state["saved"])
        self.assertFalse(self.model.requests)

    def test_carousel_prioritizes_recent_saves_and_restores_catalog_order(self):
        def order():
            self.assertFalse(self.app.exception)
            return [b.label for b in self.app.button if (b.key or "").startswith("visit_")]

        original = order()
        self.app.button(key="heart_asu").click().run()
        self.assertEqual(order(), ["Arizona State", *original[:-1]])
        self.app.button(key="visit_ucla").click().run()
        next(b for b in self.app.button if b.label == "Save").click().run()
        self.assertEqual(order(), ["UCLA", "Arizona State", "Stanford", "UC Berkeley", "Purdue"])
        self.assertEqual(self.app.session_state["saved"], ["Arizona State University", "UCLA"])
        self.app.button(key="heart_railUCLA").click().run()
        self.assertEqual(order(), ["Arizona State", *original[:-1]])
        self.app.button(key="heart_asu").click().run()
        self.assertEqual(order(), original)
        self.assertFalse(self.model.requests)

    def test_favourites_groups_and_count_follow_saved_items(self):
        from services.collegeiq import CAMPUSES, MAJORS
        self.app.session_state["saved"] = list(CAMPUSES)
        self.app.session_state["favorite_majors"] = list(MAJORS)
        self.app.run()
        self.assertFalse(self.app.exception)
        for code, major in MAJORS.items():
            button = self.app.button(key="fav"+code)
            self.assertEqual(button.label, major["name"])
            self.assertTrue(button.proto.icon)
        self.assertTrue(any(f'My Favourites <span class="major-count">{len(CAMPUSES) + len(MAJORS)}</span>'
                            in el.proto.body for el in self.app.get("html")))
        self.app.session_state["saved"] = []
        self.app.session_state["favorite_majors"] = ["11.0701"]
        self.app.run()
        self.assertFalse(any('class="eyebrow">Colleges<' in el.proto.body for el in self.app.get("html")))
        self.app.button(key="heart_rail11.0701").click().run()
        self.assertTrue(any("Save a college or major" in c.value for c in self.app.caption))
        self.assertFalse(self.model.requests)

    def test_profile_power_button_resets_only_after_confirmation(self):
        service = self.app.session_state["service"]
        service.change(interests="Biology")
        service.turns = [("I like biology", "Great.")]
        self.app.button(key="heart_stanford").click().run()
        self.app.button(key="restart").click().run()
        self.assertEqual(self.app.session_state["saved"], ["Stanford"])
        self.assertEqual(service.profile["interests"], "Biology")
        next(b for b in self.app.button if b.label == "Clear this session").click().run()
        self.assertFalse(self.app.exception)
        fresh = self.app.session_state["service"]
        self.assertFalse(fresh.profile)
        self.assertFalse(fresh.turns)
        self.assertFalse(self.app.session_state["saved"])
        self.assertEqual(self.app.session_state["page"], "Discover")
        self.assertFalse(self.model.requests)

    def test_profile_only_displays_shared_details(self):
        service = self.app.session_state["service"]

        def fields():
            self.app.run()
            self.assertFalse(self.app.exception)
            self.assertFalse(any((b.key or "").startswith("field_") for b in self.app.button))
            return [el.proto.body for el in self.app.get("html") if '<div class="field">' in el.proto.body]

        self.assertEqual(fields(), [])
        service.change(interests="Biology")
        interests, = fields()
        self.assertIn("Biology", interests)
        service.change(budget=0)
        self.assertIn("$0", fields()[1])
        service.change(interests=None)
        budget, = fields()
        self.assertIn("Annual tuition", budget)
        self.assertFalse(self.model.requests)

    def test_location_clarification_and_correction(self):
        service = self.app.session_state["service"]
        service.change(interests="Coding", academic_preferences="Research")
        service.turns = [("Research", "Got it.")]
        self.app.run()
        for reply, expected in [("-1", "whole dollars"), ("$40k", "live in"),
                                ("XX", "currently live in"), ("California", "study in"),
                                ("Arizona, XX", "US states")]:
            self.app.text_input[0].set_value(reply)
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertIn(expected, self.app.markdown[-1].value)
        self.assertEqual(service.profile["budget"], 40000)
        self.assertEqual(service.profile["residency"], "CA")
        self.assertNotIn("preferred_states", service.profile)
        self.app.button(key="reply_Arizona").click().run()
        self.app.button(key="send").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(service.profile["preferred_states"], ["AZ"])
        self.assertFalse(self.app.button(key="find_top").disabled)
        self.assertFalse(self.model.requests)

    def test_inline_questions_and_editable_answers(self):
        from llm.simulated import SimulatedChat
        service = self.app.session_state["service"]
        with patch("agents.conversation_orchestrator.agent.create_model", return_value=SimulatedChat()), \
             patch("services.collegeiq.search", return_value=[dict(cip_code="11.0701", name="Computer Science")]):
            self.app.pills(key="interests").set_value(["Coding"])
            self.app.button(key="send").click().run()
            for option in ("Hands-on projects", "$40,000", "California", "Arizona"):
                before = len(service.turns)
                prompt = self.app.markdown[-1].value
                self.assertNotIn("\n", prompt)
                self.assertIn("?**", prompt)
                self.assertEqual(sum("?**" in m.value for m in self.app.markdown), 1)
                self.assertEqual(self.app.button(key="reply_"+option).proto.type, "secondary")
                self.app.button(key="reply_"+option).click().run()
                self.assertEqual(self.app.button(key="reply_"+option).proto.type, "primary")
                self.assertEqual(len(service.turns), before)
                self.assertEqual(self.app.text_input[0].value, option)
                if option == "$40,000":
                    self.app.button(key="reply_$25,000").click().run()
                    self.assertEqual(self.app.button(key="reply_$40,000").proto.type, "secondary")
                    self.assertEqual(self.app.button(key="reply_$25,000").proto.type, "primary")
                    self.app.text_input[0].set_value("$42,000")
                self.app.button(key="send").click().run()
                self.assertFalse(self.app.exception)
                self.assertEqual(len(service.turns), before + 1)
            self.assertEqual(self.app.button(key="find_top").proto.type, "secondary")
            self.assertEqual(self.app.text_input[0].placeholder, "Ask another question…")
            before = len(service.turns)
            self.app.button(key="reply_Compare tuition").click().run()
            self.assertEqual(self.app.text_input[0].value, "Compare tuition")
            self.assertEqual(len(service.turns), before)
            self.app.text_input[0].set_value("Stanford admissions?")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(service.cards[before].kind, "colleges")
            self.assertIsNone(service.results)
        self.assertEqual(service.profile["budget"], 42000)
        self.assertEqual(service.profile["residency"], "CA")
        self.assertEqual(service.profile["preferred_states"], ["AZ"])
        self.assertFalse(self.app.button(key="reply_Compare acceptance rates").disabled)
        self.assertFalse(self.app.button(key="find_top").disabled)

    def test_clarification_takes_precedence_over_missing_profile(self):
        service = self.app.session_state["service"]
        service.turns = [("Compare tuition", "Sure.\n\nWhich college do you mean?")]
        self.app.run()
        self.assertEqual(self.app.markdown[-1].value, "Sure. **Which college do you mean?**")
        self.app.button(key="reply_Stanford").click().run()
        self.assertEqual(self.app.text_input[0].value, "Stanford")
        service.change(interests="Coding", academic_preferences="Research", budget=40000,
                       residency="CA", preferred_states=["CA"])
        self.app.run()
        self.assertFalse(self.app.button(key="reply_Stanford").disabled)
        self.assertFalse(self.app.button(key="find_top").disabled)
        self.assertFalse(self.model.requests)

    def test_links_do_not_create_questions(self):
        from chat_replies import inline_reply
        link = "[Source](https://example.org/?term=CS)"
        self.assertEqual(inline_reply("See\n" + link), ("See " + link, ""))
        self.assertEqual(inline_reply("Great.\n**Where?** " + link), ("Great. **Where?** " + link, "Where?"))

    def test_college_draft_requires_submit_and_has_no_compare_row(self):
        from llm.simulated import SimulatedChat
        with patch("agents.conversation_orchestrator.agent.create_model", return_value=SimulatedChat()):
            self.app.button(key="visit_stanford").click().run()
            next(b for b in self.app.button if b.label == "Ask about this college").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(self.app.text_input[0].value, "Tell me about Stanford.")
            self.assertFalse(self.app.session_state["service"].turns)
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertIn("Stanford", self.app.button(key="open_choice_turn0_0").label)
            self.assertFalse(any(b.label == "Compare" for b in self.app.button))

    def test_stat_card_survives_second_question(self):
        with patch("agents.conversation_orchestrator.agent.create_model") as model:
            from llm.simulated import SimulatedChat
            model.return_value = SimulatedChat()
            for question in ("Stanford admissions?", "Stanford tuition?"):
                self.app.text_input(key="message").set_value(question)
                self.app.button(key="send").click().run()
                self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.session_state["service"].cards), 2)
        self.assertIn("Stanford", self.app.button(key="open_choice_turn0_0").label)
        self.app.button(key="heart_turn1_0").click().run()
        self.assertEqual(self.app.button(key="heart_turn0_0").label, "♥")

    def test_unanswered_budget_choices_return_below_each_college_card(self):
        from llm.simulated import SimulatedChat
        service = self.app.session_state["service"]
        service.change(interests="Coding and robotics", academic_preferences="Research")
        service.turns = [("I like research", "Got it.")]
        with patch("agents.conversation_orchestrator.agent.create_model", return_value=SimulatedChat()):
            for index, question in enumerate(("Stanford admissions?", "Stanford tuition?"), 1):
                self.app.text_input[0].set_value(question)
                self.app.button(key="send").click().run()
                self.assertFalse(self.app.exception)
                self.assertEqual(service.cards[index].kind, "colleges")
                self.assertIn("**What’s your yearly budget", self.app.markdown[-1].value)
                self.assertEqual(sum("?**" in m.value for m in self.app.markdown), 1)
                self.assertFalse(self.app.button(key="reply_$25,000").disabled)
                self.assertFalse(any(b.key == "find_top" for b in self.app.button))
            self.app.button(key="reply_$25,000").click().run()
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(service.profile["budget"], 25000)
            self.assertIn("live in", self.app.markdown[-1].value)
            self.assertFalse(self.app.button(key="reply_California").disabled)

    def test_research_and_ranked_cards(self):
        from llm.simulated import SimulatedChat
        hit = dict(college="Stanford", discipline="Computer Science", source_url="https://example.org",
                   section="CS")
        result = dict(majors_considered=["Computer Science"], skipped_missing_data=[],
                      recommendations=[dict(college="Stanford", discipline="Computer Science",
                                            points={"interest": 32}, score=82, over_budget_usd=0)])
        with patch("agents.conversation_orchestrator.agent.create_model", return_value=SimulatedChat()), \
             patch("agents.college_research.agent.search", return_value=[hit]), \
             patch("agents.college_recommendation.tools.recommend", return_value=result):
            self.app.text_input(key="message").set_value("What are Stanford CS degree requirements?")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.app.session_state["service"].change(interests="coding", academic_preferences="research",
                                                     budget=0, residency="CA", preferred_states=["CA"])
            self.app.text_input(key="message").set_value("My top 3")
            self.app.button(key="send").click().run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.expander)
            self.assertIn("Research", self.app.button(key="open_choice_turn0_0").label)
            self.assertIn("82.0/100 fit", self.app.button(key="open_choice_turn1_0").label)
            self.app.button(key="open_choice_turn1_0").click().run()
            self.assertFalse(self.app.exception)
            self.assertTrue(any("Interest" in item.text for item in self.app.get("progress")))

    def test_top_three_requires_all_fields(self):
        service = self.app.session_state["service"]
        def check(incomplete):
            self.app.run()
            self.assertFalse(self.app.exception)
            actions = [b.label for b in self.app.button if b.key == "find_top"]
            self.assertEqual(actions, [] if incomplete else ["Find my choices"])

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
        self.assertEqual(self.app.session_state["page"], "Discover")
        self.assertIn("couldn't find a match", service.turns[-1][1])
        service.change(budget=None)
        check(True)
        self.assertEqual(self.app.session_state["page"], "Discover")
        self.assertFalse(self.model.requests)

    def test_button_ranks_once_inside_chat(self):
        service = self.app.session_state["service"]
        service.change(interests="Coding", academic_preferences="Research", budget=40000,
                       residency="CA", preferred_states=["CA"])
        service.turns = [("I enjoy coding", "Welcome")]
        self.app.run()
        results = dict(recommendations=[dict(college=name, discipline="Computer Science",
                                              score=90-i, estimated_usd=20500)
                                       for i, name in enumerate(["Stanford", "UC Berkeley", "UCLA"])])
        with patch("services.collegeiq.retrieve", return_value=([], {}, {})) as retrieve, \
             patch("services.collegeiq.rank", return_value=results) as rank:
            self.app.button(key="find_top").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(self.app.session_state["page"], "Discover")
            self.assertEqual(service.cards[1].kind, "ranking")
            self.assertFalse(any(b.label == "Compare" for b in self.app.button))
            self.assertFalse(self.app.get("download_button"))
            self.assertFalse(any(b.key == "find_top" for b in self.app.button))
            self.assertEqual(len(service.cards[1].items), 3)
            self.assertIn("UCLA", self.app.button(key="open_choice_turn1_2").label)
            self.app.button(key="heart_turn1_2").click().run()
            self.app.run()
            self.assertEqual(len(service.turns), 2)
            self.assertEqual(service.turns[0], ("I enjoy coding", "Welcome"))
            self.assertEqual(self.app.session_state["saved"], ["UCLA"])
            self.assertEqual(next(b.key for b in self.app.button if (b.key or "").startswith("visit_")),
                             "visit_ucla")
            self.assertEqual(len(self.app.text_input), 1)
            self.assertFalse(self.app.exception)
            retrieve.assert_called_once()
            rank.assert_called_once()
        self.assertFalse(self.model.requests)
        service.change(budget=10000)
        self.assertIsNone(service.results)
        self.assertIn(1, service.cards)
        self.app.run()
        self.assertFalse(self.app.button(key="find_top").disabled)

    def test_colleges_comparison(self):
        self.app.button(key="visit_stanford").click().run()
        next(b for b in self.app.button if b.label == "Compare").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.dataframe[0].value["College"][0], "Stanford")
        self.assertFalse(self.model.requests)


if __name__ == "__main__":
    unittest.main()
