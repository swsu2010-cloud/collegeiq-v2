import unittest
from unittest.mock import patch
from langchain_core.messages import AIMessage, ToolMessage

from services.collegeiq import CollegeIQ
from tests.test_orchestrator import Router
from tests.test_college_tools import test_engine as make_engine


class MajorRouter(Router):
    def invoke(self, messages, **options):
        if messages[0].text.startswith("Route one"):
            return super().invoke(messages, **options)
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Try Computer Science.")
        return AIMessage(content="", tool_calls=[dict(id="1", name="search_similar_majors",
                         args={"interests": "coding"})])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.app = CollegeIQ()
        self.app.engine = make_engine()
        self.addCleanup(self.app.close)
        self.model = MajorRouter()
        self.enterContext(patch("agents.conversation_orchestrator.agent.create_model", return_value=self.model))
        self.enterContext(patch("agents.card_response.create_model", return_value=self.model))
        self.rows = [dict(cip_code="11.0701", name="Computer Science")]

    def test_choice_to_chat_and_back(self):
        with patch("services.collegeiq.search", return_value=self.rows):
            self.app.choose(["Coding"])
            self.assertIsNone(self.app.chat)
            self.model.queue.append(dict(route="collect", clarification="Where?", changes={"budget": 30000}))
            self.app.ask("My budget is 30000")
            self.assertEqual(self.model.requests[0]["history"][0][0], "I enjoy Coding.")
            self.app.change(budget=40000)
            self.app.choose(["Robotics"])
            self.assertEqual(self.app.chat.profile["interests"], "Coding, Robotics")
            self.assertEqual(self.app.chat.profile["budget"], 40000)
            self.assertEqual(len(self.model.requests), 1)

    def test_clarification_overrides_delegation_and_profile_follow_up(self):
        self.model.queue.append(dict(route="majors", specialist_request="Find majors",
                                     changes={"interests": "coding"}, clarification="Which subject do you mean?",
                                     follow_up={"field": "academic_preferences", "text": "Projects or research?"}))
        with patch("services.collegeiq.search") as lookup:
            self.app.ask("I like coding, compare those subjects")
        lookup.assert_not_called()
        self.assertFalse(self.app.chat.specialists)
        self.assertEqual(self.app.profile, {"interests": "coding"})
        self.assertIsNone(self.app.suggestion)
        self.assertEqual(self.app.transcript[-1][1], "Which subject do you mean?")
        self.assertFalse(self.app.cards)

    def test_empty_interest_results_never_create_a_card(self):
        self.model.queue.append(dict(route="collect", changes={"interests": "coding"},
                                     acknowledgement="Got it. What do you like?", card_title="Majors in computing"))
        with patch("services.collegeiq.search", return_value=[]):
            self.app.ask("I like coding")
            self.app.choose(["Robotics"])
        self.assertFalse(self.app.cards)
        self.assertIn("building projects", self.app.transcript[0][1])
        self.assertIn("couldn't find", self.app.transcript[1][1])

    def test_typed_turn_preserves_structured_matches_without_second_search(self):
        self.model.queue.append(dict(route="majors", specialist_request="Explore coding", changes={"interests": "coding"},
                                     card_title="Where coding could take you"))
        with patch("agents.major_discovery.tools.search", return_value=self.rows) as lookup, \
             patch("services.collegeiq.search") as fallback:
            self.app.ask("I love coding")
            lookup.assert_called_once()
            fallback.assert_not_called()
            self.assertEqual(self.app.matches, ["11.0701"])
            self.assertEqual(self.app.cards[0].title, "Where coding could take you")
            self.assertEqual(len(self.model.requests), 1)
            self.assertEqual(self.app.turns[-1][-1], "Try Computer Science.")

    def test_bad_title_does_not_lose_profile_or_reuse_previous_title(self):
        self.model.queue.extend([
            dict(route="majors", specialist_request="Coding", card_title="Study software development"),
            dict(route="collect", acknowledgement="Got it.", changes={"interests": "biology"},
                 card_title="<b>Injected</b>"),
        ])
        with patch("agents.major_discovery.tools.search", return_value=self.rows), \
             patch("services.collegeiq.search", return_value=self.rows):
            self.app.ask("Show me coding majors")
            self.app.ask("I like biology")
        self.assertEqual(self.app.cards[0].title, "Study software development")
        self.assertIsNone(self.app.cards[1].title)
        self.assertEqual(self.app.profile["interests"], "biology")

    def test_direct_heading_is_cached_and_contains_only_public_labels(self):
        with patch("services.collegeiq.search", return_value=self.rows), \
             patch("agents.card_response.create_model") as create:
            create.return_value.invoke.return_value = AIMessage(content="Your path into computing")
            self.app.choose(["Coding"])
            self.app.choose(["Robotics"])
            create.return_value.invoke.assert_called_once()
            prompt = create.return_value.invoke.call_args.args[0][-1].text
        self.assertIn("Computer Science", prompt)
        self.assertNotIn("Coding", prompt)
        self.assertEqual(self.app.cards[1].title, "Your path into computing")

    def test_shortlist_is_available_after_failed_heading_without_retry(self):
        self.app.change(interests="coding", academic_preferences="research", budget=35000,
                        residency="CA", preferred_states=["CA"])
        self.app.results = dict(recommendations=[dict(college="Stanford", discipline="Computer Science", score=80)])
        with patch("agents.card_response.create_model") as create:
            create.return_value.invoke.side_effect = RuntimeError("unavailable")
            self.app.shortlist(in_chat=True)
            self.app.shortlist(in_chat=True)
            create.return_value.invoke.assert_called_once()
        self.assertIsNone(self.app.cards[0].title)
        self.assertEqual(self.app.cards[1].items[0]["college"], "Stanford")

    def test_profile_prompts_and_context(self):
        with patch("services.collegeiq.search", return_value=self.rows):
            self.app.choose(["Coding", "Robotics"])
        def latest():
            return self.app.transcript[-1][1]

        self.assertIn("building projects", latest())
        self.app.ask("Research")
        self.assertEqual(self.app.profile["academic_preferences"], "Research")
        self.assertIn("building projects", self.app.turns[0][1])
        self.assertFalse(self.app.chat.specialists)
        self.assertIn("yearly budget", latest())
        self.app.change(budget=0)
        self.assertIn("live in", latest())
        self.app.change(residency="CA")
        self.assertIn("study in", latest())
        self.app.change(preferred_states=["AZ"])
        self.assertEqual(latest(), "Got it.")
        self.assertFalse(self.model.requests)

    def test_one_question_per_reply_even_when_an_earlier_turn_asked_the_same_thing(self):
        self.app.change(interests="biology")
        self.app.turns.append(("Hello", "What do you like about biology?"))
        self.assertEqual(self.app.transcript, self.app.turns)
        self.app.turns.append(("Labs", "That helps."))
        self.app.turns = self.app.transcript
        self.app.turns.append(("Tell me more", "Some students like fieldwork."))
        self.assertEqual(self.app.transcript[-1][1].count("How would you like to learn in college?"), 1)
        self.assertEqual(self.app.transcript[:-1], self.app.turns[:-1])

    def test_personalized_wording_reaches_history_without_extra_calls(self):
        question = "Would you like to study biology in a lab or in the field?"
        self.model.queue.append(dict(route="collect", acknowledgement="Biology sounds interesting.",
                                     changes={"interests": "biology"},
                                     follow_up={"field": "academic_preferences", "text": question}))
        with patch("services.collegeiq.search", return_value=self.rows):
            self.app.ask("I love biology")
        self.assertIn(question, self.app.transcript[-1][1])
        self.assertEqual(self.app.transcript[-1][1].count("?"), 1)
        self.assertEqual(len(self.model.requests), 1)

        self.model.queue.append(dict(route="collect", acknowledgement="Fieldwork sounds good.",
                                     changes={"academic_preferences": "fieldwork", "budget": 0},
                                     follow_up={"field": "residency", "text": "Which state is home for you?"}))
        self.app.ask("Fieldwork, and I need tuition to be zero")
        self.assertIn(question, self.model.requests[-1]["history"][-1][1])
        self.assertIn("Which state is home", self.app.transcript[-1][1])
        self.assertEqual(len(self.model.requests), 2)
        self.app.change(residency="CA")
        self.assertIn("study in", self.app.transcript[-1][1])
        self.assertNotIn("Which state is home", self.app.transcript[-1][1])

    def test_invalid_suggestion_keeps_profile_and_uses_template(self):
        for candidate in [
            {"field": "budget", "text": "How much can you spend?"},
            {"field": "academic_preferences", "text": "Lab work? Or internships?"},
            {"field": "academic_preferences", "text": "Use [this](https://example.org)?"},
            "unexpected format",
        ]:
            with self.subTest(candidate=candidate):
                app = CollegeIQ()
                app.engine = self.app.engine
                self.model.queue.append(dict(route="collect", acknowledgement="Great.",
                                             changes={"interests": "coding"}, follow_up=candidate))
                with patch("services.collegeiq.search", return_value=self.rows):
                    app.ask("I like coding")
                self.assertEqual(app.profile["interests"], "coding")
                self.assertIn("building projects", app.transcript[-1][1])
                app.chat.close()

    def test_skip_and_uncertainty_keep_the_same_field_pending(self):
        with patch("services.collegeiq.search", return_value=self.rows):
            self.app.choose(["Coding"])
        for message in ("skip", "I am not sure yet", "Can I skip this question?", "I'd rather not say"):
            self.app.ask(message)
            self.assertEqual(self.app.profile, {"interests": "Coding"})
            self.assertIn("building projects", self.app.transcript[-1][1])
            self.assertEqual(self.app.transcript[-1][1].count("?"), 1)
        self.app.ask("Research")
        self.app.ask("Skip for now")
        self.assertNotIn("budget", self.app.profile)
        self.assertIn("yearly budget", self.app.transcript[-1][1])
        self.app.ask("$0")
        self.assertEqual(self.app.profile["budget"], 0)
        self.assertIn("live in", self.app.transcript[-1][1])
        self.assertFalse(self.model.requests)

    def test_side_question_and_preference_can_share_a_turn(self):
        self.app.change(interests="coding", academic_preferences="Research")
        self.app.turns = [("Research", "Got it.")]
        self.model.queue.append(dict(route="majors", specialist_request="Explore coding",
                                     changes={"budget": 25000},
                                     follow_up={"field": "residency", "text": "Which state is home?"}))
        with patch("agents.major_discovery.tools.search", return_value=self.rows):
            self.app.ask("My budget is $25k. What majors fit coding?")
        self.assertEqual(self.app.profile["budget"], 25000)
        self.assertEqual(self.app.cards[1].kind, "majors")
        self.assertEqual(self.app.transcript[-1][1], "Try Computer Science. **Which state is home?**")
        self.app.ask("CA")
        self.assertEqual(self.app.profile["residency"], "CA")
        self.assertEqual(len(self.model.requests), 1)

    def test_incomplete_profile_skips_retrieval(self):
        self.app.change(interests="Coding")
        with patch("services.collegeiq.retrieve") as retrieve:
            with self.assertRaisesRegex(ValueError, "Complete your profile"):
                self.app.shortlist()
            retrieve.assert_not_called()

    def test_semantic_cache_invalidation(self):
        self.app.change(interests="Coding", residency="CA", academic_preferences="projects",
                        budget=40000, preferred_states=["AZ"])
        with patch("services.collegeiq.retrieve", return_value=(self.rows, {}, {})) as retrieve, \
             patch("services.collegeiq.rank", return_value={"recommendations": []}):
            self.app.shortlist()
            self.app.change(budget=0, preferred_states=["ca"])
            self.assertIsNone(self.app.results)
            self.app.shortlist()
            retrieve.assert_called_once()
            self.app.change(academic_preferences="research")
            self.assertIsNone(self.app.evidence)
            self.app.change(interests=None)
            self.assertIsNone(self.app.matches)
