import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.conversation_orchestrator.agent import ConversationOrchestrator
from agents.conversation_orchestrator.state import Decision, clean_card_title
from agents.conversation_orchestrator.tools.delegation import SPECIALISTS
from tests.test_college_agent import ScriptedModel
from tests.test_college_tools import test_engine as fixture


class Router(ScriptedModel):
    def __init__(self):
        super().__init__()
        self.requests = []
        self.queue = []

    def bind_tools(self, tools, **options):
        if options.get("tool_choice") == "Decision":
            self.schema = convert_to_openai_tool(tools[0])
            return self
        return super().bind_tools(tools, **options)

    def invoke(self, messages, **kwargs):
        if len(messages) == 2 and messages[0].text.startswith("Route one"):
            self.requests.append(json.loads(messages[1].text))
            decision = self.queue.pop(0)
            if decision is None:
                return AIMessage(content="untrusted reply")
            return AIMessage(content="", tool_calls=[dict(id="route", name="Decision", args=decision)])
        return super().invoke(messages, **kwargs)


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.engine = fixture()
        self.addCleanup(self.engine.dispose)
        self.model = Router()
        self.agent = ConversationOrchestrator(model=self.model, engine=self.engine)
        self.addCleanup(self.agent.close)

    def turn(self, route, question, **changes):
        field = "acknowledgement" if route == "collect" else "specialist_request"
        self.model.queue.append(dict(route=route, changes=changes, **{field: question}))
        return self.agent.ask(question)

    def test_real_data_specialist_with_fake_model(self):
        self.assertIn("10.25", self.turn("data", "Stanford admissions?"))
        self.assertEqual(set(self.agent.specialists), {"data"})
        self.assertEqual(len(self.model.history), 2)
        self.agent.reset()
        self.assertFalse(self.agent.specialists)
        self.turn("collect", "What are your interests?")
        self.assertIsNone(self.model.requests[-1]["history"])

    def test_optional_placeholders_are_absent_in_json_decisions(self):
        for value in ("None", "  nOnE ", "NULL", "null", "", "   "):
            with self.subTest(value=value):
                decision = Decision.model_validate_json(json.dumps(dict(
                    route="collect", acknowledgement=value, clarification=value, card_title=value,
                    changes={"interests": "coding", "budget": 0})))
                self.assertIsNone(decision.acknowledgement)
                self.assertIsNone(decision.clarification)
                self.assertIsNone(decision.card_title)
                self.assertEqual(decision.changes.model_dump(exclude_unset=True), {"interests": "coding", "budget": 0})
                for source in ("specialist", "direct"):
                    self.assertIsNone(clean_card_title(value, source=source))

    def test_profile_updates_and_reset(self):
        with patch.dict(SPECIALISTS) as registry:
            registry["recommend"] = Mock()
            ask = registry["recommend"].return_value.ask_with_profile
            ask.return_value = "Three choices"
            self.assertIn("subjects", self.turn("recommend", "Top three?", budget=40000))
            ask.assert_not_called()
            self.turn("recommend", "Top three?", interests="coding", preferred_states=["ca"])
            self.assertEqual(self.model.requests[-1]["pending"], "recommend")
            ask.assert_not_called()
            self.assertIn("live in", self.agent.ask("Research"))
            self.assertEqual(self.agent.profile["academic_preferences"], "Research")
            ask.assert_not_called()
            self.turn("recommend", "I live in California", residency="CA")
            ask.assert_called_once()
            self.turn("recommend", "Increase budget", budget=60000)
            self.assertIn("60000", ask.call_args.args[0])
            self.assertIn("coding", ask.call_args.args[0])
            self.assertEqual(self.agent.profile["preferred_states"], ["CA"])
            self.turn("recommend", "No budget or location preference", budget=None, preferred_states=[])
            self.assertEqual(ask.call_count, 2)
            self.assertEqual(self.agent.profile, {"interests": "coding", "residency": "CA",
                                                  "academic_preferences": "Research"})
            self.agent.reset()
            self.assertEqual(self.agent.profile, {})
            registry["recommend"].return_value.close.assert_called_once()

    def test_scope_and_isolation(self):
        with patch.dict(SPECIALISTS) as registry:
            for route in ["majors", "research"]:
                registry[route] = Mock()
                ask = registry[route].return_value.ask
                ask.return_value = "answer"
                self.turn(route, "Describe psychology", interests="behavior", budget=12345)
                self.assertNotIn("12345", ask.call_args.args[0])
            other = ConversationOrchestrator(engine=self.engine, model=self.model, turn_limit=1)
            self.addCleanup(other.close)
            self.assertEqual(other.profile, {})
            self.model.queue.append(None)
            self.assertIn("rephrase", other.ask("hello"))
            self.assertIn("limit", other.ask("again"))
            self.assertEqual(self.agent.profile["budget"], 12345)

    def test_bad_input_and_context_bound(self):
        with self.assertRaises(ValueError):
            self.agent.ask(" ")
        self.turn("collect", "What else?", interests="science")
        self.assertEqual(self.turn("data", "Bad state", residency="XX"), "Which US state do you currently live in?")
        for _ in range(5):
            self.turn("collect", "What else?")
        self.assertEqual(len(self.model.requests[-1]["history"]), 4)
        self.assertEqual(self.agent.profile, {"interests": "science"})

    def test_pending_shortlist_resumes_after_structured_replies(self):
        with patch.dict(SPECIALISTS, recommend=Mock()):
            ask = SPECIALISTS["recommend"].return_value.ask_with_profile
            ask.return_value = "Three choices"
            self.turn("recommend", "Find matches", interests="coding", academic_preferences="research")
            self.assertIn("live in", self.agent.ask("$0"))
            self.assertIn("study in", self.agent.ask("new york"))
            self.assertIn("Three choices", self.agent.ask("California, AZ and New York"))
            self.assertEqual(len(self.model.requests), 1)
            ask.assert_called_once()
            self.assertEqual(ask.call_args.args[1]["residency"], "NY")
            self.assertEqual(ask.call_args.args[1]["preferred_states"], ["CA", "AZ", "NY"])
            self.assertEqual(ask.call_args.args[1]["budget"], 0)

    def test_free_form_and_unrelated_prompts_use_model(self):
        self.agent.set_profile(dict(interests="biology", academic_preferences="labs", budget=40000))
        self.model.queue.append(dict(route="collect", clarification="Which campus?"))
        self.agent.ask("California", history=[("Hi", "Which campus?")])
        self.assertNotIn("residency", self.agent.profile)
        self.model.queue.append(dict(route="collect", acknowledgement="Got it.", changes={
            "residency": "California", "preferred_states": ["Arizona"]}))
        self.agent.ask("I live in California but want to study in Arizona",
                       history=[("Hi", "Which state do you live in?")])
        self.assertEqual(len(self.model.requests), 2)
        self.assertEqual(self.agent.profile["residency"], "CA")
        self.assertEqual(self.agent.profile["preferred_states"], ["AZ"])

    def test_correction_can_target_a_field_out_of_order(self):
        self.agent.set_profile({"interests": "biology"})
        self.assertIn("currently live in", self.turn("collect", "Update my residency", residency="XX"))
        self.agent.ask("California")
        self.assertEqual(self.agent.profile, {"interests": "biology", "residency": "CA"})
        self.assertEqual(len(self.model.requests), 1)
