import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from agents.college_recommendation.agent import CollegeRecommendationAgent
from agents.college_recommendation.schemas import Preferences
from agents.states import STATE_NAMES
from agents.college_recommendation.tools import ranking
from agents.college_recommendation.tools.scoring import pricing, score
from tests.test_college_tools import test_engine as fixture


class RankingTests(unittest.TestCase):
    def test_validation(self):
        for args in [dict(interests=" "), dict(interests="math", budget=-1),
                     dict(interests="math", residency="XX")]:
            with self.assertRaises(ValueError):
                Preferences(**args)

    def test_state_normalization(self):
        self.assertEqual(len(set(STATE_NAMES.values())), 51)
        for name, code in STATE_NAMES.items():
            with self.subTest(state=name):
                profile = Preferences(interests="biology", residency=f" {name.title()} ",
                                      preferred_states=[code.lower(), name])
                self.assertEqual(profile.residency, code)
                self.assertEqual(profile.preferred_states, [code])
        with self.assertRaises(ValueError):
            Preferences(interests="biology", preferred_states=["California", "XX"])

    def test_budget(self):
        cost = dict(in_state_tuition_plus_fees=20, out_state_tuition_plus_fees=40)
        profile = Preferences(interests="physics", budget=20, preferred_states=["ca"])
        price = pricing(cost, "CA", profile)
        self.assertEqual(price["over_budget_usd"], 20)
        self.assertEqual(score(profile, "CA", price, 1, 1)[0], 87.5)
        resident = Preferences(interests="physics", budget=20, residency="ca")
        self.assertEqual(pricing(cost, "CA", resident)["estimated_usd"], 20)
        self.assertEqual(pricing({}, "CA", resident)["over_budget_usd"], None)
        self.assertEqual(score(Preferences(interests="math"), "AZ", {}, 1, 1)[0], 100)

    def setUp(self):
        self.engine = fixture()
        self.addCleanup(self.engine.dispose)
        self.discover = self.enterContext(patch.object(ranking, "discover", return_value=[
            dict(cip_code=code, name=name, description=name, similarity=.8)
            for code, name in [("11.0701", "Computer Science"), ("27.0101", "Mathematics")]]))
        self.research = self.enterContext(patch.object(ranking, "research", return_value=[
            dict(college=name, content="program text", section="study", source_url="official",
                 related_program="related", similarity=.6) for _, name in ranking.SCHOOLS.values()]))

    def test_ranking(self):
        with self.engine.begin() as conn:
            for uid, label in ranking.SCHOOLS.values():
                if uid not in (243744, 104151):
                    conn.exec_driver_sql("INSERT INTO colleges (unit_id,name,state,directory_year,source_url) VALUES (?,?, 'IN',2023,'test')", (uid, label))
                if uid != 243744:
                    conn.exec_driver_sql("INSERT INTO college_costs VALUES (?,2023,20,30,1,2,4,'test')", (uid,))
        profile = Preferences(interests="coding", academic_preferences="research", preferred_states=["CA"])
        results = ranking.recommend(self.engine, profile)["recommendations"]
        self.assertEqual(len({r["college"] for r in results}), 3)
        self.assertEqual(results[0]["college"], "Stanford")
        self.assertEqual(results[0]["related_program"], "related")
        self.assertEqual(self.research.call_args.args[0], "research")
        with self.engine.begin() as conn:
            conn.exec_driver_sql("UPDATE college_admissions SET acceptance_rate_pct=99")
        updated = ranking.recommend(self.engine, profile)["recommendations"]
        self.assertEqual([r["score"] for r in results], [r["score"] for r in updated])
        self.assertEqual(updated[0]["acceptance_rate_pct"], 99)

    def test_agent(self):
        class Model:
            def bind_tools(self, tools, **kwargs):
                return self

            def invoke(self, messages, **kwargs):
                if isinstance(messages[-1], ToolMessage):
                    return AIMessage(content=messages[-1].text)
                return AIMessage(content="", tool_calls=[dict(id="1", name="recommend_colleges",
                    args={"profile": {"interests": "coding", "budget": 30}})])

        agent = CollegeRecommendationAgent(engine=self.engine, model=Model())
        self.addCleanup(agent.close)
        data = json.loads(agent.ask("I love coding"))
        self.assertEqual(len(data["recommendations"]), 1)
        self.assertEqual(data["recommendations"][0]["over_budget_usd"], 2)
        self.assertTrue(data["skipped_missing_data"])
        self.assertEqual(self.discover.call_args.args[1], "coding")
        # The scripted model still sends its old $30 budget.
        changed = json.loads(agent.ask_with_profile("Update", {"interests": "math", "budget": 10}))
        self.assertEqual(changed["recommendations"][0]["over_budget_usd"], 22)
        self.assertEqual(self.discover.call_args.args[1], "math")
