import unittest
from unittest.mock import patch
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from agents.college_data.agent import CollegeDataAgent
from agents.runtime import MODEL_CALLS_PER_QUESTION
from tests.test_college_tools import test_engine as fixture_engine


class ScriptedModel:
    def __init__(self):
        self.history = []

    def bind_tools(self, tools, **options):
        self.parallel = options["parallel_tool_calls"]
        self.names = {tool.name for tool in tools}
        return self

    def invoke(self, messages, config=None, **kwargs):
        self.history.append(messages)
        question = next(m.text for m in reversed(messages) if isinstance(m, HumanMessage))
        if isinstance(messages[-1], ToolMessage) and question != "loop":
            return AIMessage(content=messages[-1].text)
        count = int(question[-1]) if question.startswith("batch") else 1
        return AIMessage(content="", tool_calls=[{
            "id": f"{len(self.history)}-{i}", "name": "get_admission_stats",
            "args": {"colleges": ["Stanford"]},
        } for i in range(count)])


class GraphTest(unittest.TestCase):
    def setUp(self):
        engine = fixture_engine()
        self.addCleanup(engine.dispose)
        self.model = ScriptedModel()
        self.agent = CollegeDataAgent(engine=engine, model=self.model)
        self.addCleanup(self.agent.close)

    def test_loop_and_memory(self):
        self.assertIn("10.25", self.agent.ask("Stanford?"))
        self.assertEqual(self.model.names, {"get_admission_stats", "get_college_details",
                         "get_tuition_costs", "get_major_details", "compare_colleges"})
        self.agent.ask("What about its admissions?")
        self.assertEqual([m.text for m in self.model.history[-1] if isinstance(m, HumanMessage)],
                         ["Stanford?", "What about its admissions?"])
        self.agent.reset()
        self.agent.ask("New chat")
        self.assertEqual(len(self.model.history[-2]), 2)

    def test_loop_limit(self):
        self.assertIn("limit", self.agent.ask("loop"))
        self.assertEqual(len(self.model.history), MODEL_CALLS_PER_QUESTION)

    def test_thread_budget_context_and_reset(self):
        for i in range(10):
            self.assertIn("10.25", self.agent.ask(f"question {i}"))
        self.assertFalse(self.model.parallel)
        questions = [m.text for m in self.model.history[-1] if isinstance(m, HumanMessage)]
        self.assertEqual(questions, [f"question {i}" for i in range(6, 10)])
        self.assertIn("limit", self.agent.ask("another question"))
        self.assertEqual(len(self.model.history), 20)
        self.agent.reset()
        self.assertIn("10.25", self.agent.ask("new thread"))

    @patch("agents.college_data.tools.queries.Reader.read", return_value=[])
    def test_tool_run_limit(self, read):
        self.assertIn("limit", self.agent.ask("batch4").lower())
        self.assertLessEqual(read.call_count, 3)
        self.assertEqual(len(self.model.history), 1)

    @patch("agents.college_data.tools.queries.Reader.read", return_value=[])
    def test_tool_thread_limit(self, read):
        for _ in range(6):
            self.agent.ask("batch3")
        self.agent.ask("batch2")
        self.assertEqual(read.call_count, 20)
        self.assertIn("limit", self.agent.ask("batch1").lower())
        self.assertEqual(read.call_count, 20)
        self.agent.reset()
        self.agent.ask("batch1")
        self.assertEqual(read.call_count, 21)

    @patch("agents.college_data.tools.queries.Reader.read", side_effect=RuntimeError("secret"))
    def test_safe_error(self, read):
        reply = self.agent.ask("Stanford")
        self.assertIn("Lookup failed", reply)
        self.assertNotIn("secret", reply)

    def test_direct_cli_without_model(self):
        import io
        import json
        from agents.college_data import cli

        args = ["cli", "--tool", "get_admission_stats", "--args", '{"colleges":["Stanford"]}']
        with patch("sys.argv", args), patch.object(cli, "connect", side_effect=fixture_engine), \
             patch.object(cli, "CollegeDataAgent") as agent, patch("sys.stdout", new_callable=io.StringIO) as out:
            cli.main()
            agent.assert_not_called()
            self.assertEqual(json.loads(out.getvalue())["admissions"][0]["acceptance_rate_pct"], 10.25)
