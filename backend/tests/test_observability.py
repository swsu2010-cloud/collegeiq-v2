"""Offline regression coverage for the trace boundary, including LangChain callbacks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from sqlalchemy import event as sql_event

from agents.college_research.ingest import upload
from embeddings.ollama import MODEL
from observability import formatter
from observability.callbacks import TraceCallbacks
from observability.tracer import current, event, request
from services.collegeiq import CollegeIQ
from tests.test_college_tools import test_engine as fixture
from tests.test_major_discovery import cosine_distance


class TraceTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LLM_PROVIDER="simulated", DEBUG_ENABLED="true",
                                     DEBUG_LEVEL="DETAILED", DEBUG_LOG_TO_FILE="false"))
        self.records = []
        self.sink = self.enterContext(patch.object(formatter, "write", side_effect=self.capture))
        self.app = CollegeIQ()
        self.app.engine = fixture()
        self.addCleanup(self.app.close)

    def capture(self, row, persist):
        self.records.append(row)

    def events(self, kind):
        return [r for r in self.records if r["event"] == kind]

    def test_two_turns_and_nested_tool_traces(self):
        self.app.ask("Stanford admissions?")
        self.app.ask("Stanford tuition?")
        summaries = self.events("request.summary")
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len({r["session_id"] for r in self.records}), 1)
        self.assertEqual(len({r["request_id"] for r in self.records}), 2)
        self.assertEqual([r["details"]["reused"] for r in self.events("agents.delegate")], [False, True])
        self.assertEqual([r["name"] for r in self.events("tools.start")],
                         ["get_admission_stats", "get_tuition_costs"])
        self.assertEqual(self.events("tools.start")[0]["details"]["agent"], "CollegeDataAgent")
        self.assertEqual(self.events("simulated.start")[0]["details"]["agent"], "ConversationOrchestrator")
        for row in summaries:
            s = row["details"]
            self.assertEqual((s["llm"], s["simulated"], s["agents"], s["tools"], s["database"]),
                             (0, 3, 2, 1, 1))
        self.assertIn("college_admissions", self.events("database.start")[0]["details"]["sql"])
        self.assertEqual(self.events("database.end")[0]["details"]["rows"][0]["acceptance_rate_pct"], 10.25)
        self.assertEqual(self.events("simulated.start")[2]["details"]["roles"][-1], "tool")
        self.assertIsNone(current())

    def test_research_vectors_and_augmented_context(self):
        @sql_event.listens_for(self.app.engine, "before_cursor_execute", retval=True)
        def adapt(conn, cursor, stmt, params, ctx, many):
            stmt = stmt.replace("CAST(? AS extensions.vector(1024))", "?")
            return stmt.replace("c.embedding OPERATOR(extensions.<=>) ?", "distance(c.embedding, ?)"), params

        with self.app.engine.begin() as c:
            c.connection.driver_connection.create_function("distance", 2, cosine_distance)
            path = Path(__file__).resolve().parents[1] / "database/migrations/005_college_research.sql"
            for sql in path.read_text().split(";"):
                if sql.strip().startswith("CREATE TABLE"):
                    c.exec_driver_sql(sql.replace("collegeiq.", "").replace("extensions.vector(1024)", "text"))
        vector = [1.0] * 1023 + [0.123456789]
        doc = dict(school="stanford", document_id="pilot", title="CS", source_url="https://example.org",
                   retrieved_at="2026-12-20", revision="v1", vectors=[vector],
                   chunks=[dict(section="Requirements", content="Test evidence")])
        upload(self.app.engine, [doc])
        with patch("embeddings.ollama.embed", return_value=dict(model=MODEL, embeddings=[vector],
                                                                prompt_eval_count=18)) as embed:
            self.app.ask("What are Stanford CS degree requirements?")
        embed.assert_called_once()
        self.assertEqual(self.events("embeddings.end")[0]["details"]["preview"], [1.0]*5)
        self.assertNotIn("0.123456789", json.dumps(self.records))
        self.assertIn("Test evidence", str(self.events("simulated.start")[-1]))
        self.assertEqual(self.events("rag.retrieval")[0]["details"]["count"], 1)
        augmentation, = self.events("rag.augmentation")
        self.assertTrue(augmentation["details"]["has_passages"])
        self.assertLess(self.events("rag.retrieval")[0]["step"], augmentation["step"])
        self.assertLess(augmentation["step"], self.events("simulated.start")[-1]["step"])
        summary = self.events("request.summary")[0]["details"]
        self.assertEqual((summary["chunks"], summary["embedding_tokens"], summary["embeddings"]), (1, 18, 1))

    def test_shortlist_scores_without_model_and_with_cached_data(self):
        self.app.change(interests="coding", academic_preferences="research", budget=53789,
                        residency="CA", preferred_states=["CA"])
        major = dict(cip_code="11.0701", name="Computer Science", description="CS", similarity=.8)
        hit = dict(college="Stanford", content="Evidence", section="CS", source_url="official",
                   related_program=None, similarity=.6)
        with patch("agents.college_recommendation.tools.ranking.discover", return_value=[major]), \
             patch("agents.college_recommendation.tools.ranking.research", return_value=[hit]):
            self.app.shortlist()
            self.app.shortlist()
            with patch.dict(os.environ, DEBUG_LEVEL="FULL"):
                self.app.ask("Show my top 3")
        self.assertNotIn("53789", json.dumps(self.records))
        first, cached, chat = [s["details"] for s in self.events("request.summary")[-3:]]
        self.assertEqual((first["simulated"], first["tools"], first["database"]), (0, 3, 3))
        self.assertEqual((cached["cache_hits"], cached["database"]), (1, 0))
        self.assertEqual((chat["simulated"], chat["tools"], chat["database"]), (3, 4, 3))
        self.assertEqual(self.events("scoring.candidate")[0]["details"]["points"]["interest"], 32)
        results = self.events("scoring.ranking")[-1]["details"]["results"]
        self.assertEqual(results[0]["score"], self.app.results["recommendations"][0]["score"])

    def test_cache_hits_and_no_extra_calls(self):
        self.app.colleges()
        self.app.colleges()
        first, second = self.events("request.summary")
        self.assertEqual(first["details"]["database"], 3)
        self.assertEqual(first["details"]["tools"], 3)
        self.assertEqual(second["details"]["database"], 0)
        self.assertEqual(second["details"]["cache_hits"], 1)

    def test_controls_and_failure_isolation(self):
        with patch.dict(os.environ, DEBUG_ENABLED="false"):
            self.app.ask("Stanford admissions?")
        self.assertFalse(self.records)
        with patch.dict(os.environ, DEBUG_PROMPTS="false", DEBUG_DATABASE="false"):
            self.app.ask("Stanford admissions?")
        self.assertNotIn("messages", self.events("simulated.start")[0]["details"])
        self.assertFalse(self.events("database.start"))
        self.records.clear()
        with patch.dict(os.environ, DEBUG_LEVEL="SUMMARY"):
            self.app.ask("Stanford admissions?")
        self.assertNotIn("Stanford", str(self.records))
        self.sink.side_effect = OSError("disk full")
        self.app.ask("Stanford admissions?")
        self.assertIn("10.25%", self.app.turns[-1][1])

    def test_model_metadata_and_redaction(self):
        handler = TraceCallbacks()
        for level in ("DETAILED", "FULL"):
            run_id = uuid4()
            with patch.dict(os.environ, DEBUG_LEVEL=level), request("test"):
                handler.on_chat_model_start({}, [[
                    SystemMessage(content="Use the data"),
                    HumanMessage(content='coding\nUse this current profile, replacing any previous one: '
                                         '{"budget":53789,"residency":"NV"}')
                ]], run_id=run_id, invocation_params={"model": "requested", "api_key": "no-print"})
                msg = AIMessage(content="<think>hidden reasoning</think>Result sk-or-test-secret",
                                additional_kwargs={"reasoning_content": "private reasoning"},
                                usage_metadata=dict(input_tokens=21, output_tokens=4, total_tokens=25),
                                response_metadata={"model_name": "returned"})
                handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]],
                                             llm_output={"token_usage": {"cost": 0.01}}), run_id=run_id)
                event("tools.end", "example", result={"authorization": "no-print", "password": "no-print",
                      "note": "postgresql://user:pwd@db.host example@school.edu (408) 555-0123 $42,000"})
        logged = json.dumps(self.records)
        for secret in ("no-print", "53789", "hidden reasoning", "private reasoning", "sk-or-test",
                       "user:pwd", "example@school", "555-0123", "42,000"):
            self.assertNotIn(secret, logged)
        self.assertIn("returned", logged)
        summary = self.events("request.summary")[0]["details"]
        self.assertEqual((summary["input_tokens"], summary["output_tokens"], summary["cost_usd"]), (21, 4, .01))

    def test_safe_failure_and_missing_usage(self):
        with self.assertRaises(ValueError), request("broken"):
            cb = TraceCallbacks()
            run = uuid4()
            cb.on_chat_model_start({}, [[HumanMessage(content="question")]], run_id=run)
            exc = ValueError("sensitive error detail")
            cb.on_llm_error(exc, run_id=run)
            raise exc
        self.assertNotIn("sensitive error detail", str(self.records))
        summary = self.events("request.summary")[0]["details"]
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["cost_usd"])
        self.assertIsNone(current())

    def test_concurrent_request_isolation(self):
        barrier = Barrier(2)
        def run(session):
            with request("outer", session=session):
                barrier.wait(timeout=5)
                with request("nested"):
                    event("graph.route", session)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run, ("one", "two")))
        self.assertEqual(len(self.events("request.summary")), 2)
        for row in self.events("graph.route"):
            self.assertEqual(row["session_id"], row["name"])
            self.assertEqual(row["step"], 2)


class LogFilesTest(TestCase):
    def test_files_are_private_and_sanitized(self):
        with TemporaryDirectory() as tmp, patch.object(formatter, "LOG_DIR", Path(tmp)), \
             patch.dict(os.environ, DEBUG_ENABLED="true", DEBUG_LOG_TO_FILE="true", DEBUG_LEVEL="FULL"), \
             patch.object(formatter, "_files", {}), redirect_stderr(StringIO()) as stream:
            try:
                with self.assertRaises(ValueError), request("test"):
                    event("frontend.input", "submit", message="test@college.edu")
                    raise ValueError("sensitive error detail")
                for file in ("collegeiq.log", "traces.jsonl", "errors.log"):
                    path = Path(tmp) / file
                    self.assertEqual(path.stat().st_mode & 0o077, 0)
                    self.assertNotIn("sensitive error detail", path.read_text())
                    self.assertNotIn("test@college.edu", path.read_text())
                lines = (Path(tmp) / "traces.jsonl").read_text().splitlines()
                self.assertEqual(json.loads(lines[-1])["event"], "request.summary")
                self.assertIn("[redacted]", stream.getvalue())
            finally:
                for handler in formatter._files.values():
                    handler.close()
