"""Offline tests. SQLite substitutes a cosine function for pgvector's operator."""
import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path
from agents.major_discovery.local import match, export_sql, prepare
from unittest import TestCase
from unittest.mock import Mock

from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import create_engine, event
from sqlalchemy.pool import StaticPool

from agents.majors import MAJORS
from agents.major_discovery.agent import MajorDiscoveryAgent
from agents.major_discovery.ingest import ingest, verify
from agents.major_discovery.tools import details, search
from agents.major_discovery.tools.embeddings import DIMENSIONS, MODEL, generate_embeddings


def batch(model, input):
    assert model == MODEL and DIMENSIONS == 1024
    items = []
    for profile in input:
        first = profile.splitlines()[0]
        vector = [0.0] * DIMENSIONS
        position = list(MAJORS.values()).index(first) if first in MAJORS.values() else 0
        vector[position] = 1.0
        items.append(vector)
    return dict(model=model, embeddings=items)


def cosine_distance(left, right):
    a, b = json.loads(left), json.loads(right)
    return 1 - sum(x*y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


class DiscoveryTest(TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.side_effect = batch
        self.engine = create_engine("sqlite://", poolclass=StaticPool,
                                    connect_args={"check_same_thread": False})
        self.addCleanup(self.engine.dispose)

        @event.listens_for(self.engine, "before_cursor_execute", retval=True)
        def vector_sql(conn, cursor, stmt, params, context, many):
            stmt = stmt.replace("CAST(? AS extensions.vector(1024))", "?")
            stmt = stmt.replace("embedding OPERATOR(extensions.<=>) ?", "distance(embedding, ?)")
            return stmt, params

        with self.engine.begin() as c:
            c.connection.driver_connection.create_function("distance", 2, cosine_distance)
            c.exec_driver_sql("""CREATE TABLE majors (cip_code TEXT PRIMARY KEY, name TEXT,
                description TEXT, skills TEXT, career_paths TEXT, embedding TEXT,
                embedding_model TEXT, embedding_hash TEXT)""")
            c.exec_driver_sql("INSERT INTO majors(cip_code,name) VALUES (?,?)", list(MAJORS.items()))

    def test_batch_and_rank(self):
        self.assertEqual(ingest(self.engine, client=self.client), 10)
        self.assertEqual(ingest(self.engine, client=self.client), 0)
        self.client.assert_called_once()
        hits = search(self.engine, "software", client=self.client)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]["name"], "Computer Science")
        self.assertEqual(hits[0]["similarity"], 1)
        self.assertNotIn("embedding", hits[0])
        with self.engine.begin() as c:
            c.exec_driver_sql("UPDATE majors SET embedding_model='old' WHERE cip_code='11.0701'")
        self.assertEqual(ingest(self.engine, client=self.client), 1)
        self.assertEqual(len(self.client.call_args.kwargs["input"]), 1)

    def test_no_charge_for_invalid_or_missing_data(self):
        for interests in ("", "   ", "a"*1501, "games"):
            with self.assertRaises(ValueError):
                search(self.engine, interests, client=self.client)
        self.client.assert_not_called()

    def test_malformed_batch(self):
        api = self.client
        api.side_effect = None
        for bad in ([0]*DIMENSIONS, [1], [float("nan")]*DIMENSIONS):
            api.return_value = dict(model=MODEL, embeddings=[bad])
            with self.assertRaises(ValueError):
                generate_embeddings(["example"], client=self.client)

    def test_agent_uses_retrieved_context(self):
        ingest(self.engine, client=self.client)
        model = Mock()
        bound = model.bind_tools.return_value
        bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"id": "one", "name": "search_similar_majors",
                                               "args": {"interests": "programming"}}]),
            AIMessage(content="Explore Computer Science."),
        ]
        agent = MajorDiscoveryAgent(engine=self.engine, model=model, embedding_client=self.client)
        self.addCleanup(agent.close)
        self.assertIn("Computer Science", agent.ask("I enjoy programming"))
        evidence = bound.invoke.call_args.args[0][-1]
        self.assertIsInstance(evidence, ToolMessage)
        self.assertIn(details("11.0701")["skills"], evidence.text)
        self.assertTrue(self.client.call_args.kwargs["input"][0].endswith("Query: programming"))

    def test_local_cache_and_export(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            vectors = prepare(path, client=self.client)
            self.assertEqual(prepare(path, client=self.client), vectors)
            self.client.assert_called_once()
            hits = match("software", path, client=self.client)
            self.assertEqual(hits[0]["name"], "Computer Science")
            self.assertEqual(self.client.call_count, 2)
            sql = path.with_suffix(".sql")
            export_sql(vectors, sql)
            self.assertIn("extensions.vector(1024)", sql.read_text())
            self.assertIn("team''s", sql.read_text())

    def test_readback_and_repair(self):
        ingest(self.engine, client=self.client)
        self.assertEqual(verify(self.engine), 10)
        with self.engine.begin() as conn:
            conn.exec_driver_sql("UPDATE majors SET skills=NULL WHERE cip_code='11.0701'")
        with self.assertRaisesRegex(ValueError, "out of date"):
            verify(self.engine)
        self.assertEqual(ingest(self.engine, client=self.client), 1)
        self.assertEqual(verify(self.engine), 10)
