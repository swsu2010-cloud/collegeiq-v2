import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from sqlalchemy import create_engine, event

from agents.college_research.agent import CollegeResearchAgent
from agents.college_research.ingest import prepare, upload, verify
from agents.college_research.tools.extract import extract
from agents.college_research.tools.search import search
from embeddings.ollama import MODEL


class ResearchTest(TestCase):
    def test_clean_sections(self):
        title, chunks = extract("<main><h1>CS</h1><nav><p>Ignore</p></nav><h2>Study</h2>"
                                "<p>Research</p><h2>Diagram</h2><p>Consider this flow chart:</p></main>")
        self.assertEqual(title, "CS")
        self.assertEqual(chunks, [{"section": "Study", "content": "Research"}])
        with self.assertRaises(ValueError):
            extract("<main><h1>No text</h1></main>")

    def test_refresh(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)

        @event.listens_for(engine, "before_cursor_execute", retval=True)
        def adapt(conn, cursor, stmt, params, context, many):
            stmt = stmt.replace("CAST(? AS extensions.vector(1024))", "?")
            return stmt.replace("c.embedding OPERATOR(extensions.<=>) ?", "distance(c.embedding, ?)"), params

        with engine.begin() as c:
            c.connection.driver_connection.create_function("distance", 2, lambda a, b: 0)
            sql = (Path(__file__).resolve().parents[1] / "database/migrations/005_college_research.sql").read_text()
            for stmt in sql.split(";"):
                if stmt.strip().startswith("CREATE TABLE"):
                    c.exec_driver_sql(stmt.replace("collegeiq.", "").replace("extensions.vector(1024)", "text"))
        client = Mock(return_value={"model": MODEL, "embeddings": [[1.0]*1024]})
        doc = dict(school="stanford", document_id="pilot", title="CS", source_url="https://www.cs.stanford.edu/",
                   revision="v1", retrieved_at="2026-12-20", chunks=[dict(section="Study",content="Old")])
        with TemporaryDirectory() as tmp:
            for _ in range(2):
                upload(engine, prepare([doc], Path(tmp), client))
            self.assertEqual(client.call_count, 1)
            doc.update(revision="v2", chunks=[dict(section="Study",content="New")])
            upload(engine, prepare([doc], Path(tmp), client))
            verify(engine, [doc])
            other = dict(doc, school="purdue", document_id="purdue-cs-test",
                         source_url="https://www.cs.purdue.edu/", revision="other",
                         chunks=[dict(section="Another", content="Purdue")])
            upload(engine, prepare([other], Path(tmp), client))
            verify(engine, [doc, other])
            related = dict(doc, document_id="stanford-major-52.0201", cip_code="52.0201",
                           source_url="https://msande.stanford.edu/", revision="ms",
                           chunks=[dict(section="Requirements", content="MS&E")])
            upload(engine, prepare([related], Path(tmp), client))
            verify(engine, [related])
            matches = search("study", engine, major="Business Administration",
                             schools=["stanford"], client=client)
            self.assertEqual([r["content"] for r in matches], ["MS&E"])
            self.assertEqual(matches[0]["related_program"], "Management Science and Engineering")
            both = search("study", engine, client=client, schools=["stanford", "purdue"])
            self.assertEqual([r["college"] for r in both], ["Stanford", "Purdue"])
            hits = search("study", engine, client=client, schools=["stanford"])
            self.assertEqual([r["content"] for r in hits], ["New"])

    @patch("agents.college_research.agent.search")
    def test_citation_context(self, lookup):
        lookup.return_value = [{"content":"Evidence", "source_url":"https://www.cs.stanford.edu/"}]
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"id":"q","name":"search_college_programs",
                                               "args":{"question":"Research?", "major":"Computer Science"}}]),
            AIMessage(content="Example answer")]
        agent = CollegeResearchAgent(engine=Mock(), model=model)
        self.addCleanup(agent.close)
        self.assertEqual(agent.ask("Research?"), "Example answer")
        evidence = model.bind_tools.return_value.invoke.call_args.args[0][-1]
        self.assertEqual(json.loads(evidence.text), lookup.return_value)

    def test_reject_unknown_scope_before_embedding(self):
        client = Mock()
        with self.assertRaises(ValueError):
            search("research", schools=["unknown"], client=client)
        client.assert_not_called()

    def test_other_templates(self):
        title, chunks = extract("<title>BS</title><article><p>COMING SOON</p><h2>Admissions</h2>"
                                "<p>Applicants should read the published instructions on this page.</p></article>",
                                "ucla", "requirements")
        self.assertEqual(title, "BS")
        self.assertEqual([r["section"] for r in chunks], ["Admissions"])

    def test_program_registry(self):
        from agents.college_research.sources import PROGRAMS, SCHOOLS, CIP, resolve_major
        from agents.majors import MAJORS
        self.assertEqual(set(PROGRAMS), set(SCHOOLS))
        for entries in PROGRAMS.values():
            self.assertEqual(set(entries), set(MAJORS) - {CIP})
        for code, name in MAJORS.items():
            self.assertEqual(resolve_major(name.lower()), code)
        with self.assertRaises(ValueError):
            resolve_major("History")

    def test_program_extraction(self):
        from agents.college_research.tools.programs import extract_profile
        title, chunks = extract_profile(
            "<title>Management</title><main><nav><p>Unrelated</p></nav><h2>Program</h2>"
            "<p>" + "Design and management. " * 12 + "</p></main>", "stanford", "52.0201")
        self.assertIn("Management Science and Engineering", title)
        self.assertEqual([c["section"] for c in chunks], ["Program"])
        self.assertNotIn("Unrelated", chunks[0]["content"])
