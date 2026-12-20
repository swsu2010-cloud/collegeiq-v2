import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from agents.college_data.tools import build_tools


def test_engine():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    migration = Path(__file__).resolve().parents[1] / "database/migrations/001_tables.sql"
    with engine.begin() as c:
        for stmt in migration.read_text().split(";"):
            if stmt.strip().startswith("CREATE TABLE"):
                c.exec_driver_sql(stmt)
        c.exec_driver_sql("""INSERT INTO colleges (unit_id,name,state,directory_year,source_url)
            VALUES (243744,'Stanford University','CA',2023,'test'),(104151,'ASU','AZ',2023,'test'),
            (123,'Outside pilot','CA',2023,'test')""")
        c.exec_driver_sql("INSERT INTO majors VALUES ('11.0701','Computer Science')")
        c.exec_driver_sql("INSERT INTO college_majors VALUES (243744,'11.0701',2023,0,'test')")
        c.exec_driver_sql("""INSERT INTO college_admissions (unit_id,year,acceptance_rate_pct,source_url)
            VALUES (243744,2023,10.25,'test')""")
        c.exec_driver_sql("INSERT INTO college_costs VALUES (243744,2023,20,30,1,2,4,'test')")
    return engine


class CollegeToolTest(unittest.TestCase):
    def setUp(self):
        engine = test_engine()
        self.addCleanup(engine.dispose)
        self.tools = {t.name: t for t in build_tools(engine)}

    def test_scope(self):
        rows = self.tools["get_college_details"].invoke({"state": "ca"})["colleges"]
        self.assertEqual([r["name"] for r in rows], ["Stanford University"])

    def test_bad_filters(self):
        for filters in ({"colleges": ["Stanford", "Unknown"]}, {"colleges": ["' OR 1=1"]},
                        {"year": 2025}, {"colleges": []}):
            with self.assertRaises(ValueError):
                self.tools["get_admission_stats"].invoke(filters)

    def test_comparison(self):
        result = self.tools["compare_colleges"].invoke(
            {"colleges": ["stanford"], "major": "CS", "residency": "out_state"})
        self.assertEqual(result["admissions"]["admissions"][0]["acceptance_rate_pct"], 10.25)
        cost = result["costs"]["annual_usd"][0]
        self.assertEqual(cost["out_state_tuition_plus_fees"], 32)
        self.assertNotIn("in_state_tuition", cost)
        self.assertEqual(result["completions"]["first_major_bachelors"][0]["degrees_awarded"], 0)

    def test_missing_is_not_zero(self):
        data = self.tools["get_major_details"].invoke({"major": "11.0701"})
        self.assertEqual([r["degrees_awarded"] for r in data["first_major_bachelors"]], [None, 0])
