import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError

from agents.college_data import ingest
from agents.college_data.config import COLLEGES
from agents.college_data.tools.ipeds import FIELDS, download, prepare
from agents.college_data.tools.loader import load


class IngestionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for code in FIELDS:
            self.write(code)

    def write(self, code, skip=None, invalid=False):
        rows = [FIELDS[code].replace(" ", ",")]
        for uid, name in COLLEGES.items():
            if uid == skip:
                continue
            if code == "HD2023":
                rows.append(f"{uid},{name},Town,CA,1,11,example.org")
            elif code == "ADM2023":
                rows.append(f"{uid},100,{101 if invalid else 30},,,650,730,-2,-2")
            elif code == "IC2023_AY":
                rows.append(f"{uid},10000,20000,0,123,15000")
            else:
                for values in ("11.0701,1,5,0", "11.0701,2,5,3", "11.0701,1,7,6", "99.9999,1,5,1"):
                    rows.append(f"{uid},{values}")
        with ZipFile(self.folder / f"{code}.zip", "w") as z:
            if code == "C2023_A":
                z.writestr("original.csv", "obsolete")
            z.writestr(code + "_RV.csv", "\ufeff" + "\n".join(rows))

    def test_download_cache(self):
        cache = self.folder / "cache"
        def local_archive(url, timeout):
            return (self.folder / url.split("/")[-1]).open("rb")
        with patch("agents.college_data.tools.ipeds.urlopen", side_effect=local_archive) as fetch:
            download(cache)
            download(cache)
            self.assertEqual(fetch.call_count, 4)
        self.assertEqual(prepare(cache), prepare(self.folder))

    def test_scope_and_missing_values(self):
        batch = prepare(self.folder)
        self.assertEqual(len(batch["college_majors"]), 5)
        self.assertEqual(batch["college_majors"][0]["degrees_awarded"], 0)
        row = batch["college_admissions"][0]
        self.assertIsNone(row["sat_reading_25"])
        self.assertIsNone(row["act_75"])
        self.assertEqual(row["sat_math_75"], 730)
        self.assertEqual(row["acceptance_rate_pct"], 30)

    def test_partial_source_fails(self):
        self.write("IC2023_AY", skip=243744)
        with self.assertRaisesRegex(ValueError, "missing UNITIDs"):
            prepare(self.folder)

    def test_impossible_admissions_fail(self):
        self.write("ADM2023", invalid=True)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            prepare(self.folder)

    def test_dry_run_does_not_connect(self):
        with patch.object(sys, "argv", ["ingest", "--raw", str(self.folder)]), \
             patch.object(ingest, "connect") as connect:
            ingest.main()
            connect.assert_not_called()

    def local_engine(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        migration = Path(__file__).resolve().parents[1] / "database/migrations/001_tables.sql"
        with engine.begin() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            for stmt in migration.read_text().split(";"):
                if stmt.strip().startswith("CREATE TABLE"):
                    conn.exec_driver_sql(stmt)
        return engine

    def test_update_and_rollback(self):
        engine = self.local_engine()
        batch = prepare(self.folder)
        load(engine, batch)
        batch["college_costs"][0]["in_state_fees"] = 222
        load(engine, batch)
        batch["college_costs"][0]["in_state_fees"] = 333
        batch["college_majors"][0]["degrees_awarded"] = -10
        with self.assertRaises(IntegrityError):
            load(engine, batch)
        with engine.connect() as c:
            self.assertEqual(c.exec_driver_sql("SELECT MAX(in_state_fees) FROM college_costs").scalar(), 222)
            for table, rows in batch.items():
                self.assertEqual(c.exec_driver_sql(f"SELECT COUNT(*) FROM {table}").scalar(), len(rows))

    @unittest.skipUnless(all(Path(f"data/raw/{c}.zip").exists() for c in FIELDS), "no local IPEDS archives")
    def test_cached_ipeds_batch_roundtrip(self):
        batch = prepare(Path("data/raw"))
        engine = self.local_engine()
        load(engine, batch)
        load(engine, batch)
        with engine.connect() as c:
            for table, rows in batch.items():
                actual = c.exec_driver_sql(f"SELECT * FROM {table}").mappings().all()
                self.assertCountEqual([dict(r) for r in actual], rows)
