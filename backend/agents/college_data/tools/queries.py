"""Fixed read queries. Only pilot identifiers reach the database."""
from decimal import Decimal
import re

from sqlalchemy import bindparam, text
from observability.database import read_rows

from ..config import COLLEGES, MAJORS

ALIASES = {
    104151: ["ASU", "Arizona State", "Arizona State University", "ASU Tempe"],
    110635: ["Berkeley", "UC Berkeley", "Cal"],
    110662: ["UCLA", "UC Los Angeles"],
    243744: ["Stanford"],
    243780: ["Purdue", "Purdue University", "Purdue West Lafayette"],
}
MAJOR_ALIASES = {
    "cs": "11.0701", "ee": "14.1001", "math": "27.0101",
    "business": "52.0201", "econ": "45.0601", "poli sci": "45.1001",
}


def normalize(name):
    return " ".join(re.findall(r"[a-z0-9]+", name.lower()))


SCHOOLS = {normalize(name): uid for uid, official in COLLEGES.items()
           for name in [official, *ALIASES[uid]]}
DISCIPLINES = {normalize(name): code for code, name in MAJORS.items()} | MAJOR_ALIASES


class Reader:
    def __init__(self, engine):
        self.engine = engine

    def read(self, sql, colleges, year, major=None):
        if colleges is None:
            ids = list(COLLEGES)
        else:
            ids = [SCHOOLS.get(normalize(name)) for name in colleges]
            if not ids or None in ids:
                raise ValueError("Unknown or empty college selection. Use " + ", ".join(COLLEGES.values()))
        if year != 2023:
            raise ValueError("Only IPEDS reporting year 2023 is loaded.")
        codes = list(MAJORS)
        if major is not None:
            code = major if major in MAJORS else DISCIPLINES.get(normalize(major))
            if not code:
                raise ValueError("Unknown major. Use " + ", ".join(MAJORS.values()))
            codes = [code]
        stmt = text(sql).bindparams(bindparam("ids", expanding=True))
        params = {"ids": ids, "year": year}
        if ":codes" in sql:
            stmt = stmt.bindparams(bindparam("codes", expanding=True))
            params["codes"] = codes
        with self.engine.connect() as conn:
            rows = read_rows(conn, stmt, params)
            return [{k: float(v) if isinstance(v, Decimal) else v for k, v in row.items()}
                    for row in rows]
