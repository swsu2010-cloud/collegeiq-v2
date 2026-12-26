import hashlib
import json
from pathlib import Path

from sqlalchemy import bindparam, text

from agents.majors import MAJORS
from observability.database import read_rows
from .embeddings import MODEL

DATA = Path(__file__).resolve().parents[1] / "data" / "majors.json"


def catalog():
    records = json.loads(DATA.read_text())
    if records.keys() != MAJORS.keys():
        raise ValueError("Major profiles must match the pilot CIP codes.")
    for code, row in records.items():
        fields = ("description", "skills", "career_paths")
        if set(row) != set(fields) or not all(row[f].strip() for f in fields):
            raise ValueError(f"Incomplete profile for {code}")
        content = "\n".join([MAJORS[code], *(row[f] for f in fields)])
        row.update(cip_code=code, name=MAJORS[code], content=content,
                   embedding_hash=hashlib.sha256(content.encode()).hexdigest())
    return records


def pending(engine):
    profiles = catalog()
    stmt = text("""
        SELECT cip_code, name, description, skills, career_paths, embedding_model, embedding_hash, embedding IS NOT NULL AS ready
        FROM majors WHERE cip_code IN :codes
    """).bindparams(bindparam("codes", expanding=True))
    with engine.connect() as conn:
        current = read_rows(conn, stmt, {"codes": list(profiles)})
    if {r["cip_code"]: r["name"] for r in current} != MAJORS:
        raise ValueError("Load the ten IPEDS majors before generating embeddings.")
    return [profiles[r["cip_code"]] for r in current
            if not r["ready"] or r["embedding_model"] != MODEL
            or any(r[k] != profiles[r["cip_code"]][k]
                   for k in ("embedding_hash", "description", "skills", "career_paths"))]
