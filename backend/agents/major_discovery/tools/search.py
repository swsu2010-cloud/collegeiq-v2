import json

from sqlalchemy import bindparam, text

from agents.majors import MAJORS
from observability.database import read_rows
from observability.tracer import event
from .catalog import pending
from .embeddings import MODEL, embed_interests


def search(engine, interests, *, client=None, limit=3):
    interests = interests.strip()
    if not 1 <= limit <= len(MAJORS) or not 1 <= len(interests) <= 1500:
        raise ValueError("Provide 1–1500 characters of interests and a limit from 1 to 10.")
    if pending(engine):
        raise ValueError("Major embeddings missing or outdated. Run the major discovery importer.")
    vector = embed_interests(interests, client=client)
    # The connection's search_path is restricted to collegeiq.
    stmt = text("""
        SELECT cip_code, name, description, skills, career_paths,
            1 - (embedding OPERATOR(extensions.<=>) CAST(:query AS extensions.vector(1024))) AS similarity
        FROM majors
        WHERE cip_code IN :codes AND embedding_model=:model AND embedding IS NOT NULL
        ORDER BY similarity DESC NULLS LAST, cip_code ASC LIMIT :limit
    """).bindparams(bindparam("codes", expanding=True))
    with engine.connect() as conn:
        rows = read_rows(conn, stmt, dict(codes=list(MAJORS), query=json.dumps(vector),
                                          model=MODEL, limit=limit))
        event("rag.matches", "major similarity", matches=[
            {"major": r["name"], "similarity": r["similarity"]} for r in rows])
        return [dict(r) for r in rows]
