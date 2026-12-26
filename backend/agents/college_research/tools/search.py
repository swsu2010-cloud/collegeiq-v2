import json
import math
from datetime import datetime

from sqlalchemy import text
from embeddings.ollama import MODEL, generate_embeddings
from agents.majors import MAJORS
from observability.database import read_rows
from observability.tracer import current, event
from ..sources import CACHE, CIP, SCHOOLS, PAGES, PROGRAMS, resolve_major, program_id


def local_search(vector, school, limit, cache=CACHE, code=CIP):
    hits = []
    if code == CIP:
        sources = {f"{school}-cs-{topic}": url for topic, url in PAGES[school].items()}
    else:
        sources = {program_id(school, code): PROGRAMS[school][code]["url"]}
    for doc_id, url in sources.items():
        doc = json.loads((cache / f"{doc_id}.json").read_text())
        if doc["source_url"] != url:
            raise ValueError("Source changed. Refresh the local research index.")
        for chunk, v in zip(doc["chunks"], doc["vectors"], strict=True):
            score = sum(a*b for a,b in zip(vector, v, strict=True)) / (math.hypot(*vector)*math.hypot(*v))
            hits.append(dict(chunk, title=doc["title"], source_url=url,
                             retrieved_at=doc["retrieved_at"], similarity=score))
    return sorted(hits, key=lambda row: -row["similarity"])[:limit]


def database_search(conn, vector, school, limit, code=CIP):
    rows = read_rows(conn, text("""
        SELECT d.title, d.source_url, d.retrieved_at, c.section, c.content,
             1 - (c.embedding OPERATOR(extensions.<=>) CAST(:vec AS extensions.vector(1024))) AS similarity
        FROM documents d JOIN document_chunks c USING (document_id, revision)
        WHERE d.unit_id=:uid AND d.cip_code=:cip AND c.embedding_model=:model
        ORDER BY similarity DESC, d.document_id, c.chunk_index LIMIT :limit
    """), dict(uid=SCHOOLS[school][0], cip=code, model=MODEL, vec=json.dumps(vector), limit=limit))
    # PostgreSQL returns a datetime. A non-JSON value causes LangChain to
    # stringify the entire result as Python, losing the structured passages.
    hits = [dict(r) for r in rows]
    for hit in hits:
        if isinstance(hit.get("retrieved_at"), datetime):
            hit["retrieved_at"] = hit["retrieved_at"].isoformat()
    return hits


def search(question, engine=None, *, schools=None, major="Computer Science", client=None):
    code = resolve_major(major)
    if not question.strip() or len(question) > 1500:
        raise ValueError("Please enter a question of up to 1500 characters.")
    selected = list(dict.fromkeys(SCHOOLS if schools is None else schools))
    if not selected or set(selected) - SCHOOLS.keys():
        raise ValueError("Select one or more of stanford, berkeley, ucla, purdue, asu.")
    # A separate quota prevents one university from crowding others out of comparisons.
    limit = 5 if len(selected) == 1 else 2
    vector, = generate_embeddings([
        f"Instruct: Retrieve undergraduate {MAJORS[code]} passages answering the question."
        "\nQuery: " + question.strip()
    ], client=client)
    if engine is None:
        groups = {s: local_search(vector, s, limit, code=code) for s in selected}
    else:
        with engine.connect() as conn:
            groups = {s: database_search(conn, vector, s, limit, code) for s in selected}
    hits = []
    for school, rows in groups.items():
        related = PROGRAMS[school].get(code, {}).get("related")
        for row in rows:
            hits.append(dict(row, college=SCHOOLS[school][1], discipline=MAJORS[code],
                             related_program=related))
    if trace := current():
        with trace.lock:
            trace.metrics.counts["chunks"] += len(hits)
        event("rag.retrieval", MAJORS[code], schools=selected, limit_per_school=limit,
              source="database" if engine is not None else "local cache",
              count=len(hits), sources=len({r["source_url"] for r in hits}), passages=hits)
    return hits
