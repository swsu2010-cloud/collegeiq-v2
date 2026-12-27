"""Portable profile cache for local search and optional manual Supabase import."""
import argparse
import json
import math
from pathlib import Path

from embeddings.ollama import MODEL, validate_vectors, generate_embeddings
from observability.tracer import event
from .tools.catalog import catalog
from .tools.embeddings import embed_interests

CACHE = Path(__file__).resolve().parents[2] / "data" / "major_vectors.json"


def prepare(path=CACHE, *, client=None, refresh=False):
    profiles = catalog()
    hashes = {code: row["embedding_hash"] for code, row in profiles.items()}
    if path.is_file() and not refresh:
        saved = json.loads(path.read_text())
        if saved["model"] == MODEL and saved["hashes"] == hashes:
            vectors = [saved["vectors"][code] for code in profiles]
            return dict(zip(profiles, validate_vectors(vectors, len(profiles)), strict=True))
    batch = generate_embeddings([p["content"] for p in profiles.values()], client=client)
    vectors = dict(zip(profiles, batch, strict=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(model=MODEL, hashes=hashes, vectors=vectors)))
    return vectors


def rank(query_vector, vectors, limit=3):
    profiles = catalog()
    results = []
    for code, v in vectors.items():
        similarity = sum(a*b for a, b in zip(query_vector, v, strict=True)) / (
            math.hypot(*query_vector) * math.hypot(*v))
        row = profiles[code].copy()
        del row["content"], row["embedding_hash"]
        results.append(dict(row, similarity=similarity))
    return sorted(results, key=lambda row: (-row["similarity"], row["cip_code"]))[:limit]


def match(interests, path=CACHE, *, client=None):
    query = embed_interests(interests, client=client)
    results = rank(query, prepare(path, client=client))
    event("rag.matches", "major similarity", source="local vectors", matches=[
        {"major": r["name"], "similarity": r["similarity"]} for r in results])
    return results


def export_sql(vectors, path):
    """Generate a file only. Never execute the SQL."""
    def quote(value):
        return "'" + value.replace("'", "''") + "'"

    values = []
    for code, row in catalog().items():
        fields = [code, row["name"], row["description"], row["skills"], row["career_paths"],
                  row["embedding_hash"], json.dumps(vectors[code], separators=(",", ":"))]
        values.append("(" + ", ".join(map(quote, fields)) + ")")
    sql = """-- Run after migration 004. Updates only matching rows with empty vectors.
WITH profiles(code, name, description, skills, paths, fingerprint, vec) AS (VALUES
""" + ",\n".join(values) + f"""
)
UPDATE collegeiq.majors AS m
SET description=p.description, skills=p.skills, career_paths=p.paths,
    embedding_model='{MODEL}', embedding_hash=p.fingerprint,
    embedding=CAST(p.vec AS extensions.vector(1024))
FROM profiles AS p
WHERE m.cip_code=p.code AND m.name=p.name AND m.embedding IS NULL
RETURNING m.cip_code, m.name, extensions.vector_dims(m.embedding) AS dimensions;
"""
    path.write_text(sql)


def main():
    parser = argparse.ArgumentParser(description="Build local Qwen3 vectors and optional SQL export")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--export-sql", action="store_true")
    args = parser.parse_args()
    try:
        vectors = prepare(refresh=args.refresh)
        print(f"{len(vectors)} profiles ready in {CACHE}")
        if args.export_sql:
            path = CACHE.with_suffix(".sql")
            export_sql(vectors, path)
            print(f"Saved {path}. No database writes.")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
