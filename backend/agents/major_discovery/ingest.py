"""Populate existing major rows. Only --apply uses local Ollama and writes to Supabase."""
import argparse
import json

from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError

from database.connection import connect
from .tools.catalog import catalog, pending
from embeddings.ollama import DIMENSIONS, MODEL, generate_embeddings, validate_vectors


def ingest(engine, *, client=None):
    changes = pending(engine)
    if not changes:
        return 0
    vectors = generate_embeddings([r["content"] for r in changes], client=client)
    stmt = text("""
        UPDATE majors SET description=:description, skills=:skills, career_paths=:career_paths,
            embedding=CAST(:vector AS extensions.vector(1024)),
            embedding_model=:model, embedding_hash=:embedding_hash
        WHERE cip_code=:cip_code AND name=:name
    """)
    with engine.begin() as conn:
        for row, vector in zip(changes, vectors, strict=True):
            result = conn.execute(stmt, dict(row, vector=json.dumps(vector), model=MODEL))
            if result.rowcount != 1:
                raise ValueError("Major catalog changed during import. Transaction rolled back.")
    return len(changes)


def verify(reader):
    """Check committed data independently using the read-only connection."""
    profiles = catalog()
    if pending(reader):
        raise ValueError("Some stored profiles are missing or out of date.")
    stmt = text("""
        SELECT cip_code, CAST(embedding AS text) AS vector_data
        FROM majors WHERE cip_code IN :codes
    """).bindparams(bindparam("codes", expanding=True))
    with reader.connect() as conn:
        rows = conn.execute(stmt, {"codes": list(profiles)}).mappings().all()
    vectors = validate_vectors([json.loads(row["vector_data"]) for row in rows], len(profiles))
    if len({tuple(v) for v in vectors}) != len(profiles):
        raise ValueError("Duplicate major embeddings detected.")
    return len(vectors)


def main():
    parser = argparse.ArgumentParser(description="Prepare 1024-dimensional major embeddings")
    parser.add_argument("--verify", action="store_true", help="Read back profiles and validate vectors")
    parser.add_argument("--apply", action="store_true", help="Embed changed profiles and update Supabase")
    args = parser.parse_args()
    if not (args.apply or args.verify):
        for code, row in catalog().items():
            print(code, row["name"])
        print("Local validation only. No database or API calls.")
        return
    try:
        if args.apply:
            engine = connect(write=True)
            try:
                updated = ingest(engine)
                print(f"Committed {updated} changed profiles using {MODEL}.")
            finally:
                engine.dispose()
        if args.verify:
            reader = connect()
            try:
                print(f"Verified {verify(reader)} profiles and distinct {DIMENSIONS}-dimensional vectors.")
            finally:
                reader.dispose()
    except SQLAlchemyError:
        parser.error("Check migration 004, ingester access and database connectivity.")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
