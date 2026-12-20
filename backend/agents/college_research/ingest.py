"""Prepare the undergraduate research index locally, optionally publish with the ingester role."""
import argparse
import json
import math

from sqlalchemy import text

from agents.majors import MAJORS
from database.connection import connect
from embeddings.ollama import MODEL, generate_embeddings, validate_vectors
from .sources import CACHE, CIP, SCHOOLS, PROGRAMS
from .tools.download import download
from .tools.extract import documents
from .tools.programs import program_documents
from .tools.program_download import download_programs


def prepare(docs, cache=CACHE, client=None):
    for doc in docs:
        path = cache / (doc["document_id"] + ".json")
        saved = json.loads(path.read_text()) if path.exists() else {}
        if saved.get("revision") == doc["revision"]:
            vectors = saved["vectors"]
        else:
            label = SCHOOLS[doc["school"]][1]
            code = doc.get("cip_code", CIP)
            discipline = PROGRAMS[doc["school"]].get(code, {}).get("related", MAJORS[code])
            inputs = [f"{label} {discipline} | {doc['title']} | {c['section']}\n{c['content']}"
                      for c in doc["chunks"]]
            vectors = generate_embeddings(inputs, client=client)
        doc["vectors"] = validate_vectors(vectors, len(doc["chunks"]))
        path.write_text(json.dumps(doc))
    return docs


def upload(engine, docs):
    with engine.begin() as conn:
        for doc in docs:
            conn.execute(text("""
                INSERT INTO documents (document_id,unit_id,cip_code,title,source_url,retrieved_at,revision)
                VALUES (:document_id,:unit_id,:cip_code,:title,:source_url,:retrieved_at,:revision)
                ON CONFLICT(document_id) DO UPDATE SET title=excluded.title,
                    retrieved_at=excluded.retrieved_at, revision=excluded.revision,
                    source_url=excluded.source_url
            """), dict(doc, unit_id=SCHOOLS[doc["school"]][0], cip_code=doc.get("cip_code", CIP)))
            rows = [dict(chunk, doc_id=doc["document_id"], revision=doc["revision"],
                         idx=i, model=MODEL, vec=json.dumps(doc["vectors"][i]))
                    for i, chunk in enumerate(doc["chunks"])]
            conn.execute(text("""
                INSERT INTO document_chunks
                    (document_id,revision,chunk_index,section,content,embedding_model,embedding)
                VALUES (:doc_id,:revision,:idx,:section,:content,:model,CAST(:vec AS extensions.vector(1024)))
                ON CONFLICT(document_id,revision,chunk_index) DO NOTHING
            """), rows)


def verify(engine, docs):
    """Compare current rows against source metadata, extracted text and cached vectors."""
    with engine.connect() as conn:
        for doc in docs:
            rows = conn.execute(text("""
                SELECT d.title,d.source_url,d.revision,d.unit_id,d.cip_code,
                       c.chunk_index,c.section,c.content,c.embedding_model,CAST(c.embedding AS text)
                FROM documents d JOIN document_chunks c USING(document_id,revision)
                WHERE d.document_id=:id ORDER BY c.chunk_index
            """), {"id": doc["document_id"]}).all()
            if len(rows) != len(doc["chunks"]):
                raise ValueError(f"Chunk count mismatch: {doc['document_id']}")
            for idx, row in enumerate(rows):
                chunk = doc["chunks"][idx]
                expected = (doc["title"], doc["source_url"], doc["revision"],
                            SCHOOLS[doc["school"]][0], doc.get("cip_code", CIP), idx, chunk["section"], chunk["content"], MODEL)
                if row[:9] != expected or not all(
                    math.isclose(a, b, abs_tol=1e-7)
                    for a, b in zip(json.loads(row[9]), doc["vectors"][idx], strict=True)
                ):
                    raise ValueError(f"Stored chunk mismatch: {doc['document_id']} #{idx}")
            print("Verified", doc["document_id"], len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Fetch missing program pages")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch all pages")
    parser.add_argument("--apply", action="store_true", help="Also commit the index to Supabase")
    parser.add_argument("--verify", action="store_true", help="Check current rows with the reader role")
    parser.add_argument("--school", choices=SCHOOLS, action="append")
    parser.add_argument("--programs", action="store_true", help="Process nine additional disciplines instead of CS")
    args = parser.parse_args()
    if args.download or args.refresh:
        if args.programs:
            download_programs(args.school, args.refresh)
        else:
            download(args.refresh, args.school)
    source = program_documents if args.programs else documents
    docs = prepare(list(source(args.school)))
    for doc in docs:
        print(doc["title"], len(doc["chunks"]), "chunks")
    if args.apply:
        engine = connect(write=True)
        try:
            upload(engine, docs)
        finally:
            engine.dispose()
        print("Committed to Supabase.")
    if args.verify:
        reader = connect()
        try:
            verify(reader, docs)
        finally:
            reader.dispose()


if __name__ == "__main__":
    main()
