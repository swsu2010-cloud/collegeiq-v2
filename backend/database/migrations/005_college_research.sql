-- Apply as schema owner after the pgvector extension is installed in extensions.
BEGIN;
CREATE TABLE IF NOT EXISTS collegeiq.documents (
    document_id text PRIMARY KEY,
    unit_id integer NOT NULL REFERENCES collegeiq.colleges(unit_id),
    cip_code text NOT NULL REFERENCES collegeiq.majors(cip_code),
    title text NOT NULL,
    source_url text NOT NULL,
    retrieved_at timestamptz NOT NULL,
    revision text NOT NULL,
    UNIQUE (unit_id, cip_code, source_url)
);
CREATE TABLE IF NOT EXISTS collegeiq.document_chunks (
    document_id text NOT NULL REFERENCES collegeiq.documents(document_id),
    revision text NOT NULL,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    section text NOT NULL,
    content text NOT NULL,
    embedding_model text NOT NULL,
    embedding extensions.vector(1024) NOT NULL,
    PRIMARY KEY (document_id, revision, chunk_index)
);
REVOKE ALL ON collegeiq.documents, collegeiq.document_chunks FROM PUBLIC, anon, authenticated;
GRANT SELECT ON collegeiq.documents, collegeiq.document_chunks TO collegeiq_reader;
GRANT SELECT, INSERT, UPDATE ON collegeiq.documents, collegeiq.document_chunks TO collegeiq_ingester;
COMMIT;
