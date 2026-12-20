-- Run as project owner in the Supabase SQL Editor.
BEGIN;
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
GRANT USAGE ON SCHEMA extensions TO collegeiq_reader, collegeiq_ingester;

-- Exact cosine search across ten rows needs no approximate vector index.
ALTER TABLE collegeiq.majors
    ADD COLUMN IF NOT EXISTS description text,
    ADD COLUMN IF NOT EXISTS skills text,
    ADD COLUMN IF NOT EXISTS career_paths text,
    ADD COLUMN IF NOT EXISTS embedding extensions.vector(3072),
    ADD COLUMN IF NOT EXISTS embedding_model text,
    ADD COLUMN IF NOT EXISTS embedding_hash text;
COMMIT;
