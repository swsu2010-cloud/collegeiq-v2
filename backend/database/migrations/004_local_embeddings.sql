-- Run as project owner after 003. Abort if resizing could discard any vectors.
BEGIN;
LOCK TABLE collegeiq.majors IN ACCESS EXCLUSIVE MODE;
DO $$
DECLARE
    current_dims integer;
BEGIN
    SELECT atttypmod INTO STRICT current_dims FROM pg_attribute
    WHERE attrelid = 'collegeiq.majors'::regclass AND attname = 'embedding'
      AND atttypid = 'extensions.vector'::regtype AND NOT attisdropped;
    IF current_dims <> 1024 THEN
        IF EXISTS (SELECT 1 FROM collegeiq.majors WHERE embedding IS NOT NULL) THEN
            RAISE EXCEPTION 'Existing embeddings found. Migration cancelled to preserve them.';
        END IF;
        ALTER TABLE collegeiq.majors ALTER COLUMN embedding TYPE extensions.vector(1024)
            USING embedding::extensions.vector(1024);
    END IF;
END $$;
COMMIT;
