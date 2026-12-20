-- Run once as project owner. Assign passwords separately.
CREATE ROLE collegeiq_reader LOGIN;
CREATE ROLE collegeiq_ingester LOGIN;
GRANT USAGE ON SCHEMA collegeiq TO collegeiq_reader, collegeiq_ingester;
REVOKE ALL ON ALL TABLES IN SCHEMA collegeiq FROM PUBLIC, anon, authenticated;
GRANT SELECT ON ALL TABLES IN SCHEMA collegeiq TO collegeiq_reader;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA collegeiq TO collegeiq_ingester;
