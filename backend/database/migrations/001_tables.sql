BEGIN;
CREATE SCHEMA IF NOT EXISTS collegeiq;
REVOKE ALL ON SCHEMA collegeiq FROM PUBLIC;
SET LOCAL search_path TO collegeiq;
CREATE TABLE IF NOT EXISTS colleges (
  unit_id integer PRIMARY KEY, name text NOT NULL, city text, state text,
  control integer, locale integer, website text, directory_year integer NOT NULL,
  source_url text NOT NULL
);
CREATE TABLE IF NOT EXISTS majors (
  cip_code text PRIMARY KEY, name text NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS college_admissions (
  unit_id integer REFERENCES colleges, year integer NOT NULL,
  applicants integer CHECK (applicants >= 0), admitted integer CHECK (admitted >= 0),
  acceptance_rate_pct numeric(6,3) CHECK (acceptance_rate_pct BETWEEN 0 AND 100),
  sat_reading_25 integer, sat_reading_75 integer, sat_math_25 integer, sat_math_75 integer,
  act_25 integer, act_75 integer, source_url text NOT NULL,
  PRIMARY KEY (unit_id, year), CHECK (admitted <= applicants)
);
CREATE TABLE IF NOT EXISTS college_costs (
  unit_id integer REFERENCES colleges, year integer NOT NULL,
  in_state_tuition integer, out_state_tuition integer,
  in_state_fees integer, out_state_fees integer, room_board integer,
  source_url text NOT NULL, PRIMARY KEY (unit_id, year)
);
CREATE TABLE IF NOT EXISTS college_majors (
  unit_id integer REFERENCES colleges, cip_code text REFERENCES majors,
  year integer NOT NULL, degrees_awarded integer CHECK (degrees_awarded >= 0),
  source_url text NOT NULL, PRIMARY KEY (unit_id, cip_code, year)
);
COMMIT;
