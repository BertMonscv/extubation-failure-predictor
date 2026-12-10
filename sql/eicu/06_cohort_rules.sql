-- sql/eicu/06_cohort_rules.sql - eICU-CRD v2.0: extubation >= 60 min after ICU admission; comfort care documented by
-- 60 min after extubation; first screened stay per patient (replaced in script 09 by the first cardiac-surgery stay).
-- Writes extub_rev.eicu_cohort_v6 and prints aggregate counts only.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP TABLE f AS
SELECT c.patientunitstayid, c.hospitalid, c.ext_offset, c.reint_offset, c.reintubated_48h, c.death_48h, c.extubation_failure,
       p.uniquepid,
       LEAST(CASE WHEN p.unitdischargestatus = 'Expired' AND p.unitdischargeoffset - c.ext_offset BETWEEN 0 AND 2880 THEN p.unitdischargeoffset END,
             CASE WHEN p.hospitaldischargestatus = 'Expired' AND p.hospitaldischargeoffset - c.ext_offset BETWEEN 0 AND 2880 THEN p.hospitaldischargeoffset END) AS death_offset
FROM extub_rev.eicu_cohort_final c JOIN patient p ON p.patientunitstayid = c.patientunitstayid;

CREATE INDEX ON f (patientunitstayid);

ANALYZE f;

CREATE TEMP TABLE cl AS
SELECT c.patientunitstayid, c.cplitemoffset AS t, c.cplgroup AS g, c.cplitemvalue AS v
FROM careplangeneral c
WHERE c.patientunitstayid IN (SELECT patientunitstayid FROM extub_rev.eicu_vent_v5 WHERE variant = 'cp1h')
  AND c.cplgroup ILIKE '%limit%';

CREATE INDEX ON cl (patientunitstayid, t);

ANALYZE cl;

CREATE TEMP TABLE firststay AS
SELECT DISTINCT ON (p.uniquepid) s.patientunitstayid
FROM extub_rev.sids s JOIN patient p ON p.patientunitstayid = s.patientunitstayid
ORDER BY p.uniquepid, p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber, s.patientunitstayid;

ALTER TABLE f ADD COLUMN obs60 boolean, ADD COLUMN first_stay boolean, ADD COLUMN comfort_pre boolean;

UPDATE f SET obs60 = ext_offset >= 60,
             first_stay = patientunitstayid IN (SELECT patientunitstayid FROM firststay),
             comfort_pre = EXISTS (SELECT 1 FROM cl WHERE cl.patientunitstayid = f.patientunitstayid AND cl.v ILIKE '%comfort%' AND cl.t <= f.ext_offset + 60);

SELECT s.step, count(*) AS n, count(DISTINCT f.hospitalid) AS hospitals, sum(f.extubation_failure) AS events,
       round(avg(f.extubation_failure), 4) AS event_rate, sum(f.reintubated_48h) AS reint, sum(f.death_48h) AS deaths,
       round(avg(f.reintubated_48h), 4) AS reint_only_rate
FROM f CROSS JOIN (VALUES ('0 v5 final'), ('1 + >=60 min in ICU before extubation'), ('2 + first stay per patient'),
                          ('3 + no comfort care at extubation')) s(step)
WHERE s.step = '0 v5 final'
   OR (s.step LIKE '1%' AND f.obs60)
   OR (s.step LIKE '2%' AND f.obs60 AND f.first_stay)
   OR (s.step LIKE '3%' AND f.obs60 AND f.first_stay AND NOT f.comfort_pre)
GROUP BY s.step ORDER BY s.step;

DROP TABLE IF EXISTS extub_rev.eicu_cohort_v6;

CREATE TABLE extub_rev.eicu_cohort_v6 AS
SELECT c.*, f.uniquepid, f.death_offset, f.obs60, f.first_stay, f.comfort_pre,
       (f.obs60 AND f.first_stay AND NOT f.comfort_pre) AS in_primary
FROM extub_rev.eicu_cohort_final c JOIN f ON f.patientunitstayid = c.patientunitstayid;

CREATE UNIQUE INDEX ON extub_rev.eicu_cohort_v6 (patientunitstayid);

SELECT count(*) AS rows_saved, count(*) FILTER (WHERE in_primary) AS in_primary FROM extub_rev.eicu_cohort_v6;
