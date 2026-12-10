-- sql/eicu/09_cardiac_surgery_cohort.sql - eICU-CRD v2.0: cardiac-surgery APACHE admission diagnoses (CABG, valve surgery,
-- thoracic aortic surgery, heart transplantation), first such stay per patient, primary-cohort flags. Writes
-- extub_rev.features_v3 and exports eicu_features_v3.csv (row-level; keep it on your own machine).
-- Expected primary cohort on eICU-CRD v2.0: 4518 stays, 175 reintubations, 54 hospitals.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP TABLE cs_dx AS
SELECT s.patientunitstayid, p.uniquepid, p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber,
       p.apacheadmissiondx,
       (p.apacheadmissiondx ILIKE '%CABG%'
        OR p.apacheadmissiondx ILIKE '%valve replacement%' OR p.apacheadmissiondx ILIKE '%valve repair%'
        OR p.apacheadmissiondx ILIKE '%valve surgery%'
        OR p.apacheadmissiondx ILIKE '%thoracic aortic%'
        OR p.apacheadmissiondx ILIKE '%heart transplant%') AS cardiac_surgery
FROM extub_rev.sids s JOIN patient p ON p.patientunitstayid = s.patientunitstayid;

CREATE TEMP TABLE first_cs AS
SELECT DISTINCT ON (uniquepid) patientunitstayid FROM cs_dx WHERE cardiac_surgery
ORDER BY uniquepid, hospitaldischargeyear, patienthealthsystemstayid, unitvisitnumber, patientunitstayid;

DROP TABLE IF EXISTS extub_rev.eicu_cohort_v7;

CREATE TABLE extub_rev.eicu_cohort_v7 AS
SELECT v.*, d.apacheadmissiondx, d.cardiac_surgery,
       (v.patientunitstayid IN (SELECT patientunitstayid FROM first_cs)) AS first_cs_stay
FROM extub_rev.eicu_cohort_v6 v JOIN cs_dx d ON d.patientunitstayid = v.patientunitstayid;

ALTER TABLE extub_rev.eicu_cohort_v7 ADD COLUMN in_primary_v7 boolean;

UPDATE extub_rev.eicu_cohort_v7 SET in_primary_v7 = cardiac_surgery AND first_cs_stay AND obs60 AND NOT comfort_pre;

CREATE UNIQUE INDEX ON extub_rev.eicu_cohort_v7 (patientunitstayid);

SELECT count(*) AS screened_stays, count(*) FILTER (WHERE cardiac_surgery) AS cardiac_surgery_stays,
       count(DISTINCT uniquepid) FILTER (WHERE cardiac_surgery) AS cardiac_surgery_patients
FROM cs_dx;

SELECT s.step, count(*) AS n, count(DISTINCT c.hospitalid) AS hospitals, sum(c.extubation_failure) AS composite_events,
       sum(c.reintubated_48h) AS reint, sum(c.death_48h) AS deaths
FROM extub_rev.eicu_cohort_v7 c
CROSS JOIN (VALUES ('0 v5 final'), ('1 + cardiac-surgery APACHE diagnosis'), ('2 + first cardiac-surgery stay per patient'),
                   ('3 + >=60 min in ICU before extubation'), ('4 + no comfort care at extubation')) s(step)
WHERE s.step = '0 v5 final'
   OR (s.step LIKE '1%' AND c.cardiac_surgery)
   OR (s.step LIKE '2%' AND c.cardiac_surgery AND c.first_cs_stay)
   OR (s.step LIKE '3%' AND c.cardiac_surgery AND c.first_cs_stay AND c.obs60)
   OR (s.step LIKE '4%' AND c.in_primary_v7)
GROUP BY s.step ORDER BY s.step;

SELECT count(*) FILTER (WHERE in_primary_v7) AS composite_stays,
       sum(extubation_failure) FILTER (WHERE in_primary_v7) AS composite_events,
       count(*) FILTER (WHERE in_primary_v7 AND NOT (death_48h = 1 AND reintubated_48h = 0)) AS primary_stays,
       sum(reintubated_48h) FILTER (WHERE in_primary_v7 AND NOT (death_48h = 1 AND reintubated_48h = 0)) AS primary_events,
       count(DISTINCT hospitalid) FILTER (WHERE in_primary_v7 AND NOT (death_48h = 1 AND reintubated_48h = 0)) AS primary_hospitals
FROM extub_rev.eicu_cohort_v7;

DROP TABLE IF EXISTS extub_rev.features_v3;

CREATE TABLE extub_rev.features_v3 AS SELECT * FROM extub_rev.features_v2;

UPDATE extub_rev.features_v3 f SET
  in_composite_sensitivity = c.in_primary_v7,
  in_primary_reint = c.in_primary_v7 AND NOT (c.death_48h = 1 AND c.reintubated_48h = 0),
  definition = 'eicu features v3'
FROM extub_rev.eicu_cohort_v7 c WHERE c.patientunitstayid = f.patientunitstayid;

CREATE UNIQUE INDEX ON extub_rev.features_v3 (patientunitstayid);

SELECT count(*) FILTER (WHERE in_primary_reint) AS primary_stays, sum(y_reint48) FILTER (WHERE in_primary_reint) AS primary_events,
       count(*) FILTER (WHERE in_composite_sensitivity) AS composite_stays,
       sum(y_composite48) FILTER (WHERE in_composite_sensitivity) AS composite_events
FROM extub_rev.features_v3;

\copy (SELECT * FROM extub_rev.features_v3 ORDER BY patientunitstayid) TO 'eicu_features_v3.csv' WITH (FORMAT csv, HEADER)
