-- sql/eicu/10_descriptors.sql - eICU-CRD v2.0: age, sex, race, APACHE admission diagnosis, unit, hospital characteristics
-- and surgery category for Table 1 and the subgroup analyses. Exports eicu_demo_v1.csv (row-level; keep it on your own
-- machine).

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

DROP TABLE IF EXISTS extub_rev.demo_v1;

CREATE TABLE extub_rev.demo_v1 AS
SELECT f.patientunitstayid,
       CASE WHEN p.age ~ '^[0-9]+$' THEN p.age::int WHEN p.age LIKE '%89%' THEN 90 END AS age,
       p.gender AS sex, p.ethnicity AS race, p.apacheadmissiondx, p.unittype, p.unitadmitsource,
       h.region, h.teachingstatus, h.numbedscategory,
       CASE WHEN p.apacheadmissiondx ILIKE '%CABG%' AND p.apacheadmissiondx ILIKE '%valve%' THEN 'cabg_valve'
            WHEN p.apacheadmissiondx ILIKE '%CABG%' THEN 'cabg'
            WHEN p.apacheadmissiondx ILIKE '%valve%' THEN 'valve'
            WHEN p.apacheadmissiondx ILIKE '%aort%' THEN 'aortic'
            WHEN p.apacheadmissiondx ILIKE '%transplant%' AND p.apacheadmissiondx ILIKE '%heart%' THEN 'transplant'
            ELSE 'other' END AS surgery_cat
FROM extub_rev.features_v2 f
JOIN patient p ON p.patientunitstayid = f.patientunitstayid
LEFT JOIN hospital h ON h.hospitalid = p.hospitalid;

CREATE UNIQUE INDEX ON extub_rev.demo_v1 (patientunitstayid);

SELECT count(*) AS n, round(avg(age), 1) AS age_mean,
       percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY age) AS age_q25_50_75,
       round(avg((sex = 'Female')::int), 3) AS share_female
FROM extub_rev.demo_v1 d JOIN extub_rev.features_v2 f ON f.patientunitstayid = d.patientunitstayid AND f.in_primary_reint;

SELECT d.surgery_cat, count(*) AS n, sum(f.y_reint48) AS events
FROM extub_rev.demo_v1 d JOIN extub_rev.features_v2 f ON f.patientunitstayid = d.patientunitstayid AND f.in_primary_reint
GROUP BY 1 ORDER BY 2 DESC;

\copy (SELECT * FROM extub_rev.demo_v1 ORDER BY patientunitstayid) TO 'eicu_demo_v1.csv' WITH (FORMAT csv, HEADER)
