-- sql/mimic/06_descriptors.sql - MIMIC-IV v3.1: age, sex, race, anchor-year group, surgery type and first care unit for
-- Table 1 and the subgroup analyses. Exports mimic_demo_v1.csv (row-level; keep it on your own machine).

\set ON_ERROR_STOP on
SET statement_timeout = 0;

DROP TABLE IF EXISTS mimic_rev.demo_v1;

CREATE TABLE mimic_rev.demo_v1 AS
SELECT f.stay_id,
       pt.anchor_age + (EXTRACT(YEAR FROM ad.admittime) - pt.anchor_year)::int AS age,
       pt.gender AS sex,
       ad.race,
       pt.anchor_year_group AS year_group,
       c.cabg::int AS cabg, c.valve::int AS valve, c.aortic::int AS aortic, c.transplant::int AS transplant,
       c.first_careunit
FROM mimic_rev.features_v3 f
JOIN mimic_rev.cohort_v3 c ON c.stay_id = f.stay_id
JOIN mimiciv_hosp.patients pt ON pt.subject_id = c.subject_id
JOIN mimiciv_hosp.admissions ad ON ad.hadm_id = c.hadm_id;

CREATE UNIQUE INDEX ON mimic_rev.demo_v1 (stay_id);

SELECT count(*) AS n, round(avg(age), 1) AS age_mean,
       percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY age) AS age_q25_50_75,
       round(avg((sex = 'F')::int), 3) AS share_female,
       round(avg(cabg), 3) AS cabg, round(avg(valve), 3) AS valve, round(avg(aortic), 3) AS aortic,
       round(avg((cabg = 1 AND valve = 1)::int), 3) AS cabg_and_valve
FROM mimic_rev.demo_v1 d JOIN mimic_rev.features_v3 f ON f.stay_id = d.stay_id AND f.in_primary_reint;

\copy (SELECT * FROM mimic_rev.demo_v1 ORDER BY stay_id) TO 'mimic_demo_v1.csv' WITH (FORMAT csv, HEADER)
