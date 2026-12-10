-- sql/mimic/05_whole_blood_electrolytes.sql - MIMIC-IV v3.1: whole-blood sodium and potassium (blood-gas analyser) when no
-- serum value exists in the window; the source is recorded. Writes mimic_rev.features_v3 and exports
-- mimic_features_v3.csv (row-level; keep it on your own machine).

\set ON_ERROR_STOP on
SET statement_timeout = 0;

CREATE TEMP TABLE coh AS
SELECT f.stay_id, f.subject_id, c.intime, c.extubation_time AS ext, f.in_primary_reint
FROM mimic_rev.features_v2 f JOIN mimic_rev.cohort_v3 c ON c.stay_id = f.stay_id;

CREATE UNIQUE INDEX ON coh (stay_id);

CREATE INDEX ON coh (subject_id);

ANALYZE coh;

CREATE TEMP TABLE wb AS
SELECT c.stay_id,
       max(l.valuenum) FILTER (WHERE l.itemid = 50824 AND l.valuenum BETWEEN 100 AND 200) AS wb_sodium_max,
       min(l.valuenum) FILTER (WHERE l.itemid = 50822 AND l.valuenum BETWEEN 1 AND 15) AS wb_potassium_min
FROM mimiciv_hosp.labevents l JOIN coh c ON c.subject_id = l.subject_id
WHERE l.itemid IN (50824, 50822) AND l.valuenum IS NOT NULL
  AND l.charttime >= c.intime - interval '6 hours' AND l.charttime <= c.ext
GROUP BY c.stay_id;

DROP TABLE IF EXISTS mimic_rev.features_v3;

CREATE TABLE mimic_rev.features_v3 AS
SELECT f.*,
       CASE WHEN f.sodium_max IS NOT NULL THEN 'serum' WHEN w.wb_sodium_max IS NOT NULL THEN 'whole_blood' END AS sodium_source,
       CASE WHEN f.potassium_min IS NOT NULL THEN 'serum' WHEN w.wb_potassium_min IS NOT NULL THEN 'whole_blood' END AS potassium_source,
       w.wb_sodium_max, w.wb_potassium_min
FROM mimic_rev.features_v2 f LEFT JOIN wb w ON w.stay_id = f.stay_id;

-- Aggregate output: serum minus whole-blood value where both exist

SELECT count(*) FILTER (WHERE sodium_max IS NOT NULL AND wb_sodium_max IS NOT NULL) AS both_sodium,
       percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY (sodium_max - wb_sodium_max)::float8)
         FILTER (WHERE sodium_max IS NOT NULL AND wb_sodium_max IS NOT NULL) AS sodium_serum_minus_wb_q25_50_75,
       count(*) FILTER (WHERE potassium_min IS NOT NULL AND wb_potassium_min IS NOT NULL) AS both_potassium,
       percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY (potassium_min - wb_potassium_min)::float8)
         FILTER (WHERE potassium_min IS NOT NULL AND wb_potassium_min IS NOT NULL) AS potassium_serum_minus_wb_q25_50_75
FROM mimic_rev.features_v3 WHERE in_primary_reint;

UPDATE mimic_rev.features_v3 SET sodium_max = coalesce(sodium_max, wb_sodium_max),
                                 potassium_min = coalesce(potassium_min, wb_potassium_min),
                                 definition = 'mimic features v3';

ALTER TABLE mimic_rev.features_v3 DROP COLUMN wb_sodium_max, DROP COLUMN wb_potassium_min;

CREATE UNIQUE INDEX ON mimic_rev.features_v3 (stay_id);

-- Aggregate output: source of sodium and potassium by anchor-year group

SELECT p.anchor_year_group, count(*) AS n,
       count(*) FILTER (WHERE f.sodium_source = 'serum') AS sodium_serum,
       count(*) FILTER (WHERE f.sodium_source = 'whole_blood') AS sodium_whole_blood,
       count(*) FILTER (WHERE f.sodium_source IS NULL) AS sodium_missing,
       count(*) FILTER (WHERE f.potassium_source = 'whole_blood') AS potassium_whole_blood,
       count(*) FILTER (WHERE f.potassium_source IS NULL) AS potassium_missing
FROM mimic_rev.features_v3 f JOIN mimiciv_hosp.patients p ON p.subject_id = f.subject_id
WHERE f.in_primary_reint GROUP BY ROLLUP (1) ORDER BY 1;

\copy (SELECT * FROM mimic_rev.features_v3 ORDER BY stay_id) TO 'mimic_features_v3.csv' WITH (FORMAT csv, HEADER)
