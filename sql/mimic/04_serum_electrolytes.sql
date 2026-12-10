-- sql/mimic/04_serum_electrolytes.sql - MIMIC-IV v3.1: serum sodium, potassium and anion gap recomputed from labevents
-- with every blood-chemistry item id of these analytes. Writes mimic_rev.features_v2.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

CREATE TEMP TABLE coh AS
SELECT f.stay_id, f.subject_id, c.intime, c.extubation_time AS ext, f.in_primary_reint
FROM mimic_rev.features_v1 f JOIN mimic_rev.cohort_v3 c ON c.stay_id = f.stay_id;

CREATE UNIQUE INDEX ON coh (stay_id);

CREATE INDEX ON coh (subject_id);

ANALYZE coh;

CREATE TEMP TABLE le AS
SELECT c.stay_id, l.itemid, l.charttime, l.valuenum
FROM mimiciv_hosp.labevents l JOIN coh c ON c.subject_id = l.subject_id
WHERE l.charttime >= c.intime - interval '6 hours' AND l.charttime <= c.ext AND l.valuenum IS NOT NULL;

CREATE INDEX ON le (itemid);

ANALYZE le;

CREATE TEMP TABLE chem_ids AS
SELECT itemid, CASE label WHEN 'Sodium' THEN 'sodium' WHEN 'Potassium' THEN 'potassium' ELSE 'aniongap' END AS analyte
FROM mimiciv_hosp.d_labitems
WHERE label IN ('Sodium', 'Potassium', 'Anion Gap') AND fluid = 'Blood' AND category = 'Chemistry';

SELECT analyte, string_agg(itemid::text, ', ' ORDER BY itemid) AS itemids_used FROM chem_ids GROUP BY analyte ORDER BY analyte;

CREATE TEMP TABLE f_new AS
SELECT e.stay_id,
       max(e.valuenum) FILTER (WHERE k.analyte = 'sodium' AND e.valuenum BETWEEN 100 AND 200) AS sodium_max,
       min(e.valuenum) FILTER (WHERE k.analyte = 'potassium' AND e.valuenum BETWEEN 1 AND 15) AS potassium_min,
       min(e.valuenum) FILTER (WHERE k.analyte = 'aniongap' AND e.valuenum BETWEEN -10 AND 60) AS aniongap_min,
       max(e.valuenum) FILTER (WHERE k.analyte = 'aniongap' AND e.valuenum BETWEEN -10 AND 60) AS aniongap_max
FROM le e JOIN chem_ids k ON k.itemid = e.itemid GROUP BY e.stay_id;

DROP TABLE IF EXISTS mimic_rev.features_v2;

CREATE TABLE mimic_rev.features_v2 AS SELECT * FROM mimic_rev.features_v1;

UPDATE mimic_rev.features_v2 f SET
  sodium_max = coalesce(n.sodium_max, f.sodium_max), potassium_min = coalesce(n.potassium_min, f.potassium_min),
  aniongap_min = coalesce(n.aniongap_min, f.aniongap_min), aniongap_max = coalesce(n.aniongap_max, f.aniongap_max)
FROM f_new n WHERE n.stay_id = f.stay_id;

UPDATE mimic_rev.features_v2 SET definition = 'mimic features v2';

CREATE UNIQUE INDEX ON mimic_rev.features_v2 (stay_id);
