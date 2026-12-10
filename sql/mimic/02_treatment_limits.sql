-- sql/mimic/02_treatment_limits.sql - MIMIC-IV v3.1: comfort care, documented end of ventilation, primary-cohort flags.
-- Comfort care documented by 60 min after extubation excludes the stay; so does extubation < 60 min after ICU admission.
-- Writes mimic_rev.cohort_v3 and prints aggregate counts only.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

CREATE TEMP TABLE c2 AS
SELECT c.*, ad.deathtime, ie.outtime
FROM mimic_rev.cohort_v2 c
JOIN mimiciv_hosp.admissions ad ON ad.hadm_id = c.hadm_id
JOIN mimiciv_icu.icustays ie ON ie.stay_id = c.stay_id
WHERE c.early;

CREATE INDEX ON c2 (stay_id);

ANALYZE c2;

CREATE TEMP TABLE cs AS
SELECT ce.stay_id, ce.charttime, ce.itemid, ce.value
FROM mimiciv_icu.chartevents ce JOIN c2 ON c2.stay_id = ce.stay_id
WHERE ce.itemid = 223758 OR ce.value ILIKE '%comfort measures%';

CREATE INDEX ON cs (stay_id, charttime);

ANALYZE cs;

ALTER TABLE c2 ADD COLUMN comfort_pre boolean, ADD COLUMN comfort_by_death boolean, ADD COLUMN dnr_dni_pre boolean, ADD COLUMN doc_end timestamp;

UPDATE c2 SET
  comfort_pre = EXISTS (SELECT 1 FROM cs WHERE cs.stay_id = c2.stay_id AND cs.value ILIKE '%comfort measures%'
                        AND cs.charttime <= c2.extubation_time + interval '60 minutes'),
  comfort_by_death = EXISTS (SELECT 1 FROM cs WHERE cs.stay_id = c2.stay_id AND cs.value ILIKE '%comfort measures%'
                             AND cs.charttime <= c2.deathtime),
  dnr_dni_pre = EXISTS (SELECT 1 FROM cs WHERE cs.stay_id = c2.stay_id AND cs.itemid = 223758
                        AND (cs.value ILIKE '%DNR%' OR cs.value ILIKE '%DNI%') AND cs.charttime <= c2.extubation_time + interval '60 minutes');

CREATE TEMP TABLE pe AS
SELECT p.stay_id, p.starttime, p.endtime,
       row_number() OVER (PARTITION BY p.stay_id ORDER BY p.starttime, p.endtime) AS j
FROM mimiciv_icu.procedureevents p JOIN c2 ON c2.stay_id = p.stay_id
WHERE p.itemid = 225792;

CREATE INDEX ON pe (stay_id, j);

CREATE TEMP TABLE doc_first AS
SELECT DISTINCT ON (c2.stay_id) c2.stay_id, q.j
FROM c2 JOIN pe q ON q.stay_id = c2.stay_id
WHERE q.starttime <= c2.extubation_time AND q.endtime >= c2.mv_start - interval '60 minutes'
ORDER BY c2.stay_id, q.starttime;

CREATE TEMP TABLE doc_chain AS
WITH RECURSIVE d AS (
  SELECT q.stay_id, q.j, q.endtime FROM doc_first f JOIN pe q ON q.stay_id = f.stay_id AND q.j = f.j
  UNION ALL
  SELECT q.stay_id, q.j, GREATEST(d.endtime, q.endtime) FROM d JOIN pe q ON q.stay_id = d.stay_id AND q.j = d.j + 1
  WHERE q.starttime < d.endtime + interval '60 minutes'
)
SELECT stay_id, max(endtime) AS doc_end FROM d GROUP BY stay_id;

UPDATE c2 SET doc_end = d.doc_end FROM doc_chain d WHERE d.stay_id = c2.stay_id;

-- Aggregate output: rules applied in turn to the confirmed extubations

SELECT s.step, count(*) AS n, sum(c2.extubation_failure) AS events, round(avg(c2.extubation_failure), 4) AS event_rate,
       sum(c2.reint_core_48h) AS reint, sum(c2.death_48h) AS deaths, round(avg(c2.reint_core_48h), 4) AS reint_only_rate
FROM c2 CROSS JOIN (VALUES ('0 v2 final'), ('1 + >=60 min in ICU before extubation'), ('2 + no comfort care at extubation')) s(step)
WHERE c2.in_final AND (s.step = '0 v2 final'
   OR (s.step LIKE '1%' AND c2.icu_minutes_before_extubation >= 60)
   OR (s.step LIKE '2%' AND c2.icu_minutes_before_extubation >= 60 AND NOT c2.comfort_pre))
GROUP BY s.step ORDER BY s.step;

DROP TABLE IF EXISTS mimic_rev.cohort_v3;

CREATE TABLE mimic_rev.cohort_v3 AS
SELECT c.*, x.comfort_pre, x.dnr_dni_pre, x.doc_end AS documented_ventilation_end,
       (c.icu_minutes_before_extubation >= 60) AS obs60,
       coalesce(c.in_final AND c.icu_minutes_before_extubation >= 60 AND NOT x.comfort_pre, false) AS in_primary
FROM mimic_rev.cohort_v2 c LEFT JOIN c2 x ON x.stay_id = c.stay_id;

CREATE UNIQUE INDEX ON mimic_rev.cohort_v3 (stay_id);

SELECT count(*) AS rows_saved, count(*) FILTER (WHERE in_primary) AS in_primary FROM mimic_rev.cohort_v3;
