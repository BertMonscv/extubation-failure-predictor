-- sql/mimic/01_cohort.sql - MIMIC-IV v3.1: cohort, extubation and reintubation (Additional file 4).
-- Stays: ICU stays after CABG, valve surgery, thoracic aortic surgery or heart transplantation (ICD-9-CM / ICD-10-PCS
-- procedure codes; open or percutaneous endoscopic approaches), beginning on or after the date of surgery; the first
-- such stay of the admission and the first admission of each adult patient.
-- Invasive episodes come from the derived ventilation table of the MIMIC Code Repository; the extubation time is the
-- last ventilator-parameter record of the first episode, after merging episodes not separated by >= 120 min with
-- off-ventilator documentation in between. Extubation must be confirmed within 12 h, before any new episode, by
-- off-ventilator documentation (an oxygen-delivery device, room air or a non-invasive mask); the first episode must
-- begin within 12 h of ICU admission; tracheostomy excludes the stay. Marker
-- parameters are selected by the same data-driven rule as in eICU-CRD; reintubation is a later episode with a marker
-- parameter, or tracheostomy ventilation, within 48 h.
-- Writes mimic_rev.cohort_v2 and prints aggregate counts only.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

\set first_win 720
\set confirm_win 720
\set break_gap 120
\set doc_gap 60

CREATE SCHEMA IF NOT EXISTS mimic_rev;

-- Qualifying procedure codes, ICU stays of those admissions, derived invasive-ventilation episodes

CREATE TEMP TABLE proc_all AS
SELECT subject_id, hadm_id, chartdate, icd_code, icd_version,
  ((icd_version = 9 AND (icd_code LIKE '361%' OR icd_code LIKE '362%' OR icd_code LIKE '351%' OR icd_code LIKE '352%' OR icd_code LIKE '353%'
     OR icd_code IN ('3835', '3845', '3751')))
   OR (icd_version = 10 AND (icd_code ~ '^021[0-3][04]' OR icd_code ~ '^02[RQ][FGHJ][04]' OR icd_code ~ '^02(RW|RX|BW)[04]' OR icd_code ~ '^02YA0'))) AS cs_code
FROM mimiciv_hosp.procedures_icd
WHERE (icd_version = 9 AND (icd_code LIKE '35%' OR icd_code LIKE '36%' OR icd_code LIKE '38%' OR icd_code = '3751'))
   OR (icd_version = 10 AND icd_code LIKE '02%');

DELETE FROM proc_all WHERE NOT cs_code;

CREATE INDEX ON proc_all (hadm_id);

CREATE TEMP TABLE stays_all AS
SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime, ie.outtime, ie.first_careunit
FROM mimiciv_icu.icustays ie WHERE ie.hadm_id IN (SELECT hadm_id FROM proc_all);

CREATE INDEX ON stays_all (stay_id);

ANALYZE stays_all;

CREATE TEMP TABLE vent AS
SELECT v.stay_id, v.starttime, v.endtime, v.ventilation_status
FROM mimiciv_derived.ventilation v JOIN stays_all s ON s.stay_id = v.stay_id;

CREATE INDEX ON vent (stay_id, starttime);

ANALYZE vent;

-- Base cohort: first qualifying stay of the admission (on or after the surgery date), first admission per adult

CREATE TEMP TABLE cs_hadm AS
SELECT hadm_id, min(chartdate) AS first_proc_date,
  bool_or((icd_version = 9 AND (icd_code LIKE '361%' OR icd_code LIKE '362%')) OR (icd_version = 10 AND icd_code LIKE '021%')) AS cabg,
  bool_or((icd_version = 9 AND (icd_code LIKE '351%' OR icd_code LIKE '352%' OR icd_code LIKE '353%')) OR (icd_version = 10 AND icd_code ~ '^02[RQ][FGHJ]')) AS valve,
  bool_or((icd_version = 9 AND icd_code IN ('3835', '3845')) OR (icd_version = 10 AND icd_code ~ '^02(RW|RX|BW)')) AS aortic,
  bool_or((icd_version = 9 AND icd_code = '3751') OR (icd_version = 10 AND icd_code LIKE '02YA%')) AS transplant
FROM proc_all WHERE cs_code GROUP BY hadm_id;

CREATE TEMP TABLE idx_stay AS
SELECT DISTINCT ON (s.hadm_id) s.*, h.first_proc_date, h.cabg, h.valve, h.aortic, h.transplant
FROM stays_all s JOIN cs_hadm h ON h.hadm_id = s.hadm_id
WHERE s.intime::date >= h.first_proc_date
ORDER BY s.hadm_id, s.intime;

CREATE TEMP TABLE base AS
SELECT DISTINCT ON (i.subject_id) i.*, ad.admittime, ad.deathtime
FROM idx_stay i
JOIN mimiciv_hosp.admissions ad ON ad.hadm_id = i.hadm_id
JOIN mimiciv_hosp.patients pt ON pt.subject_id = i.subject_id
WHERE pt.anchor_age + (EXTRACT(YEAR FROM ad.admittime) - pt.anchor_year) >= 18
ORDER BY i.subject_id, ad.admittime, i.intime;

CREATE INDEX ON base (stay_id);

ANALYZE base;

-- Ventilator-parameter rows, oxygen-device rows and off-ventilator documentation

CREATE TEMP TABLE vsx AS
SELECT vs.stay_id, vs.charttime,
  bool_or(vs.tidal_volume_set IS NOT NULL) AS p_tv_set,
  bool_or(vs.tidal_volume_observed IS NOT NULL) AS p_tv_obs,
  bool_or(vs.tidal_volume_spontaneous IS NOT NULL) AS p_tv_spont,
  bool_or(vs.plateau_pressure IS NOT NULL) AS p_plateau,
  bool_or(vs.respiratory_rate_set IS NOT NULL) AS p_rr_set,
  bool_or(vs.respiratory_rate_total IS NOT NULL) AS p_rr_total,
  bool_or(vs.minute_volume IS NOT NULL) AS p_mv,
  bool_or(vs.peep IS NOT NULL) AS p_peep,
  bool_or(vs.ventilator_mode IS NOT NULL OR vs.ventilator_mode_hamilton IS NOT NULL) AS p_mode
FROM mimiciv_derived.ventilator_setting vs JOIN base b ON b.stay_id = vs.stay_id
GROUP BY vs.stay_id, vs.charttime;

CREATE TEMP TABLE vs_rows AS
SELECT stay_id, charttime FROM vsx WHERE p_tv_set OR p_tv_obs OR p_plateau OR p_rr_set OR p_mv OR p_peep OR p_mode;

CREATE INDEX ON vs_rows (stay_id, charttime);

ANALYZE vs_rows;

CREATE TEMP TABLE od AS
SELECT o.stay_id, o.charttime, lower(btrim(o.o2_delivery_device_1)) AS dev
FROM mimiciv_derived.oxygen_delivery o JOIN base b ON b.stay_id = o.stay_id
WHERE o.o2_delivery_device_1 IS NOT NULL;

CREATE INDEX ON od (stay_id, charttime);

ANALYZE od;

CREATE TEMP TABLE ev AS
SELECT DISTINCT o.stay_id, o.charttime FROM od o
WHERE o.dev IN ('nasal cannula', 'face tent', 'non-rebreather', 'aerosol-cool', 'venti mask', 'medium conc mask', 'ultrasonic neb',
                'vapomist', 'oxymizer', 'high flow neb', 'high flow nasal cannula', 'bipap mask', 'cpap mask', 'none')
  AND NOT EXISTS (SELECT 1 FROM vs_rows r WHERE r.stay_id = o.stay_id AND r.charttime = o.charttime);

CREATE INDEX ON ev (stay_id, charttime);

ANALYZE ev;

CREATE TEMP TABLE prow AS
SELECT stay_id, charttime, 'tv_set'::text AS param FROM vsx WHERE p_tv_set
UNION ALL SELECT stay_id, charttime, 'tv_observed' FROM vsx WHERE p_tv_obs
UNION ALL SELECT stay_id, charttime, 'tv_spontaneous' FROM vsx WHERE p_tv_spont
UNION ALL SELECT stay_id, charttime, 'plateau' FROM vsx WHERE p_plateau
UNION ALL SELECT stay_id, charttime, 'rr_set' FROM vsx WHERE p_rr_set
UNION ALL SELECT stay_id, charttime, 'rr_total' FROM vsx WHERE p_rr_total
UNION ALL SELECT stay_id, charttime, 'minute_volume' FROM vsx WHERE p_mv
UNION ALL SELECT stay_id, charttime, 'peep' FROM vsx WHERE p_peep
UNION ALL SELECT stay_id, charttime, 'vent_mode' FROM vsx WHERE p_mode
UNION ALL SELECT stay_id, charttime, 'ett_device' FROM od WHERE dev = 'endotracheal tube';

CREATE INDEX ON prow (stay_id, charttime);

ANALYZE prow;

-- Invasive episodes (including tracheostomy episodes) and the last ventilator-parameter row of each

CREATE TEMP TABLE iv AS
SELECT v.stay_id, v.starttime, v.endtime, v.ventilation_status,
       row_number() OVER (PARTITION BY v.stay_id ORDER BY v.starttime) AS k
FROM vent v JOIN base b ON b.stay_id = v.stay_id
WHERE v.ventilation_status IN ('InvasiveVent', 'Tracheostomy');

ALTER TABLE iv ADD COLUMN last_vs timestamp;

UPDATE iv SET last_vs = coalesce((SELECT max(r.charttime) FROM vs_rows r WHERE r.stay_id = iv.stay_id
                                    AND r.charttime >= iv.starttime AND r.charttime < iv.endtime), iv.starttime);

CREATE INDEX ON iv (stay_id, k);

ANALYZE iv;

CREATE TEMP TABLE first_ep AS
SELECT DISTINCT ON (stay_id) stay_id, k, starttime AS mv_start
FROM iv WHERE ventilation_status = 'InvasiveVent' ORDER BY stay_id, starttime;

-- Episodes are merged unless the next one starts >= 120 min after the last ventilator row with off-ventilator
-- documentation in between (same rule as in eICU-CRD); the extubation time is the last row of the merged period

CREATE TEMP TABLE chain AS
WITH RECURSIVE c AS (
  SELECT i.stay_id, i.k, i.endtime, i.last_vs, i.ventilation_status
  FROM first_ep f JOIN iv i ON i.stay_id = f.stay_id AND i.k = f.k
  UNION ALL
  SELECT n.stay_id, n.k, n.endtime, n.last_vs, n.ventilation_status
  FROM c JOIN iv n ON n.stay_id = c.stay_id AND n.k = c.k + 1
  WHERE n.starttime < c.last_vs + :break_gap * interval '1 minute'
     OR NOT EXISTS (SELECT 1 FROM ev e WHERE e.stay_id = c.stay_id AND e.charttime > c.last_vs AND e.charttime < n.starttime)
)
SELECT * FROM c;

CREATE TEMP TABLE per AS
SELECT stay_id, max(k) AS last_k, count(*) AS n_eps, bool_or(ventilation_status = 'Tracheostomy') AS trach_in_period
FROM chain GROUP BY stay_id;

ALTER TABLE per ADD COLUMN anchor timestamp;

UPDATE per SET anchor = c.last_vs FROM chain c WHERE c.stay_id = per.stay_id AND c.k = per.last_k;

CREATE INDEX ON per (stay_id);

-- Confirmation, early start, tracheostomy, death within 48 h

CREATE TEMP TABLE nlab AS
SELECT b.*, f.mv_start, p.anchor, p.n_eps, p.last_k, p.trach_in_period,
       nx.starttime AS next_start,
       (SELECT min(e.charttime) FROM ev e WHERE e.stay_id = b.stay_id AND e.charttime > p.anchor) AS first_ev,
       EXISTS (SELECT 1 FROM iv t WHERE t.stay_id = b.stay_id AND t.ventilation_status = 'Tracheostomy' AND t.starttime < f.mv_start) AS trach_before,
       (SELECT min(t.starttime) FROM iv t WHERE t.stay_id = b.stay_id AND t.k > p.last_k) AS reint_any_time
FROM base b
JOIN first_ep f ON f.stay_id = b.stay_id
JOIN per p ON p.stay_id = b.stay_id
LEFT JOIN iv nx ON nx.stay_id = b.stay_id AND nx.k = p.last_k + 1;

ALTER TABLE nlab ADD COLUMN early boolean, ADD COLUMN confirmed boolean, ADD COLUMN trach_flag boolean,
  ADD COLUMN reint_core_time timestamp, ADD COLUMN reint_any_48h int, ADD COLUMN reint_core_48h int, ADD COLUMN death_48h int,
  ADD COLUMN failure_core int, ADD COLUMN failure_any int, ADD COLUMN in_final boolean;

UPDATE nlab SET
  early = mv_start >= intime - interval '60 minutes' AND mv_start <= intime + :first_win * interval '1 minute',
  confirmed = coalesce(first_ev <= anchor + :confirm_win * interval '1 minute' AND (next_start IS NULL OR first_ev < next_start), false),
  trach_flag = trach_in_period OR trach_before,
  reint_any_48h = coalesce(reint_any_time <= anchor + interval '48 hours', false)::int,
  death_48h = (deathtime IS NOT NULL AND deathtime >= anchor AND deathtime <= anchor + interval '48 hours')::int;

UPDATE nlab SET in_final = early AND confirmed AND NOT trach_flag;

CREATE INDEX ON nlab (stay_id);

ANALYZE nlab;

-- Marker parameters: coverage >= 5% in the 6 h before extubation and, 3-12 h after it, <= 1% of that coverage;
-- reintubation = a later episode with a marker parameter, or tracheostomy ventilation

CREATE TEMP TABLE sel_pop AS
SELECT stay_id, anchor FROM nlab
WHERE in_final AND (reint_any_time IS NULL OR reint_any_time > anchor + interval '12 hours');

CREATE TEMP TABLE core_sel AS
SELECT x.param,
  count(DISTINCT x.stay_id) FILTER (WHERE x.charttime >= s.anchor - interval '6 hours' AND x.charttime <= s.anchor) AS n_w1,
  count(DISTINCT x.stay_id) FILTER (WHERE x.charttime >= s.anchor + interval '3 hours' AND x.charttime <= s.anchor + interval '12 hours') AS n_w3
FROM sel_pop s JOIN prow x ON x.stay_id = s.stay_id
WHERE x.charttime >= s.anchor - interval '6 hours' AND x.charttime <= s.anchor + interval '12 hours'
GROUP BY x.param;

ALTER TABLE core_sel ADD COLUMN w1 float8, ADD COLUMN w3 float8, ADD COLUMN is_core boolean;

UPDATE core_sel SET w1 = n_w1::float8 / (SELECT count(*) FROM sel_pop), w3 = n_w3::float8 / (SELECT count(*) FROM sel_pop);

UPDATE core_sel SET is_core = w1 >= 0.05 AND w3 <= 0.01 * w1;

UPDATE nlab SET reint_core_time = (
  SELECT min(t.starttime) FROM iv t
  WHERE t.stay_id = nlab.stay_id AND t.k > nlab.last_k
    AND (t.ventilation_status = 'Tracheostomy'
         OR EXISTS (SELECT 1 FROM prow x JOIN core_sel cs ON cs.param = x.param AND cs.is_core
                    WHERE x.stay_id = t.stay_id AND x.charttime >= t.starttime AND x.charttime <= t.endtime)))
WHERE in_final;

UPDATE nlab SET reint_core_48h = coalesce(reint_core_time <= anchor + interval '48 hours', false)::int;

UPDATE nlab SET failure_core = GREATEST(reint_core_48h, death_48h), failure_any = GREATEST(reint_any_48h, death_48h);

DROP TABLE IF EXISTS mimic_rev.cohort_v2;

CREATE TABLE mimic_rev.cohort_v2 AS
SELECT subject_id, hadm_id, stay_id, first_careunit, first_proc_date, cabg, valve, aortic, transplant,
       intime, mv_start, anchor AS extubation_time, first_ev AS first_offvent_evidence, n_eps AS merged_invasive_episodes,
       reint_any_time, reint_core_time, reint_any_48h, reint_core_48h, death_48h,
       failure_core AS extubation_failure, failure_any AS extubation_failure_any,
       round((EXTRACT(EPOCH FROM anchor - intime) / 60.0)::numeric, 1) AS icu_minutes_before_extubation,
       early, confirmed, trach_flag, in_final, 'mimic v2'::text AS definition
FROM nlab;

CREATE UNIQUE INDEX ON mimic_rev.cohort_v2 (stay_id);

-- Aggregate output: selection population, marker parameters, participant flow

SELECT (SELECT count(*) FROM sel_pop) AS selection_population;

SELECT param, n_w1, n_w3, round(w1::numeric, 3) AS w1_coverage, round(w3::numeric, 4) AS w3_coverage,
       round((w3 / NULLIF(w1, 0))::numeric, 4) AS w3_over_w1, is_core
FROM core_sel ORDER BY is_core DESC, param;

SELECT (SELECT count(*) FROM idx_stay) AS postop_icu_stays,
       (SELECT count(*) FROM base) AS adult_first_per_subject,
       (SELECT count(*) FROM nlab) AS with_invasive_episode,
       (SELECT count(*) FROM nlab WHERE early) AS early_episode,
       (SELECT count(*) FROM nlab WHERE early AND trach_flag) AS trach_excluded,
       (SELECT count(*) FROM nlab WHERE early AND NOT trach_flag AND NOT confirmed) AS not_confirmed,
       (SELECT count(*) FROM nlab WHERE in_final) AS final_cohort,
       (SELECT count(*) FROM nlab WHERE in_final AND n_eps > 1) AS final_with_merged_episodes;
