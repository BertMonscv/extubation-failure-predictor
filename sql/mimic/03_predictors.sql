-- sql/mimic/03_predictors.sql - MIMIC-IV v3.1: the 28 predictors (Additional file 2), with the windows used in eICU-CRD:
-- laboratory and arterial blood-gas values from 6 h before ICU admission to extubation; vital signs from ICU admission
-- to extubation as means or maxima of hourly means; last FiO2 of the first episode; ventilation duration from ICU
-- admission to extubation; Charlson comorbidities of the admission; renal replacement therapy started before
-- extubation or chronic dialysis. Writes mimic_rev.features_v1.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

CREATE TEMP TABLE coh AS
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime, c.mv_start, c.extubation_time AS ext,
       c.reint_core_48h, c.death_48h, c.extubation_failure, c.in_primary
FROM mimic_rev.cohort_v3 c WHERE c.in_final;

CREATE UNIQUE INDEX ON coh (stay_id);

CREATE INDEX ON coh (subject_id);

ANALYZE coh;

CREATE TEMP TABLE f_fio2 AS
SELECT DISTINCT ON (c.stay_id) c.stay_id, v.fio2 AS last_fio2
FROM coh c JOIN mimiciv_derived.ventilator_setting v ON v.stay_id = c.stay_id
WHERE v.fio2 BETWEEN 21 AND 100 AND v.charttime >= c.mv_start AND v.charttime <= c.ext
ORDER BY c.stay_id, v.charttime DESC, v.fio2 DESC;

CREATE TEMP TABLE f_vit AS
SELECT stay_id, avg(sbp_h) AS sbp_mean, max(sbp_h) AS sbp_max, avg(rr_h) AS resp_rate_mean, avg(spo2_h) AS spo2_mean
FROM (SELECT c.stay_id, floor(EXTRACT(EPOCH FROM v.charttime - c.intime) / 3600.0) AS b,
             avg(v.sbp) FILTER (WHERE v.sbp BETWEEN 30 AND 300) AS sbp_h,
             avg(v.resp_rate) FILTER (WHERE v.resp_rate > 0 AND v.resp_rate <= 80) AS rr_h,
             avg(v.spo2) FILTER (WHERE v.spo2 BETWEEN 50 AND 100) AS spo2_h
      FROM coh c JOIN mimiciv_derived.vitalsign v ON v.stay_id = c.stay_id
      WHERE v.charttime >= c.intime AND v.charttime <= c.ext
      GROUP BY 1, 2) h
GROUP BY stay_id;

CREATE TEMP TABLE f_cbc AS
SELECT c.stay_id,
       min(x.hemoglobin) FILTER (WHERE x.hemoglobin BETWEEN 3 AND 25) AS hemoglobin_min,
       max(x.platelet) FILTER (WHERE x.platelet BETWEEN 5 AND 1500) AS platelets_max
FROM coh c JOIN mimiciv_derived.complete_blood_count x ON x.subject_id = c.subject_id
WHERE x.charttime >= c.intime - interval '6 hours' AND x.charttime <= c.ext
GROUP BY c.stay_id;

CREATE TEMP TABLE f_coag AS
SELECT c.stay_id,
       max(x.pt) FILTER (WHERE x.pt BETWEEN 5 AND 150) AS pt_max,
       min(x.ptt) FILTER (WHERE x.ptt BETWEEN 10 AND 200) AS ptt_min,
       max(x.ptt) FILTER (WHERE x.ptt BETWEEN 10 AND 200) AS ptt_max,
       max(x.inr) FILTER (WHERE x.inr BETWEEN 0.5 AND 20) AS inr_max,
       min(x.fibrinogen) FILTER (WHERE x.fibrinogen BETWEEN 30 AND 1500) AS fibrinogen_min
FROM coh c JOIN mimiciv_derived.coagulation x ON x.subject_id = c.subject_id
WHERE x.charttime >= c.intime - interval '6 hours' AND x.charttime <= c.ext
GROUP BY c.stay_id;

CREATE TEMP TABLE f_chem AS
SELECT c.stay_id,
       min(x.aniongap) FILTER (WHERE x.aniongap BETWEEN -10 AND 60) AS aniongap_min,
       max(x.aniongap) FILTER (WHERE x.aniongap BETWEEN -10 AND 60) AS aniongap_max,
       max(x.sodium) FILTER (WHERE x.sodium BETWEEN 100 AND 200) AS sodium_max,
       min(x.bicarbonate) FILTER (WHERE x.bicarbonate BETWEEN 2 AND 60) AS bicarbonate_min,
       max(x.bun) FILTER (WHERE x.bun BETWEEN 1 AND 300) AS bun_max,
       min(x.creatinine) FILTER (WHERE x.creatinine BETWEEN 0.1 AND 30) AS creatinine_min,
       min(x.potassium) FILTER (WHERE x.potassium BETWEEN 1 AND 15) AS potassium_min
FROM coh c JOIN mimiciv_derived.chemistry x ON x.subject_id = c.subject_id
WHERE x.charttime >= c.intime - interval '6 hours' AND x.charttime <= c.ext
GROUP BY c.stay_id;

CREATE TEMP TABLE f_bg AS
SELECT c.stay_id,
       min(b.po2) FILTER (WHERE b.specimen = 'ART.' AND b.po2 BETWEEN 10 AND 800) AS po2_min,
       max(b.po2) FILTER (WHERE b.specimen = 'ART.' AND b.po2 BETWEEN 10 AND 800) AS po2_max,
       max(b.pco2) FILTER (WHERE b.specimen = 'ART.' AND b.pco2 BETWEEN 5 AND 200) AS pco2_max,
       min(b.ph) FILTER (WHERE b.specimen = 'ART.' AND b.ph BETWEEN 6.5 AND 8.0) AS ph_min,
       max(b.lactate) FILTER (WHERE b.lactate BETWEEN 0.1 AND 40) AS lactate_max
FROM coh c JOIN mimiciv_derived.bg b ON b.subject_id = c.subject_id
WHERE b.charttime >= c.intime - interval '6 hours' AND b.charttime <= c.ext
GROUP BY c.stay_id;

CREATE TEMP TABLE rrt_first AS
SELECT r.stay_id, min(r.charttime) FILTER (WHERE r.dialysis_active = 1) AS first_active
FROM mimiciv_derived.rrt r JOIN coh c ON c.stay_id = r.stay_id GROUP BY r.stay_id;

CREATE TEMP TABLE chronic_dx AS
SELECT DISTINCT d.hadm_id FROM mimiciv_hosp.diagnoses_icd d JOIN coh c ON c.hadm_id = d.hadm_id
WHERE (d.icd_version = 9 AND d.icd_code IN ('5856', 'V4511', 'V4512', 'V560', 'V568'))
   OR (d.icd_version = 10 AND d.icd_code IN ('N186', 'Z992', 'Z9115'));

DROP TABLE IF EXISTS mimic_rev.features_v1;

CREATE TABLE mimic_rev.features_v1 AS
SELECT c.stay_id, c.subject_id, c.hadm_id,
       round((EXTRACT(EPOCH FROM c.ext - c.intime) / 3600.0)::numeric, 3) AS mv_duration_hours,
       f.last_fio2, v.spo2_mean, v.resp_rate_mean, v.sbp_mean, v.sbp_max,
       h.hemoglobin_min, h.platelets_max, g.pt_max, g.ptt_min, g.ptt_max, g.inr_max, g.fibrinogen_min,
       k.aniongap_min, k.aniongap_max, k.sodium_max, k.bicarbonate_min, k.bun_max, k.creatinine_min, k.potassium_min,
       b.po2_min, b.po2_max, b.pco2_max, b.ph_min, b.lactate_max,
       coalesce(ch.cerebrovascular_disease, 0)::int AS cerebrovascular_disease,
       coalesce(ch.congestive_heart_failure, 0)::int AS congestive_heart_failure,
       (coalesce(rf.first_active <= c.ext, false) OR cd.hadm_id IS NOT NULL)::int AS received_rrt,
       coalesce(rf.first_active <= c.ext, false)::int AS rrt_icu_before_extubation,
       (cd.hadm_id IS NOT NULL)::int AS chronic_dialysis,
       c.reint_core_48h AS y_reint48, c.extubation_failure AS y_composite48, c.death_48h,
       (c.in_primary AND NOT (c.death_48h = 1 AND c.reint_core_48h = 0)) AS in_primary_reint,
       c.in_primary AS in_composite_sensitivity,
       'mimic features v1'::text AS definition
FROM coh c
LEFT JOIN f_fio2 f ON f.stay_id = c.stay_id
LEFT JOIN f_vit v ON v.stay_id = c.stay_id
LEFT JOIN f_cbc h ON h.stay_id = c.stay_id
LEFT JOIN f_coag g ON g.stay_id = c.stay_id
LEFT JOIN f_chem k ON k.stay_id = c.stay_id
LEFT JOIN f_bg b ON b.stay_id = c.stay_id
LEFT JOIN mimiciv_derived.charlson ch ON ch.hadm_id = c.hadm_id
LEFT JOIN rrt_first rf ON rf.stay_id = c.stay_id
LEFT JOIN chronic_dx cd ON cd.hadm_id = c.hadm_id;

CREATE UNIQUE INDEX ON mimic_rev.features_v1 (stay_id);

-- Aggregate output: cohorts and outcomes

SELECT count(*) AS stays, count(*) FILTER (WHERE in_primary_reint) AS primary_stays,
       sum(y_reint48) FILTER (WHERE in_primary_reint) AS primary_events,
       count(*) FILTER (WHERE in_composite_sensitivity) AS composite_stays,
       sum(y_composite48) FILTER (WHERE in_composite_sensitivity) AS composite_events
FROM mimic_rev.features_v1;
