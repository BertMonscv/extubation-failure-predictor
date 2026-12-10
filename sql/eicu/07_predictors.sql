-- sql/eicu/07_predictors.sql - eICU-CRD v2.0: the 28 predictors (Additional file 2), with the windows used in MIMIC-IV:
-- laboratory and arterial blood-gas values from 6 h before ICU admission to extubation; vital signs from ICU admission
-- to extubation as means or maxima of hourly means; last FiO2 of the first episode; ventilation duration from ICU
-- admission to extubation; comorbidities from ICD codes (Quan) or past history; renal replacement therapy started
-- before extubation or chronic dialysis. Writes extub_rev.features_v1.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP TABLE coh AS
SELECT c.patientunitstayid, c.hospitalid, c.vent_start, c.ext_offset,
       c.reintubated_48h, c.death_48h, c.extubation_failure, c.in_primary
FROM extub_rev.eicu_cohort_v6 c;

CREATE UNIQUE INDEX ON coh (patientunitstayid);

ANALYZE coh;

CREATE TEMP TABLE fi AS
SELECT r.patientunitstayid, r.t, r.lab,
       CASE WHEN regexp_replace(r.val, '[^0-9.]', '', 'g') ~ '^[0-9]+(\.[0-9]+)?$'
            THEN regexp_replace(r.val, '[^0-9.]', '', 'g')::numeric END AS x
FROM extub_rev.rc_screened r JOIN coh c ON c.patientunitstayid = r.patientunitstayid
WHERE r.lab ILIKE '%fio2%' AND r.t >= c.vent_start AND r.t <= c.ext_offset;

UPDATE fi SET x = x * 100 WHERE x > 0 AND x <= 1;

CREATE TEMP TABLE f_fio2 AS
SELECT DISTINCT ON (patientunitstayid) patientunitstayid, x AS last_fio2
FROM fi WHERE x BETWEEN 21 AND 100
ORDER BY patientunitstayid, t DESC, x DESC;

CREATE TEMP TABLE vp AS
SELECT v.patientunitstayid, floor(v.observationoffset / 60.0) AS b,
       avg(v.systemicsystolic) FILTER (WHERE v.systemicsystolic BETWEEN 30 AND 300) AS art_sbp,
       avg(v.respiration) FILTER (WHERE v.respiration > 0 AND v.respiration <= 80) AS rr_h,
       avg(v.sao2) FILTER (WHERE v.sao2 BETWEEN 50 AND 100) AS spo2_h
FROM vitalperiodic v JOIN coh c ON c.patientunitstayid = v.patientunitstayid
WHERE v.observationoffset >= 0 AND v.observationoffset <= c.ext_offset
GROUP BY 1, 2;

CREATE TEMP TABLE va AS
SELECT v.patientunitstayid, floor(v.observationoffset / 60.0) AS b,
       avg(v.noninvasivesystolic) FILTER (WHERE v.noninvasivesystolic BETWEEN 30 AND 300) AS ni_sbp
FROM vitalaperiodic v JOIN coh c ON c.patientunitstayid = v.patientunitstayid
WHERE v.observationoffset >= 0 AND v.observationoffset <= c.ext_offset
GROUP BY 1, 2;

CREATE TEMP TABLE f_vit AS
SELECT patientunitstayid, avg(sbp_h) AS sbp_mean, max(sbp_h) AS sbp_max, avg(rr_h) AS resp_rate_mean, avg(spo2_h) AS spo2_mean
FROM (SELECT coalesce(p.patientunitstayid, a.patientunitstayid) AS patientunitstayid,
             CASE WHEN p.art_sbp IS NOT NULL AND a.ni_sbp IS NOT NULL THEN (p.art_sbp + a.ni_sbp) / 2.0
                  ELSE coalesce(p.art_sbp, a.ni_sbp) END AS sbp_h,
             p.rr_h, p.spo2_h
      FROM vp p FULL JOIN va a ON a.patientunitstayid = p.patientunitstayid AND a.b = p.b) x
GROUP BY patientunitstayid;

CREATE TEMP TABLE lb AS
SELECT l.patientunitstayid, l.labname, l.labresult AS v
FROM lab l JOIN coh c ON c.patientunitstayid = l.patientunitstayid
WHERE l.labname IN ('Hgb', 'platelets x 1000', 'PT', 'PTT', 'PT - INR', 'fibrinogen', 'anion gap', 'sodium', 'bicarbonate',
                    'BUN', 'creatinine', 'potassium', 'paO2', 'paCO2', 'pH', 'lactate')
  AND l.labresult IS NOT NULL AND l.labresultoffset >= -360 AND l.labresultoffset <= c.ext_offset;

CREATE TEMP TABLE f_lab AS
SELECT patientunitstayid,
       min(v) FILTER (WHERE labname = 'Hgb' AND v BETWEEN 3 AND 25) AS hemoglobin_min,
       max(v) FILTER (WHERE labname = 'platelets x 1000' AND v BETWEEN 5 AND 1500) AS platelets_max,
       max(v) FILTER (WHERE labname = 'PT' AND v BETWEEN 5 AND 150) AS pt_max,
       min(v) FILTER (WHERE labname = 'PTT' AND v BETWEEN 10 AND 200) AS ptt_min,
       max(v) FILTER (WHERE labname = 'PTT' AND v BETWEEN 10 AND 200) AS ptt_max,
       max(v) FILTER (WHERE labname = 'PT - INR' AND v BETWEEN 0.5 AND 20) AS inr_max,
       min(v) FILTER (WHERE labname = 'fibrinogen' AND v BETWEEN 30 AND 1500) AS fibrinogen_min,
       min(v) FILTER (WHERE labname = 'anion gap' AND v BETWEEN -10 AND 60) AS aniongap_min,
       max(v) FILTER (WHERE labname = 'anion gap' AND v BETWEEN -10 AND 60) AS aniongap_max,
       max(v) FILTER (WHERE labname = 'sodium' AND v BETWEEN 100 AND 200) AS sodium_max,
       min(v) FILTER (WHERE labname = 'bicarbonate' AND v BETWEEN 2 AND 60) AS bicarbonate_min,
       max(v) FILTER (WHERE labname = 'BUN' AND v BETWEEN 1 AND 300) AS bun_max,
       min(v) FILTER (WHERE labname = 'creatinine' AND v BETWEEN 0.1 AND 30) AS creatinine_min,
       min(v) FILTER (WHERE labname = 'potassium' AND v BETWEEN 1 AND 15) AS potassium_min,
       min(v) FILTER (WHERE labname = 'paO2' AND v BETWEEN 10 AND 800) AS po2_min,
       max(v) FILTER (WHERE labname = 'paO2' AND v BETWEEN 10 AND 800) AS po2_max,
       max(v) FILTER (WHERE labname = 'paCO2' AND v BETWEEN 5 AND 200) AS pco2_max,
       min(v) FILTER (WHERE labname = 'pH' AND v BETWEEN 6.5 AND 8.0) AS ph_min,
       max(v) FILTER (WHERE labname = 'lactate' AND v BETWEEN 0.1 AND 40) AS lactate_max
FROM lb GROUP BY patientunitstayid;

CREATE TEMP TABLE dx AS
SELECT d.patientunitstayid, d.diagnosisoffset AS t, upper(replace(btrim(x.code), '.', '')) AS code
FROM diagnosis d JOIN coh c ON c.patientunitstayid = d.patientunitstayid
CROSS JOIN LATERAL unnest(string_to_array(coalesce(d.icd9code, ''), ',')) AS x(code)
WHERE btrim(x.code) <> '';

CREATE TEMP TABLE dxf AS
SELECT patientunitstayid, t,
  (substr(code, 1, 3) = '428' OR substr(code, 1, 5) IN ('39891', '40201', '40211', '40291', '40401', '40403', '40411', '40413', '40491', '40493')
   OR substr(code, 1, 4) BETWEEN '4254' AND '4259'
   OR substr(code, 1, 3) IN ('I43', 'I50')
   OR substr(code, 1, 4) IN ('I099', 'I110', 'I130', 'I132', 'I255', 'I420', 'I425', 'I426', 'I427', 'I428', 'I429', 'P290')) AS chf,
  (substr(code, 1, 3) BETWEEN '430' AND '438' OR substr(code, 1, 5) = '36234'
   OR substr(code, 1, 3) IN ('G45', 'G46') OR substr(code, 1, 3) BETWEEN 'I60' AND 'I69' OR substr(code, 1, 4) = 'H340') AS cvd,
  (code IN ('5856', 'V4511', 'V4512', 'V560', 'V568', 'N186', 'Z992', 'Z9115')) AS dial
FROM dx;

CREATE TEMP TABLE ph AS
SELECT p.patientunitstayid,
       bool_or(p.pasthistorypath ILIKE '%congestive heart failure%') AS chf,
       bool_or(p.pasthistorypath ILIKE '%/strokes/%' OR p.pasthistorypath ILIKE '%TIA(s)%') AS cvd,
       bool_or(p.pasthistorypath ILIKE '%dialysis%') AS dial
FROM pasthistory p JOIN coh c ON c.patientunitstayid = p.patientunitstayid GROUP BY p.patientunitstayid;

CREATE TEMP TABLE tr AS
SELECT t.patientunitstayid, min(t.treatmentoffset) AS first_rrt
FROM treatment t JOIN coh c ON c.patientunitstayid = t.patientunitstayid
WHERE (t.treatmentstring ILIKE '%dialysis%' OR t.treatmentstring ILIKE '%C V V H%' OR t.treatmentstring ILIKE '%CVVH%'
       OR t.treatmentstring ILIKE '%CRRT%' OR t.treatmentstring ILIKE '%SLED%')
  AND t.treatmentoffset >= 0
GROUP BY t.patientunitstayid;

CREATE TEMP TABLE f_cm AS
SELECT c.patientunitstayid,
       coalesce(bool_or(d.chf), false) AS chf_icd, coalesce(bool_or(d.chf) FILTER (WHERE d.t <= c.ext_offset), false) AS chf_icd_pre,
       coalesce(bool_or(d.cvd), false) AS cvd_icd, coalesce(bool_or(d.cvd) FILTER (WHERE d.t <= c.ext_offset), false) AS cvd_icd_pre,
       coalesce(bool_or(d.dial), false) AS dial_icd,
       coalesce(max(p.chf::int), 0) = 1 AS chf_ph, coalesce(max(p.cvd::int), 0) = 1 AS cvd_ph, coalesce(max(p.dial::int), 0) = 1 AS dial_ph,
       coalesce(min(r.first_rrt) <= c.ext_offset, false) AS rrt_icu_pre
FROM coh c
LEFT JOIN dxf d ON d.patientunitstayid = c.patientunitstayid
LEFT JOIN ph p ON p.patientunitstayid = c.patientunitstayid
LEFT JOIN tr r ON r.patientunitstayid = c.patientunitstayid
GROUP BY c.patientunitstayid, c.ext_offset;

DROP TABLE IF EXISTS extub_rev.features_v1;

CREATE TABLE extub_rev.features_v1 AS
SELECT c.patientunitstayid, c.hospitalid,
       round(c.ext_offset / 60.0, 3) AS mv_duration_hours,
       f.last_fio2, v.spo2_mean, v.resp_rate_mean, v.sbp_mean, v.sbp_max,
       l.hemoglobin_min, l.platelets_max, l.pt_max, l.ptt_min, l.ptt_max, l.inr_max, l.fibrinogen_min,
       l.aniongap_min, l.aniongap_max, l.sodium_max, l.bicarbonate_min, l.bun_max, l.creatinine_min, l.potassium_min,
       l.po2_min, l.po2_max, l.pco2_max, l.ph_min, l.lactate_max,
       (m.cvd_icd OR m.cvd_ph)::int AS cerebrovascular_disease,
       (m.chf_icd OR m.chf_ph)::int AS congestive_heart_failure,
       (m.rrt_icu_pre OR m.dial_icd OR m.dial_ph)::int AS received_rrt,
       m.rrt_icu_pre::int AS rrt_icu_before_extubation,
       (m.dial_icd OR m.dial_ph)::int AS chronic_dialysis,
       c.reintubated_48h AS y_reint48, c.extubation_failure AS y_composite48, c.death_48h,
       (c.in_primary AND NOT (c.death_48h = 1 AND c.reintubated_48h = 0)) AS in_primary_reint,
       c.in_primary AS in_composite_sensitivity,
       'eicu features v1'::text AS definition
FROM coh c
LEFT JOIN f_fio2 f ON f.patientunitstayid = c.patientunitstayid
LEFT JOIN f_vit v ON v.patientunitstayid = c.patientunitstayid
LEFT JOIN f_lab l ON l.patientunitstayid = c.patientunitstayid
LEFT JOIN f_cm m ON m.patientunitstayid = c.patientunitstayid;

CREATE UNIQUE INDEX ON extub_rev.features_v1 (patientunitstayid);

-- Aggregate output: cohorts and outcomes

SELECT count(*) AS stays, count(*) FILTER (WHERE in_primary_reint) AS primary_stays,
       sum(y_reint48) FILTER (WHERE in_primary_reint) AS primary_events,
       count(DISTINCT hospitalid) FILTER (WHERE in_primary_reint) AS primary_hospitals,
       count(*) FILTER (WHERE in_composite_sensitivity) AS composite_stays,
       sum(y_composite48) FILTER (WHERE in_composite_sensitivity) AS composite_events
FROM extub_rev.features_v1;
