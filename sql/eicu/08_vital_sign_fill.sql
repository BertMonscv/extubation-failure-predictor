-- sql/eicu/08_vital_sign_fill.sql - eICU-CRD v2.0: respiratory rate and SpO2 from nurse charting (respiratory rate also
-- from the ventilator's total rate) when the monitor data are missing, as in MIMIC-IV. Writes extub_rev.features_v2.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP TABLE coh AS
SELECT f.patientunitstayid, c.ext_offset, f.in_primary_reint, f.resp_rate_mean, f.spo2_mean
FROM extub_rev.features_v1 f JOIN extub_rev.eicu_cohort_v6 c ON c.patientunitstayid = f.patientunitstayid;

CREATE UNIQUE INDEX ON coh (patientunitstayid);

ANALYZE coh;

CREATE TEMP TABLE nc AS
SELECT n.patientunitstayid, floor(n.nursingchartoffset / 60.0) AS b, n.nursingchartcelltypevallabel AS lab,
       CASE WHEN btrim(n.nursingchartvalue) ~ '^[0-9]+(\.[0-9]+)?$' THEN btrim(n.nursingchartvalue)::numeric END AS x
FROM nursecharting n JOIN coh c ON c.patientunitstayid = n.patientunitstayid
WHERE n.nursingchartcelltypevallabel IN ('Respiratory Rate', 'O2 Saturation')
  AND n.nursingchartoffset >= 0 AND n.nursingchartoffset <= c.ext_offset
  AND (c.resp_rate_mean IS NULL OR c.spo2_mean IS NULL);

CREATE TEMP TABLE rr_src AS
SELECT patientunitstayid, b, 'nurse'::text AS src, avg(x) AS v FROM nc
WHERE lab = 'Respiratory Rate' AND x > 0 AND x <= 80 GROUP BY 1, 2
UNION ALL
SELECT r.patientunitstayid, floor(r.t / 60.0), 'vent_total',
       avg(CASE WHEN r.val ~ '^[0-9]+(\.[0-9]+)?$' THEN r.val::numeric END)
FROM extub_rev.rc_screened r JOIN coh c ON c.patientunitstayid = r.patientunitstayid
WHERE r.lab = 'Total RR' AND r.t >= 0 AND r.t <= c.ext_offset AND c.resp_rate_mean IS NULL
GROUP BY 1, 2;

CREATE TEMP TABLE rr_fill AS
SELECT patientunitstayid, avg(v_h) AS rr_fill
FROM (SELECT patientunitstayid, b, avg(v) AS v_h FROM rr_src WHERE v > 0 AND v <= 80 GROUP BY 1, 2) h
GROUP BY patientunitstayid;

CREATE TEMP TABLE spo2_fill AS
SELECT patientunitstayid, avg(v_h) AS spo2_fill
FROM (SELECT patientunitstayid, b, avg(x) AS v_h FROM nc WHERE lab = 'O2 Saturation' AND x BETWEEN 50 AND 100 GROUP BY 1, 2) h
GROUP BY patientunitstayid;

DROP TABLE IF EXISTS extub_rev.features_v2;

CREATE TABLE extub_rev.features_v2 AS SELECT * FROM extub_rev.features_v1;

UPDATE extub_rev.features_v2 f SET resp_rate_mean = r.rr_fill
FROM rr_fill r WHERE r.patientunitstayid = f.patientunitstayid AND f.resp_rate_mean IS NULL;

UPDATE extub_rev.features_v2 f SET spo2_mean = s.spo2_fill
FROM spo2_fill s WHERE s.patientunitstayid = f.patientunitstayid AND f.spo2_mean IS NULL;

UPDATE extub_rev.features_v2 SET definition = 'eicu features v2';

CREATE UNIQUE INDEX ON extub_rev.features_v2 (patientunitstayid);
