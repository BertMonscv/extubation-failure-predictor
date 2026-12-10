-- sql/eicu/02_base_tables.sql - eICU-CRD v2.0: base tables for the screening set.
-- vrows: times with a non-zero core ventilator parameter (set tidal volume, tidal volume per kg ideal body weight,
-- plateau pressure); cp_airway: care-plan airway entries; offvent: off-ventilator documentation - oxygen flow
-- (LPM O2 > 0), oxygen devices charted by nurses (non-invasive masks kept apart as o2_niv) and care-plan
-- 'Not intubated' entries. Expected on eICU-CRD v2.0: 96,728 / 34,121 / 248,287 rows.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

DROP TABLE IF EXISTS extub_rev.vrows, extub_rev.offvent, extub_rev.cp_airway;

CREATE TEMP TABLE rc_sel AS
SELECT r.patientunitstayid, r.respchartoffset AS t, r.respchartvaluelabel AS lab, trim(r.respchartvalue) AS val
FROM respiratorycharting r JOIN extub_rev.sids s ON s.patientunitstayid = r.patientunitstayid
WHERE r.respchartvaluelabel IN ('Tidal Volume (set)', 'TV/kg IBW', 'Plateau Pressure', 'LPM O2');

CREATE TABLE extub_rev.vrows AS
SELECT patientunitstayid, t FROM rc_sel
WHERE lab <> 'LPM O2' AND coalesce(val, '') <> '' AND NOT (val ~ '^0+(\.0+)?$')
GROUP BY patientunitstayid, t;

CREATE INDEX ON extub_rev.vrows (patientunitstayid, t);

CREATE TABLE extub_rev.cp_airway AS
SELECT c.patientunitstayid, c.cplitemoffset AS t, c.cplitemvalue AS v
FROM careplangeneral c JOIN extub_rev.sids s ON s.patientunitstayid = c.patientunitstayid
WHERE c.cplgroup = 'Airway';

CREATE INDEX ON extub_rev.cp_airway (patientunitstayid, t);

CREATE TABLE extub_rev.offvent AS
SELECT patientunitstayid, t, 'lpm_o2'::text AS src FROM rc_sel
WHERE lab = 'LPM O2'
  AND (CASE WHEN val ~ '^[0-9]+(\.[0-9]+)?$' THEN val::numeric ELSE 0 END) > 0
UNION ALL
SELECT n.patientunitstayid, n.nursingchartoffset,
       CASE WHEN lower(trim(n.nursingchartvalue)) ~ '(bipap|cpap)' THEN 'o2_niv' ELSE 'o2_device' END
FROM nursecharting n JOIN extub_rev.sids s ON s.patientunitstayid = n.patientunitstayid
WHERE (n.nursingchartcelltypevallabel ILIKE '%O2 Admin Device%' OR n.nursingchartcelltypevalname ILIKE '%O2 Admin Device%')
  AND lower(trim(n.nursingchartvalue)) ~ '(nasal|cannula|^nc$|^ra$|room air|venturi|non-rebreather|aerosol|hfnc|high flow|oxymizer|bipap|cpap|face mask|simple mask)'
UNION ALL
SELECT patientunitstayid, t, 'careplan' FROM extub_rev.cp_airway WHERE v ILIKE 'Not intubated%';

CREATE INDEX ON extub_rev.offvent (patientunitstayid, t);

ANALYZE extub_rev.vrows; ANALYZE extub_rev.offvent; ANALYZE extub_rev.cp_airway;

SELECT (SELECT count(*) FROM extub_rev.vrows) AS ventilator_rows, (SELECT count(*) FROM extub_rev.cp_airway) AS careplan_airway_rows,
       (SELECT count(*) FROM extub_rev.offvent) AS offvent_rows;
