-- sql/eicu/01_screening_set.sql - eICU-CRD v2.0: the screening set on which the extubation rules are estimated.
-- It is the union of (a) the initial screening set: adult stays that are the first unit visit of their hospital
-- stay, with a cardiac admission identified from the APACHE admission diagnosis, the diagnosis table (text or ICD-9
-- code) or admission to a cardiac ICU from the operating or recovery room - it includes admissions for reasons other
-- than cardiac surgery; and (b) every adult stay with a cardiac-surgery APACHE admission diagnosis (CABG, valve
-- surgery, thoracic aortic surgery, heart transplantation), whatever the unit visit (Additional file 4).
-- The marker labels are selected on the confirmed extubations of set (a) (scripts 03 and 04); the hospital-level
-- rules use the whole screening set. Writes extub_rev.sids; ages above 89 years are coded '> 89'.
-- Expected on eICU-CRD v2.0: 18,090 stays, 16,866 in the initial set and 1,224 added.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE SCHEMA IF NOT EXISTS extub_rev;

CREATE TEMP TABLE screen_cardiac AS
SELECT patientunitstayid FROM patient
WHERE LOWER(apacheadmissiondx) LIKE '%cabg%'
   OR LOWER(apacheadmissiondx) LIKE '%valve%replacement%'
   OR LOWER(apacheadmissiondx) LIKE '%valve%repair%'
   OR LOWER(apacheadmissiondx) LIKE '%cardiac surgery%'
   OR LOWER(apacheadmissiondx) LIKE '%coronary artery bypass%'
   OR LOWER(apacheadmissiondx) LIKE '%aortic%surgery%'
   OR LOWER(apacheadmissiondx) LIKE '%aortic%repair%'
   OR LOWER(apacheadmissiondx) LIKE '%aortic%replacement%'
   OR LOWER(apacheadmissiondx) LIKE '%heart transplant%'
   OR LOWER(apacheadmissiondx) LIKE '%mitral%'
   OR LOWER(apacheadmissiondx) LIKE '%tricuspid%'
   OR LOWER(apacheadmissiondx) LIKE '%pulmonic%valve%'
UNION
SELECT patientunitstayid FROM diagnosis
WHERE LOWER(diagnosisstring) LIKE '%coronary artery bypass%'
   OR LOWER(diagnosisstring) LIKE '%cabg%'
   OR LOWER(diagnosisstring) LIKE '%valve%replacement%'
   OR LOWER(diagnosisstring) LIKE '%valve%repair%'
   OR LOWER(diagnosisstring) LIKE '%valvuloplasty%'
   OR LOWER(diagnosisstring) LIKE '%aortic%aneurysm%repair%'
   OR LOWER(diagnosisstring) LIKE '%aortic%dissection%repair%'
   OR LOWER(diagnosisstring) LIKE '%heart transplant%'
   OR (LOWER(diagnosisstring) LIKE '%cardiovascular%'
       AND LOWER(diagnosisstring) LIKE '%surgery%'
       AND LOWER(diagnosisstring) LIKE '%post%')
UNION
SELECT patientunitstayid FROM diagnosis
WHERE icd9code IS NOT NULL
  AND (icd9code LIKE '361%' OR icd9code LIKE '362%'
       OR icd9code LIKE '351%' OR icd9code LIKE '352%'
       OR icd9code LIKE '353%' OR icd9code LIKE '354%'
       OR icd9code LIKE '355%'
       OR icd9code LIKE '381%' OR icd9code LIKE '385%'
       OR icd9code = '37.51')
UNION
SELECT patientunitstayid FROM patient
WHERE unittype = 'Cardiac ICU'
  AND (LOWER(unitadmitsource) LIKE '%operating%'
       OR LOWER(unitadmitsource) LIKE '%recovery%'
       OR LOWER(unitadmitsource) LIKE '%pacu%'
       OR LOWER(unitadmitsource) LIKE '%or%'
       OR LOWER(apacheadmissiondx) LIKE '%post%op%'
       OR LOWER(apacheadmissiondx) LIKE '%surg%');

CREATE TEMP TABLE scr AS
SELECT p.patientunitstayid, p.hospitalid,
       CASE WHEN p.age = '> 89' THEN 90 WHEN p.age ~ '^[0-9]+$' THEN p.age::int END AS age_num,
       (p.patientunitstayid IN (SELECT patientunitstayid FROM screen_cardiac) AND p.unitvisitnumber = 1) AS cardiac_first_visit,
       (p.apacheadmissiondx ILIKE '%CABG%'
        OR p.apacheadmissiondx ILIKE '%valve replacement%' OR p.apacheadmissiondx ILIKE '%valve repair%'
        OR p.apacheadmissiondx ILIKE '%valve surgery%'
        OR p.apacheadmissiondx ILIKE '%thoracic aortic%'
        OR p.apacheadmissiondx ILIKE '%heart transplant%') AS cardiac_surgery_dx
FROM patient p;

DROP TABLE IF EXISTS extub_rev.sids;
CREATE TABLE extub_rev.sids AS
SELECT patientunitstayid, hospitalid, cardiac_first_visit AS initial
FROM scr
WHERE age_num >= 18 AND (cardiac_first_visit OR cardiac_surgery_dx);
CREATE INDEX ON extub_rev.sids (patientunitstayid);
ANALYZE extub_rev.sids;

SELECT count(*) AS screened_stays, count(*) FILTER (WHERE initial) AS initial_set,
       count(*) FILTER (WHERE NOT initial) AS added_cardiac_surgery_stays, count(DISTINCT hospitalid) AS hospitals
FROM extub_rev.sids;
