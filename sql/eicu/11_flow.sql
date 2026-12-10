-- sql/eicu/11_flow.sql - eICU-CRD v2.0: participant flow (Fig. 1) and characteristics of included and excluded
-- cardiac-surgery stays (Additional file 4). Read-only; aggregate output only.
-- The primary group must equal the analysis cohort (expected on eICU-CRD v2.0: 4518 stays / 175 reintubations /
-- 54 hospitals).

\set ON_ERROR_STOP on
SET statement_timeout = 0;

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP TABLE csdx AS
SELECT p.patientunitstayid, p.uniquepid, p.hospitalid, p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber,
       p.apacheadmissiondx, p.unittype, p.gender, p.unitdischargestatus, p.hospitaldischargestatus, p.unitdischargeoffset,
       CASE WHEN p.age = '> 89' THEN 90 WHEN p.age ~ '^[0-9]+$' THEN p.age::int END AS age_num,
       (p.apacheadmissiondx ILIKE '%CABG%'
        OR p.apacheadmissiondx ILIKE '%valve replacement%' OR p.apacheadmissiondx ILIKE '%valve repair%'
        OR p.apacheadmissiondx ILIKE '%valve surgery%'
        OR p.apacheadmissiondx ILIKE '%thoracic aortic%'
        OR p.apacheadmissiondx ILIKE '%heart transplant%') AS cardiac_surgery,
       EXISTS (SELECT 1 FROM extub_rev.sids s WHERE s.patientunitstayid = p.patientunitstayid) AS screened
FROM patient p;

CREATE INDEX ON csdx (patientunitstayid);

ANALYZE csdx;

SELECT count(*) FILTER (WHERE screened) AS screened_stays,
       count(*) FILTER (WHERE cardiac_surgery) AS cs_stays_all_eicu,
       count(*) FILTER (WHERE cardiac_surgery AND screened) AS cs_stays_screened,
       count(*) FILTER (WHERE cardiac_surgery AND NOT screened) AS cs_stays_not_screened,
       count(*) FILTER (WHERE cardiac_surgery AND NOT screened AND age_num >= 18) AS cs_not_screened_adult,
       count(DISTINCT uniquepid) FILTER (WHERE cardiac_surgery AND NOT screened) AS cs_not_screened_patients
FROM csdx;

CREATE TEMP TABLE ns AS
SELECT patientunitstayid, uniquepid, apacheadmissiondx FROM csdx WHERE cardiac_surgery AND NOT screened;

SELECT count(*) AS not_screened_stays,
       count(*) FILTER (WHERE uniquepid IN (SELECT c.uniquepid FROM csdx c WHERE c.cardiac_surgery AND c.screened)) AS patient_has_screened_cs_stay,
       (SELECT count(DISTINCT r.patientunitstayid) FROM respiratorycharting r JOIN ns n ON n.patientunitstayid = r.patientunitstayid
        WHERE r.respchartvaluelabel IN ('Tidal Volume (set)', 'TV/kg IBW', 'Plateau Pressure')) AS with_ventilator_parameters
FROM ns;

SELECT apacheadmissiondx, count(*) AS n FROM ns GROUP BY 1 ORDER BY 2 DESC LIMIT 12;

CREATE TEMP TABLE first_cs AS
SELECT DISTINCT ON (uniquepid) patientunitstayid FROM csdx WHERE cardiac_surgery AND screened
ORDER BY uniquepid, hospitaldischargeyear, patienthealthsystemstayid, unitvisitnumber, patientunitstayid;

CREATE TEMP TABLE fl AS
SELECT c.*, v.trach_before_ext, v.confirmed, v.hosp_doc_share, v.in_final,
       k.obs60, k.comfort_pre, k.death_48h, k.reintubated_48h, k.in_primary_v7,
       CASE WHEN v.patientunitstayid IS NULL THEN '1 no invasive episode with core ventilator parameters starting within 12 h'
            WHEN v.trach_before_ext THEN '2 tracheostomy before extubation'
            WHEN NOT v.confirmed THEN '3 extubation not confirmed by off-ventilator evidence within 12 h'
            WHEN coalesce(v.hosp_doc_share, 0) < 0.10 THEN '4 hospital without decidable post-extubation documentation'
            WHEN NOT k.obs60 THEN '5 extubated < 60 min after ICU admission'
            WHEN k.comfort_pre THEN '6 comfort care at extubation'
            WHEN k.death_48h = 1 AND k.reintubated_48h = 0 THEN '7 death within 48 h without reintubation'
            ELSE '8 primary cohort' END AS grp
FROM csdx c
JOIN first_cs f ON f.patientunitstayid = c.patientunitstayid
LEFT JOIN extub_rev.eicu_vent_v5 v ON v.variant = 'cp1h' AND v.patientunitstayid = c.patientunitstayid
LEFT JOIN extub_rev.eicu_cohort_v7 k ON k.patientunitstayid = c.patientunitstayid;

SELECT count(*) FILTER (WHERE cardiac_surgery AND screened) AS cs_screened_stays,
       (SELECT count(*) FROM fl) AS first_cs_stays, (SELECT count(DISTINCT hospitalid) FROM fl) AS first_cs_hospitals
FROM csdx;

SELECT grp, count(*) AS stays, count(DISTINCT hospitalid) AS hospitals,
       sum(reintubated_48h) AS reint_48h, sum(death_48h) AS death_48h
FROM fl GROUP BY grp ORDER BY grp;

SELECT count(*) AS fl_primary, (SELECT count(*) FROM extub_rev.features_v3 WHERE in_primary_reint) AS features_primary,
       count(*) FILTER (WHERE in_primary_v7) AS v7_flag_agrees
FROM fl WHERE grp LIKE '8%';

SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'apachepatientresult') AS has_apr \gset
\if :has_apr
CREATE TEMP TABLE apr AS
SELECT patientunitstayid, max(apachescore) FILTER (WHERE apacheversion = 'IV' AND apachescore >= 0) AS apachescore
FROM apachepatientresult GROUP BY 1;
\else
CREATE TEMP TABLE apr (patientunitstayid int, apachescore int);
\endif
SELECT CASE WHEN grp LIKE '8%' THEN 'A included (primary cohort)'
            WHEN grp LIKE '1%' THEN 'B no qualifying invasive episode'
            WHEN grp LIKE '2%' OR grp LIKE '3%' THEN 'C tracheostomy or unconfirmed extubation'
            WHEN grp LIKE '4%' THEN 'D hospital without decidable documentation'
            ELSE 'E <60 min, comfort care, or death without reintubation' END AS group_,
       count(*) AS stays, count(DISTINCT f.hospitalid) AS hospitals,
       percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY age_num) AS age_q1_med_q3,
       round(100.0 * avg((gender = 'Female')::int), 1) AS female_pct,
       round(100.0 * avg((apacheadmissiondx ILIKE '%CABG%')::int), 1) AS cabg_pct,
       round(100.0 * avg((apacheadmissiondx ILIKE '%valve%')::int), 1) AS valve_pct,
       round(100.0 * avg((apacheadmissiondx ILIKE '%thoracic aortic%')::int), 1) AS thoracic_aortic_pct,
       round(100.0 * avg((apacheadmissiondx ILIKE '%heart transplant%')::int), 1) AS transplant_pct,
       round(100.0 * avg((unittype IN ('CSICU', 'CTICU', 'CCU-CTICU', 'Cardiac ICU'))::int), 1) AS cardiac_icu_pct,
       ARRAY[round(percentile_cont(0.25) WITHIN GROUP (ORDER BY unitdischargeoffset / 1440.0)::numeric, 1),
             round(percentile_cont(0.5) WITHIN GROUP (ORDER BY unitdischargeoffset / 1440.0)::numeric, 1),
             round(percentile_cont(0.75) WITHIN GROUP (ORDER BY unitdischargeoffset / 1440.0)::numeric, 1)] AS icu_los_days_q1_med_q3,
       round(100.0 * avg((unitdischargestatus = 'Expired')::int), 1) AS icu_death_pct,
       round(100.0 * avg((hospitaldischargestatus = 'Expired')::int), 1) AS hospital_death_pct,
       percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY a.apachescore) AS apache_iv_q1_med_q3,
       round(100.0 * avg((a.apachescore IS NULL)::int), 1) AS apache_missing_pct
FROM fl f LEFT JOIN apr a ON a.patientunitstayid = f.patientunitstayid
GROUP BY 1 ORDER BY 1;
