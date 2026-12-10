-- sql/eicu/03_marker_label_episodes.sql - eICU-CRD v2.0: episodes from the core parameters alone, used only to select
-- the marker labels in script 04, on the confirmed extubations of the initial screening set (as when the definition
-- was developed; Additional file 4). Expected on eICU-CRD v2.0: 5086 stays.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

\set first_win 720
\set gap_sbt 120
\set confirm_win 720

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP VIEW ev_break AS SELECT patientunitstayid, t FROM extub_rev.offvent WHERE src IN ('lpm_o2', 'o2_device');

CREATE TEMP VIEW ev_conf  AS SELECT patientunitstayid, t FROM extub_rev.offvent WHERE src IN ('lpm_o2', 'o2_device', 'careplan');

CREATE TEMP TABLE vbreak AS
SELECT v.patientunitstayid, v.t, v.prev_t,
       CASE WHEN v.prev_t IS NULL THEN 1
            WHEN v.t - v.prev_t >= :gap_sbt AND EXISTS (
                 SELECT 1 FROM ev_break o
                 WHERE o.patientunitstayid = v.patientunitstayid AND o.t > v.prev_t AND o.t < v.t) THEN 1
            ELSE 0 END AS new_ep
FROM (SELECT patientunitstayid, t, lag(t) OVER (PARTITION BY patientunitstayid ORDER BY t) AS prev_t
      FROM extub_rev.vrows) v;

CREATE TEMP TABLE episodes AS
SELECT patientunitstayid, ep, min(t) AS ep_start, max(t) AS ep_end, count(*) AS n_rows
FROM (SELECT patientunitstayid, t,
             sum(new_ep) OVER (PARTITION BY patientunitstayid ORDER BY t ROWS UNBOUNDED PRECEDING) AS ep
      FROM vbreak) x
GROUP BY patientunitstayid, ep;

CREATE TEMP TABLE first_ep AS
SELECT DISTINCT ON (patientunitstayid) patientunitstayid, ep, ep_start, ep_end, n_rows
FROM episodes WHERE ep_start <= :first_win ORDER BY patientunitstayid, ep;

CREATE TEMP TABLE next_ep AS
SELECT DISTINCT ON (e.patientunitstayid) e.patientunitstayid, e.ep_start AS next_start
FROM episodes e JOIN first_ep f ON f.patientunitstayid = e.patientunitstayid
WHERE e.ep > f.ep ORDER BY e.patientunitstayid, e.ep;

CREATE TEMP TABLE ext AS
SELECT f.patientunitstayid, f.ep_start AS vent_start, f.ep_end AS ext_offset, f.n_rows, n.next_start,
       EXISTS (SELECT 1 FROM ev_conf o
               WHERE o.patientunitstayid = f.patientunitstayid
                 AND o.t > f.ep_end AND o.t <= f.ep_end + :confirm_win
                 AND o.t < coalesce(n.next_start, f.ep_end + :confirm_win + 1)) AS confirmed
FROM first_ep f LEFT JOIN next_ep n ON n.patientunitstayid = f.patientunitstayid;

DROP TABLE IF EXISTS extub_rev.eicu_vent_v2;

CREATE TABLE extub_rev.eicu_vent_v2 AS
SELECT e.patientunitstayid, s.hospitalid,
       e.vent_start, e.ext_offset,
       round(e.ext_offset / 60.0, 2) AS ext_hours_from_admit,
       round((e.ext_offset - e.vent_start) / 60.0, 2) AS charted_vent_hours,
       e.n_rows, e.confirmed,
       coalesce((SELECT min(c.t) FROM extub_rev.cp_airway c
                 WHERE c.patientunitstayid = e.patientunitstayid AND c.v ILIKE 'Intubated/trach%') <= e.ext_offset, false) AS trach_before_ext,
       e.next_start AS reint_offset,
       (e.next_start IS NOT NULL AND e.next_start - e.ext_offset <= 2880)::int AS reintubated_48h,
       coalesce((p.unitdischargestatus = 'Expired' AND p.unitdischargeoffset - e.ext_offset BETWEEN 0 AND 2880)
             OR (p.hospitaldischargestatus = 'Expired' AND p.hospitaldischargeoffset - e.ext_offset BETWEEN 0 AND 2880), false)::int AS death_48h
FROM ext e
JOIN extub_rev.sids s ON s.patientunitstayid = e.patientunitstayid
LEFT JOIN patient p ON p.patientunitstayid = e.patientunitstayid
WHERE s.initial;

ALTER TABLE extub_rev.eicu_vent_v2 ADD COLUMN extubation_failure int;

UPDATE extub_rev.eicu_vent_v2 SET extubation_failure = GREATEST(reintubated_48h, death_48h);

SELECT count(*) AS label_selection_stays FROM extub_rev.eicu_vent_v2 WHERE confirmed AND NOT trach_before_ext;
