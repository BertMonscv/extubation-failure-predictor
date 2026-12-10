-- sql/eicu/05_careplan_rule.sql - eICU-CRD v2.0: hospital care-plan rule and final extubation definition.
-- A hospital's care-plan entries are not used if >= 20% of its stays have a 'Not intubated' entry with ventilator
-- records within 60 min on both sides. Care-plan entries in the first ICU hour do not break episodes (cp1h, primary;
-- cp2h: first two hours). Writes extub_rev.eicu_cohort_final (cp1h).

\set ON_ERROR_STOP on
SET statement_timeout = 0;

\set first_win 720
\set gap_sbt 120
\set confirm_win 720
\set min_doc_share 0.10
\set cp_contra_share 0.2

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

CREATE TEMP TABLE mr AS SELECT patientunitstayid, t, is_core FROM extub_rev.mrows_v4 WHERE NOT niv_dropped;

CREATE INDEX ON mr (patientunitstayid, t);

CREATE TEMP TABLE cp_ni AS SELECT patientunitstayid, t FROM extub_rev.cp_airway WHERE v ILIKE 'Not intubated%';

CREATE INDEX ON cp_ni (patientunitstayid, t);

ANALYZE mr; ANALYZE cp_ni;

CREATE TEMP TABLE stay_contra AS
SELECT s.patientunitstayid, s.hospitalid,
       EXISTS (SELECT 1 FROM cp_ni c WHERE c.patientunitstayid = s.patientunitstayid AND c.t > 60
               AND EXISTS (SELECT 1 FROM mr m WHERE m.patientunitstayid = c.patientunitstayid AND m.t >= c.t - 60 AND m.t < c.t)
               AND EXISTS (SELECT 1 FROM mr m WHERE m.patientunitstayid = c.patientunitstayid AND m.t > c.t AND m.t <= c.t + 60)) AS contra
FROM extub_rev.sids s
WHERE EXISTS (SELECT 1 FROM mr m WHERE m.patientunitstayid = s.patientunitstayid AND m.is_core);

DROP TABLE IF EXISTS extub_rev.hosp_cp_v5;

CREATE TABLE extub_rev.hosp_cp_v5 AS
SELECT hospitalid, count(*) AS stays_with_core, round(avg(contra::int), 3) AS share_cp_contradicted,
       avg(contra::int) >= :cp_contra_share AS cp_unreliable
FROM stay_contra GROUP BY hospitalid;

DROP TABLE IF EXISTS extub_rev.ev_v5;

CREATE TABLE extub_rev.ev_v5 AS
SELECT e.patientunitstayid, e.t, e.src
FROM extub_rev.ev_v4 e
JOIN extub_rev.sids s ON s.patientunitstayid = e.patientunitstayid
LEFT JOIN extub_rev.hosp_cp_v5 h ON h.hospitalid = s.hospitalid
WHERE e.src <> 'careplan' OR NOT coalesce(h.cp_unreliable, false);

CREATE INDEX ON extub_rev.ev_v5 (patientunitstayid, t);

ANALYZE extub_rev.ev_v5;

CREATE TEMP TABLE vb5 AS
SELECT m.patientunitstayid, m.t, m.is_core, m.prev_t,
       CASE WHEN m.prev_t IS NULL THEN 1
            WHEN m.t - m.prev_t >= :gap_sbt AND EXISTS (
                 SELECT 1 FROM extub_rev.ev_v5 e WHERE e.patientunitstayid = m.patientunitstayid
                   AND e.t > m.prev_t AND e.t < m.t AND (e.src <> 'careplan' OR e.t > 60)) THEN 1
            ELSE 0 END AS new_1h,
       CASE WHEN m.prev_t IS NULL THEN 1
            WHEN m.t - m.prev_t >= :gap_sbt AND EXISTS (
                 SELECT 1 FROM extub_rev.ev_v5 e WHERE e.patientunitstayid = m.patientunitstayid
                   AND e.t > m.prev_t AND e.t < m.t AND (e.src <> 'careplan' OR e.t > 120)) THEN 1
            ELSE 0 END AS new_2h
FROM (SELECT patientunitstayid, t, is_core, lag(t) OVER (PARTITION BY patientunitstayid ORDER BY t) AS prev_t FROM mr) m;

DROP TABLE IF EXISTS extub_rev.eps_v5;

CREATE TABLE extub_rev.eps_v5 AS
SELECT variant, patientunitstayid, ep, min(t) AS ep_start, max(t) AS ep_end, count(*) AS n_rows, sum(is_core::int) AS n_core
FROM (SELECT 'cp1h'::text AS variant, patientunitstayid, t, is_core,
             sum(new_1h) OVER (PARTITION BY patientunitstayid ORDER BY t ROWS UNBOUNDED PRECEDING) AS ep FROM vb5
      UNION ALL
      SELECT 'cp2h', patientunitstayid, t, is_core,
             sum(new_2h) OVER (PARTITION BY patientunitstayid ORDER BY t ROWS UNBOUNDED PRECEDING) FROM vb5) x
GROUP BY variant, patientunitstayid, ep;

CREATE INDEX ON extub_rev.eps_v5 (variant, patientunitstayid, ep);

ANALYZE extub_rev.eps_v5;

CREATE TEMP TABLE ext5 AS
SELECT f.variant, f.patientunitstayid, f.ep_start AS vent_start, f.ep_end AS ext_offset, f.n_rows, f.n_core,
       (SELECT min(e.ep_start) FROM extub_rev.eps_v5 e WHERE e.variant = f.variant AND e.patientunitstayid = f.patientunitstayid
          AND e.ep > 1) AS next_any_start,
       (SELECT min(e.ep_start) FROM extub_rev.eps_v5 e WHERE e.variant = f.variant AND e.patientunitstayid = f.patientunitstayid
          AND e.ep > 1 AND e.n_core >= 1 AND e.n_rows >= 2) AS reint_start
FROM extub_rev.eps_v5 f WHERE f.ep = 1 AND f.ep_start <= :first_win AND f.n_core >= 1;

ALTER TABLE ext5 ADD COLUMN confirmed boolean;

UPDATE ext5 SET confirmed = EXISTS (
  SELECT 1 FROM extub_rev.ev_v5 o WHERE o.patientunitstayid = ext5.patientunitstayid
    AND o.t > ext5.ext_offset AND o.t <= ext5.ext_offset + :confirm_win
    AND o.t < coalesce(ext5.next_any_start, ext5.ext_offset + :confirm_win + 1));

DROP TABLE IF EXISTS extub_rev.eicu_vent_v5;

CREATE TABLE extub_rev.eicu_vent_v5 AS
SELECT e.variant, e.patientunitstayid, s.hospitalid,
       e.vent_start, e.ext_offset,
       round(e.ext_offset / 60.0, 2) AS ext_hours_from_admit,
       e.n_rows, e.n_core, e.confirmed, e.next_any_start,
       coalesce((SELECT min(c.t) FROM extub_rev.cp_airway c
                 WHERE c.patientunitstayid = e.patientunitstayid AND c.v ILIKE 'Intubated/trach%') <= e.ext_offset, false) AS trach_before_ext,
       e.reint_start AS reint_offset,
       (e.reint_start IS NOT NULL AND e.reint_start - e.ext_offset <= 2880)::int AS reintubated_48h,
       coalesce((p.unitdischargestatus = 'Expired' AND p.unitdischargeoffset - e.ext_offset BETWEEN 0 AND 2880)
             OR (p.hospitaldischargestatus = 'Expired' AND p.hospitaldischargeoffset - e.ext_offset BETWEEN 0 AND 2880), false)::int AS death_48h
FROM ext5 e
JOIN extub_rev.sids s ON s.patientunitstayid = e.patientunitstayid
LEFT JOIN patient p ON p.patientunitstayid = e.patientunitstayid;

ALTER TABLE extub_rev.eicu_vent_v5 ADD COLUMN extubation_failure int, ADD COLUMN t_ub int, ADD COLUMN doc_12h boolean,
  ADD COLUMN last_pp int, ADD COLUMN ext_offset_alt int, ADD COLUMN hosp_doc_share numeric, ADD COLUMN in_final boolean;

UPDATE extub_rev.eicu_vent_v5 v SET
  extubation_failure = GREATEST(v.reintubated_48h, v.death_48h),
  t_ub = (SELECT min(o.t) FROM extub_rev.ev_v5 o WHERE o.patientunitstayid = v.patientunitstayid AND o.t > v.ext_offset
            AND o.t <= v.ext_offset + :confirm_win AND o.t < coalesce(v.next_any_start, v.ext_offset + :confirm_win + 1)),
  doc_12h = EXISTS (SELECT 1 FROM extub_rev.ev_v5 o WHERE o.patientunitstayid = v.patientunitstayid
            AND o.t > v.ext_offset AND o.t <= v.ext_offset + :confirm_win
            AND (o.src <> 'careplan' OR o.t > CASE WHEN v.variant = 'cp1h' THEN 60 ELSE 120 END));

UPDATE extub_rev.eicu_vent_v5 v SET
  last_pp = (SELECT max(r.t) FROM extub_rev.rc_screened r WHERE r.patientunitstayid = v.patientunitstayid
             AND r.lab IN ('PEEP', 'Pressure Support') AND r.t > v.ext_offset AND r.t < v.t_ub);

UPDATE extub_rev.eicu_vent_v5 SET ext_offset_alt = greatest(ext_offset, coalesce(last_pp, ext_offset));

DROP TABLE IF EXISTS extub_rev.hosp_doc_v5;

CREATE TABLE extub_rev.hosp_doc_v5 AS
SELECT variant, hospitalid, count(*) AS n, round(avg(doc_12h::int), 3) AS doc_share, sum(extubation_failure) AS events
FROM extub_rev.eicu_vent_v5 WHERE confirmed AND NOT trach_before_ext
GROUP BY variant, hospitalid;

UPDATE extub_rev.eicu_vent_v5 v SET hosp_doc_share = h.doc_share
FROM extub_rev.hosp_doc_v5 h WHERE h.variant = v.variant AND h.hospitalid = v.hospitalid;

UPDATE extub_rev.eicu_vent_v5 SET in_final = confirmed AND NOT trach_before_ext AND coalesce(hosp_doc_share, 0) >= :min_doc_share;

ANALYZE extub_rev.eicu_vent_v5;

SELECT count(*) AS hospitals, count(*) FILTER (WHERE cp_unreliable) AS hospitals_careplan_not_used FROM extub_rev.hosp_cp_v5;

DROP TABLE IF EXISTS extub_rev.eicu_cohort_final;

CREATE TABLE extub_rev.eicu_cohort_final AS
SELECT f.patientunitstayid, f.hospitalid, f.vent_start, f.ext_offset, f.ext_offset_alt,
       f.reint_offset, f.reintubated_48h, f.death_48h, f.extubation_failure,
       c2.ext_offset AS ext_offset_cp2h, c2.extubation_failure AS extubation_failure_cp2h,
       p.ext_offset AS ext_offset_nocp, p.extubation_failure AS extubation_failure_nocp,
       'v5 cp1h'::text AS definition
FROM extub_rev.eicu_vent_v5 f
LEFT JOIN extub_rev.eicu_vent_v5 c2 ON c2.variant = 'cp2h' AND c2.in_final AND c2.patientunitstayid = f.patientunitstayid
LEFT JOIN extub_rev.eicu_vent_v4 p ON p.variant = 'primary' AND p.in_final AND p.patientunitstayid = f.patientunitstayid
WHERE f.variant = 'cp1h' AND f.in_final;

CREATE UNIQUE INDEX ON extub_rev.eicu_cohort_final (patientunitstayid);

SELECT count(*) AS n, count(DISTINCT hospitalid) AS hospitals, sum(extubation_failure) AS events,
       count(extubation_failure_cp2h) AS n_with_cp2h_label, count(extubation_failure_nocp) AS n_with_nocp_label
FROM extub_rev.eicu_cohort_final;
