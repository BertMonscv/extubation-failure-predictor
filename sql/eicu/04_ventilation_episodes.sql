-- sql/eicu/04_ventilation_episodes.sql - eICU-CRD v2.0: invasive episodes, extubation and reintubation.
-- Hospital rule: oxygen flow (LPM O2) is not used as off-ventilator documentation in hospitals where >= 20% of stays
-- chart it at the same time as a core ventilator parameter. Marker labels: charted in >= 5% of stays while ventilated
-- before extubation and, in the 12 h after the first off-ventilator documentation, at <= 5% of that frequency (core:
-- <= 1%). Episodes are built from the marker labels (extension labels after a non-invasive mask are dropped);
-- reintubation is a later episode with >= 1 core label and >= 2 records within 48 h. Hospitals in which < 10% of
-- extubations have off-ventilator documentation within 12 h are excluded. Two variants: primary and careplan_breaks.

\set ON_ERROR_STOP on
SET statement_timeout = 0;

\set first_win 720
\set gap_sbt 120
\set confirm_win 720
\set lpm_vent_share 0.2
\set min_doc_share 0.10

SELECT table_schema AS rcs FROM information_schema.tables
WHERE table_name = 'respiratorycharting' LIMIT 1 \gset

SET search_path TO :"rcs", public;

DROP TABLE IF EXISTS extub_rev.rc_screened;

CREATE TABLE extub_rev.rc_screened AS
SELECT r.patientunitstayid, r.respchartoffset AS t, r.respchartvaluelabel AS lab, trim(r.respchartvalue) AS val
FROM respiratorycharting r JOIN extub_rev.sids s ON s.patientunitstayid = r.patientunitstayid
WHERE coalesce(trim(r.respchartvalue), '') <> '';

CREATE INDEX ON extub_rev.rc_screened (patientunitstayid, t);

ANALYZE extub_rev.rc_screened;

DROP TABLE IF EXISTS extub_rev.hosp_lpm_v4;

CREATE TABLE extub_rev.hosp_lpm_v4 AS
SELECT s.hospitalid, count(*) AS stays_with_core, sum(x.lpm_at_core::int) AS stays_lpm_at_core,
       round(avg(x.lpm_at_core::int), 3) AS share_lpm_at_core,
       avg(x.lpm_at_core::int) >= :lpm_vent_share AS lpm_unreliable
FROM (SELECT v.patientunitstayid,
             bool_or(EXISTS (SELECT 1 FROM extub_rev.rc_screened r WHERE r.patientunitstayid = v.patientunitstayid
                             AND r.t = v.t AND r.lab = 'LPM O2')) AS lpm_at_core
      FROM extub_rev.vrows v GROUP BY v.patientunitstayid) x
JOIN extub_rev.sids s ON s.patientunitstayid = x.patientunitstayid
GROUP BY s.hospitalid;

DROP TABLE IF EXISTS extub_rev.ev_v4;

CREATE TABLE extub_rev.ev_v4 AS
SELECT o.patientunitstayid, o.t, o.src
FROM extub_rev.offvent o
JOIN extub_rev.sids s ON s.patientunitstayid = o.patientunitstayid
LEFT JOIN extub_rev.hosp_lpm_v4 h ON h.hospitalid = s.hospitalid
WHERE o.src IN ('o2_device', 'careplan') OR (o.src = 'lpm_o2' AND NOT coalesce(h.lpm_unreliable, false));

CREATE INDEX ON extub_rev.ev_v4 (patientunitstayid, t);

ANALYZE extub_rev.ev_v4;

CREATE TEMP TABLE w2c AS
SELECT v.patientunitstayid, v.vent_start, v.ext_offset, v.reint_offset,
       (SELECT min(o.t) FROM extub_rev.ev_v4 o WHERE o.patientunitstayid = v.patientunitstayid AND o.t > v.ext_offset
          AND o.t <= v.ext_offset + :confirm_win
          AND o.t < coalesce(v.reint_offset, v.ext_offset + :confirm_win + 1)) AS t_ub
FROM extub_rev.eicu_vent_v2 v WHERE v.confirmed AND NOT v.trach_before_ext;

CREATE TEMP TABLE lab_stats AS
SELECT r.lab,
       count(DISTINCT r.patientunitstayid) FILTER (WHERE r.t >= w.vent_start AND r.t <= w.ext_offset) AS n_w1,
       count(DISTINCT r.patientunitstayid) FILTER (WHERE r.t >= w.t_ub
             AND r.t < least(w.t_ub + 720, coalesce(w.reint_offset, w.t_ub + 720))) AS n_w3
FROM extub_rev.rc_screened r JOIN w2c w ON w.patientunitstayid = r.patientunitstayid
GROUP BY r.lab;

DROP TABLE IF EXISTS extub_rev.lab_sel_v4;

CREATE TABLE extub_rev.lab_sel_v4 AS
SELECT lab, n_w1, n_w3, CASE WHEN n_w3 <= 0.01 * n_w1 THEN 'core' ELSE 'extension' END AS tier
FROM lab_stats
WHERE lab <> 'LPM O2' AND n_w1 >= 0.05 * (SELECT count(*) FROM w2c) AND n_w3 <= 0.05 * n_w1;

DROP TABLE IF EXISTS extub_rev.mrows_v4;

CREATE TABLE extub_rev.mrows_v4 AS
SELECT r.patientunitstayid, r.t, bool_or(l.tier = 'core') AS is_core, false AS niv_dropped
FROM extub_rev.rc_screened r JOIN extub_rev.lab_sel_v4 l ON l.lab = r.lab
WHERE NOT (r.val ~ '^0+(\.0+)?$')
GROUP BY r.patientunitstayid, r.t;

CREATE INDEX ON extub_rev.mrows_v4 (patientunitstayid, t);

UPDATE extub_rev.mrows_v4 m SET niv_dropped = true
WHERE NOT m.is_core AND EXISTS (
  SELECT 1 FROM extub_rev.offvent n
  WHERE n.patientunitstayid = m.patientunitstayid AND n.src = 'o2_niv' AND n.t <= m.t AND n.t >= m.t - 720
    AND NOT EXISTS (SELECT 1 FROM extub_rev.mrows_v4 c
                    WHERE c.patientunitstayid = m.patientunitstayid AND c.is_core AND c.t >= n.t AND c.t <= m.t));

ANALYZE extub_rev.mrows_v4;

CREATE TEMP TABLE vb AS
SELECT m.patientunitstayid, m.t, m.is_core, m.prev_t,
       CASE WHEN m.prev_t IS NULL THEN 1
            WHEN m.t - m.prev_t >= :gap_sbt AND EXISTS (
                 SELECT 1 FROM extub_rev.ev_v4 e WHERE e.patientunitstayid = m.patientunitstayid
                   AND e.src IN ('lpm_o2', 'o2_device') AND e.t > m.prev_t AND e.t < m.t) THEN 1
            ELSE 0 END AS new_p,
       CASE WHEN m.prev_t IS NULL THEN 1
            WHEN m.t - m.prev_t >= :gap_sbt AND EXISTS (
                 SELECT 1 FROM extub_rev.ev_v4 e WHERE e.patientunitstayid = m.patientunitstayid
                   AND e.t > m.prev_t AND e.t < m.t) THEN 1
            ELSE 0 END AS new_s
FROM (SELECT patientunitstayid, t, is_core, lag(t) OVER (PARTITION BY patientunitstayid ORDER BY t) AS prev_t
      FROM extub_rev.mrows_v4 WHERE NOT niv_dropped) m;

DROP TABLE IF EXISTS extub_rev.eps_v4;

CREATE TABLE extub_rev.eps_v4 AS
SELECT variant, patientunitstayid, ep, min(t) AS ep_start, max(t) AS ep_end, count(*) AS n_rows, sum(is_core::int) AS n_core
FROM (SELECT 'primary'::text AS variant, patientunitstayid, t, is_core,
             sum(new_p) OVER (PARTITION BY patientunitstayid ORDER BY t ROWS UNBOUNDED PRECEDING) AS ep FROM vb
      UNION ALL
      SELECT 'careplan_breaks', patientunitstayid, t, is_core,
             sum(new_s) OVER (PARTITION BY patientunitstayid ORDER BY t ROWS UNBOUNDED PRECEDING) FROM vb) x
GROUP BY variant, patientunitstayid, ep;

CREATE INDEX ON extub_rev.eps_v4 (variant, patientunitstayid, ep);

ANALYZE extub_rev.eps_v4;

CREATE TEMP TABLE ext4 AS
SELECT f.variant, f.patientunitstayid, f.ep_start AS vent_start, f.ep_end AS ext_offset, f.n_rows, f.n_core,
       (SELECT min(e.ep_start) FROM extub_rev.eps_v4 e WHERE e.variant = f.variant AND e.patientunitstayid = f.patientunitstayid
          AND e.ep > 1) AS next_any_start,
       (SELECT min(e.ep_start) FROM extub_rev.eps_v4 e WHERE e.variant = f.variant AND e.patientunitstayid = f.patientunitstayid
          AND e.ep > 1 AND e.n_core >= 1 AND e.n_rows >= 2) AS reint_start
FROM extub_rev.eps_v4 f WHERE f.ep = 1 AND f.ep_start <= :first_win AND f.n_core >= 1;

ALTER TABLE ext4 ADD COLUMN confirmed boolean;

UPDATE ext4 SET confirmed = EXISTS (
  SELECT 1 FROM extub_rev.ev_v4 o WHERE o.patientunitstayid = ext4.patientunitstayid
    AND o.t > ext4.ext_offset AND o.t <= ext4.ext_offset + :confirm_win
    AND o.t < coalesce(ext4.next_any_start, ext4.ext_offset + :confirm_win + 1));

DROP TABLE IF EXISTS extub_rev.eicu_vent_v4;

CREATE TABLE extub_rev.eicu_vent_v4 AS
SELECT e.variant, e.patientunitstayid, s.hospitalid,
       e.vent_start, e.ext_offset,
       round(e.ext_offset / 60.0, 2) AS ext_hours_from_admit,
       round((e.ext_offset - e.vent_start) / 60.0, 2) AS charted_vent_hours,
       e.n_rows, e.n_core, e.confirmed, e.next_any_start,
       coalesce((SELECT min(c.t) FROM extub_rev.cp_airway c
                 WHERE c.patientunitstayid = e.patientunitstayid AND c.v ILIKE 'Intubated/trach%') <= e.ext_offset, false) AS trach_before_ext,
       e.reint_start AS reint_offset,
       (e.reint_start IS NOT NULL AND e.reint_start - e.ext_offset <= 2880)::int AS reintubated_48h,
       coalesce((p.unitdischargestatus = 'Expired' AND p.unitdischargeoffset - e.ext_offset BETWEEN 0 AND 2880)
             OR (p.hospitaldischargestatus = 'Expired' AND p.hospitaldischargeoffset - e.ext_offset BETWEEN 0 AND 2880), false)::int AS death_48h
FROM ext4 e
JOIN extub_rev.sids s ON s.patientunitstayid = e.patientunitstayid
LEFT JOIN patient p ON p.patientunitstayid = e.patientunitstayid;

ALTER TABLE extub_rev.eicu_vent_v4 ADD COLUMN extubation_failure int, ADD COLUMN t_ub int, ADD COLUMN doc_12h boolean,
  ADD COLUMN last_pp int, ADD COLUMN ext_offset_alt int, ADD COLUMN hosp_doc_share numeric, ADD COLUMN in_final boolean;

UPDATE extub_rev.eicu_vent_v4 v SET
  extubation_failure = GREATEST(v.reintubated_48h, v.death_48h),
  t_ub = (SELECT min(o.t) FROM extub_rev.ev_v4 o WHERE o.patientunitstayid = v.patientunitstayid AND o.t > v.ext_offset
            AND o.t <= v.ext_offset + :confirm_win AND o.t < coalesce(v.next_any_start, v.ext_offset + :confirm_win + 1)),
  doc_12h = EXISTS (SELECT 1 FROM extub_rev.ev_v4 o WHERE o.patientunitstayid = v.patientunitstayid
            AND o.t > v.ext_offset AND o.t <= v.ext_offset + :confirm_win
            AND (o.src IN ('lpm_o2', 'o2_device') OR v.variant = 'careplan_breaks'));

UPDATE extub_rev.eicu_vent_v4 v SET
  last_pp = (SELECT max(r.t) FROM extub_rev.rc_screened r WHERE r.patientunitstayid = v.patientunitstayid
             AND r.lab IN ('PEEP', 'Pressure Support') AND r.t > v.ext_offset AND r.t < v.t_ub);

UPDATE extub_rev.eicu_vent_v4 SET ext_offset_alt = greatest(ext_offset, coalesce(last_pp, ext_offset));

DROP TABLE IF EXISTS extub_rev.hosp_doc_v4;

CREATE TABLE extub_rev.hosp_doc_v4 AS
SELECT variant, hospitalid, count(*) AS n, round(avg(doc_12h::int), 3) AS doc_share, sum(extubation_failure) AS events
FROM extub_rev.eicu_vent_v4 WHERE confirmed AND NOT trach_before_ext
GROUP BY variant, hospitalid;

UPDATE extub_rev.eicu_vent_v4 v SET hosp_doc_share = h.doc_share
FROM extub_rev.hosp_doc_v4 h WHERE h.variant = v.variant AND h.hospitalid = v.hospitalid;

UPDATE extub_rev.eicu_vent_v4 SET in_final = confirmed AND NOT trach_before_ext AND coalesce(hosp_doc_share, 0) >= :min_doc_share;

ANALYZE extub_rev.eicu_vent_v4;

SELECT tier, count(*) AS labels, string_agg(lab, ', ' ORDER BY lab) AS marker_labels FROM extub_rev.lab_sel_v4 GROUP BY tier ORDER BY tier;
SELECT count(*) AS hospitals, count(*) FILTER (WHERE lpm_unreliable) AS hospitals_oxygen_flow_not_used FROM extub_rev.hosp_lpm_v4;
