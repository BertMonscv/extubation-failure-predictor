# SQL: cohorts, outcomes and predictors

These scripts build the two analysis cohorts and their predictors from MIMIC-IV v3.1 and eICU-CRD v2.0. They write four CSV files, the only input of the Python analysis. Cohort construction is described in Additional file 4 of the article, and the predictors in Additional file 2.

## Running

Run the scripts with `psql`, in numerical order, from the folder that should receive the CSV files. Each script runs in its own session.

```bash
for f in ../sql/mimic/*.sql; do psql -X -v ON_ERROR_STOP=1 -d mimiciv -f "$f" || break; done
for f in ../sql/eicu/*.sql;  do psql -X -v ON_ERROR_STOP=1 -d eicu    -f "$f" || break; done
```

The database setup each set of scripts expects:
- **MIMIC-IV scripts** use the schemas of the MIMIC Code Repository (`mimiciv_hosp`, `mimiciv_icu` and the derived concepts in `mimiciv_derived`). They write their tables to schema `mimic_rev`.
- **eICU-CRD scripts** find the schema that holds the eICU tables and write their tables to schema `extub_rev`.

Every script disables the statement timeout for its own session, because some steps scan large tables (`chartevents`, `labevents`, `nursecharting`). Each script prints only aggregate counts. The exported CSV files are row-level: keep them on your own machine.

Table names keep the version numbers of the development history (for example `eicu_vent_v5`, `features_v3`); the scripts contain the final definitions only.

## MIMIC-IV v3.1

| Script | Content | Output |
|---|---|---|
| `01_cohort.sql` | Cardiac-surgery ICU stays and invasive episodes; extubation and its confirmation; marker parameters; reintubation | `mimic_rev.cohort_v2` |
| `02_treatment_limits.sql` | Comfort care and the minimum ICU time before extubation; flags for the primary cohort | `mimic_rev.cohort_v3` |
| `03_predictors.sql` | The 28 predictors | `mimic_rev.features_v1` |
| `04_serum_electrolytes.sql` | Serum sodium, potassium and anion gap recomputed from `labevents` | `mimic_rev.features_v2` |
| `05_whole_blood_electrolytes.sql` | Whole-blood sodium and potassium where no serum value exists | `mimic_features_v3.csv` |
| `06_descriptors.sql` | Age, sex, race, surgery type, care unit | `mimic_demo_v1.csv` |

Expected counts:
- Participant flow: 9341 stays after cardiac surgery, 9267 first stays of adults, 7566 with invasive ventilation, of which 7508 began within 12 h of admission; 23 excluded for tracheostomy and 664 for unconfirmed extubation.
- Cohorts: 6821 stays in the composite cohort and 6818 stays with 155 reintubations in the primary cohort.

## eICU-CRD v2.0

| Script | Content | Output |
|---|---|---|
| `01_screening_set.sql` | Screening set on which the extubation rules are estimated | `extub_rev.sids` |
| `02_base_tables.sql` | Ventilator rows, care-plan airway entries, off-ventilator documentation | `vrows`, `cp_airway`, `offvent` |
| `03_marker_label_episodes.sql` | Episodes used to select the marker labels | `eicu_vent_v2` |
| `04_ventilation_episodes.sql` | Hospital oxygen-flow rule, marker labels, episodes, extubation, reintubation, hospital documentation rule | `lab_sel_v4`, `eicu_vent_v4` |
| `05_careplan_rule.sql` | Hospital care-plan rule; final extubation definition | `eicu_cohort_final` |
| `06_cohort_rules.sql` | Minimum ICU time before extubation, comfort care | `eicu_cohort_v6` |
| `07_predictors.sql` | The 28 predictors | `features_v1` |
| `08_vital_sign_fill.sql` | Respiratory rate and SpO2 from nurse charting when monitor data are missing | `features_v2` |
| `09_cardiac_surgery_cohort.sql` | Cardiac-surgery admission diagnoses, first such stay per patient, flags for the primary cohort | `eicu_features_v3.csv` |
| `10_descriptors.sql` | Age, sex, race, admission diagnosis, unit, hospital characteristics | `eicu_demo_v1.csv` |
| `11_flow.sql` | Participant flow (Fig. 1) and characteristics of excluded stays | aggregate output only |

The screening set has two parts:
- **(a) Initial screening set.** First unit visits of adults with a cardiac admission, identified from any of three sources: the APACHE admission diagnosis, the diagnosis table, or admission to a cardiac ICU from the operating or recovery room. This set includes admissions for reasons other than cardiac surgery.
- **(b) Added stays.** Every adult stay with a cardiac-surgery APACHE admission diagnosis.

The marker labels are selected on the confirmed extubations of set (a). The hospital-level rules use the whole screening set.

Expected counts:
- Screening set: 18,090 stays (16,866 initial, 1224 added).
- Label selection: 5086 stays.
- Base tables: 96,728 ventilator rows, 34,121 care-plan airway entries and 248,287 rows of off-ventilator documentation.
- Primary cohort: 4518 stays from 54 hospitals, with 175 reintubations.

## Checking a reproduction

The four CSV files used in the article had these MD5 checksums. Run on MIMIC-IV v3.1 and eICU-CRD v2.0, these scripts reproduce all four exactly:

| File | MD5 |
|---|---|
| `mimic_features_v3.csv` | `02abec820bd68522f8a84785635881a1` |
| `mimic_demo_v1.csv` | `f7540127add254d24133ba06e0df2d0a` |
| `eicu_features_v3.csv` | `02c61575b7c98b0862ccf8449917d546` |
| `eicu_demo_v1.csv` | `f58f4d271a8531832e854a25135dd536` |
