# Extubation-failure predictor (cardiac surgery)

SQL extraction scripts, analysis and simulation code, and aggregate outputs for the article

> **External validation of an extubation-failure model after cardiac surgery: are its SHAP feature-importance explanations reproducible across databases?**
> Li Z, Wang C, Yu M, Shi R, Kong J, Feng H, Zhao M, Dai Y, Zhou J, Tang Y, Li M, Wu Y. Manuscript under review.

- Code archive (all versions): https://doi.org/10.5281/zenodo.20965771
- Interactive application: https://extubation-failure-predictor-zbni7gfjubbsejmyo5ruki.streamlit.app

**Version 2.0.0** accompanies the revised manuscript. Version 1.0.0 (June 2026) accompanied the first submission and is superseded: its cohorts, primary outcome and results differ from those reported here.

## The study

The model predicts **reintubation within 48 hours of the first extubation** in adults extubated in the ICU after coronary artery bypass grafting (CABG), valve surgery, thoracic aortic surgery or heart transplantation. It uses 28 predictors recorded before extubation: ventilation, arterial blood gas, haematology and coagulation, chemistry, vital signs, comorbidity and renal support (Additional file 2 of the article). It is an XGBoost model with fixed hyperparameters (120 trees, maximum depth 3, learning rate 0.05), trained at the native outcome prevalence without resampling; missing values are imputed with the training median. It was developed in MIMIC-IV v3.1 and applied unchanged to eICU-CRD v2.0.

| | MIMIC-IV v3.1 (development) | eICU-CRD v2.0 (external validation) |
|---|---|---|
| ICU stays | 6818 | 4518 (54 hospitals) |
| Reintubations within 48 h | 155 (2.3%) | 175 (3.9%) |
| AUROC (95% CI) | 0.787 (0.747–0.823)\* | 0.654 (0.610–0.700) |
| Calibration intercept; slope | −0.07; 0.95\* | 0.44; 0.70 |
| Logistic regression, AUROC | 0.796\* | 0.668 |

\* Pooled out-of-fold predictions from stratified 5-fold cross-validation.

The second question is whether the model's explanation transfers between the databases. Agreement of the mean |SHAP| importance rankings was measured for the fitted model scored on both databases (C1), and between the fitted model and an independently trained eICU-CRD model on the same eICU-CRD data (C2). Both were judged against permutation chance floors, a structural ceiling and reliability ceilings, with three metrics: Spearman correlation, rank-biased overlap (RBO) and the top-5 Jaccard index.

| | Spearman (95% CI) | RBO (95% CI) | Top-5 Jaccard |
|---|---|---|---|
| C1: fitted model, MIMIC-IV vs eICU-CRD | 0.985 (0.981–0.990) | 0.943 | 1 (identical top five) |
| C2: fitted vs independent eICU-CRD model | 0.271 (−0.068 to 0.481) | 0.537 (0.409–0.731) | 0.111 |
| Chance floor (99th percentile) | 0.438 | 0.581 | 0.429 |
| Ceiling for C2 | 0.650 | 0.668 | 0.429 |

C1 lay at its structural ceiling (0.997): the agreement shown by a re-used model is structural. C2 was not reliably above chance at 155–175 events per database. In a calibrated simulation, values of C2 this low occurred in 3% of studies with fully conserved importance, yet the 1/8 likelihood interval for conservation spanned none to full; a decisive comparison needs about 600–700 events per database (Additional file 3).

## Intended use

For research and education only. The model is not a clinical tool and must not be used to make decisions about individual patients. In eICU-CRD its discrimination was modest, it underestimated risk before recalibration, and at its operating thresholds it gave no net benefit over treating all patients, even after recalibration.

## Contents

```
.
├── sql/
│   ├── mimic/                  MIMIC-IV v3.1  -> mimic_features_v3.csv, mimic_demo_v1.csv
│   └── eicu/                   eICU-CRD v2.0  -> eicu_features_v3.csv, eicu_demo_v1.csv
├── rev_common.py               shared definitions: predictors, model configurations, metrics
├── rev_05_table1.py            Table 1
├── rev_10_develop_validate.py  development, internal and external validation, comparator learners,
│                               thresholds, decision curves, subgroups, sensitivity analyses
├── rev_20_framework.py         reference-anchored comparison of importance rankings
├── rev_25_sensitivity_hpm.py   larger XGBoost configuration (sensitivity analysis)
├── rev_30_figures.py           Figs. 2–7 and supplementary figures
├── rev_40_simulation.py        ground-truth simulation (Additional file 3)
├── fig1_flow.py                Fig. 1, from the participant-flow counts printed by the SQL scripts
├── make_app_bundle.py          exports the fitted model and aggregate metadata for the application
├── rev_make_synthetic.py       synthetic data with the layout of the four CSV files, for testing
├── rev_results_v8/             aggregate outputs of the reported analysis
│   ├── model/                  fitted MIMIC-IV model (scikit-learn pipeline: median imputation + XGBoost)
│   ├── figures/                figures (Fig. 4 is not included; see below)
│   └── sim/                    simulation results (synthetic data only)
├── rev_results_v8_HPM/         aggregate outputs with the larger configuration
├── additional_files/           rebuilds the tables and figure of Additional file 3 from the aggregate outputs
├── app/                        Streamlit application
├── environment.yml             conda environment "extub"
├── conda_list_extub.txt        every package installed in the analysis environment
└── MD5SUMS.txt                 checksums of every file in this release
```

The folder names are those of the reported run (data in `v8/`, results in `rev_results_v8/`), as in the command given in Additional file 3. `sql/README.md` describes each SQL script.

## Data access, and what is not in this repository

MIMIC-IV and eICU-CRD are credentialed datasets on PhysioNet. Access requires the training and the data use agreement that each database specifies:

- MIMIC-IV v3.1: https://physionet.org/content/mimiciv/3.1/
- eICU-CRD v2.0: https://physionet.org/content/eicu-crd/2.0/

Under these agreements, this repository contains no patient-level data. That means no extracted data, no patient or stay identifiers, and no per-stay predictions or SHAP values. Row-level intermediate files are written to `<outdir>/local_only/`. Fig. 4 of the article (`figures/Fig4_shap_summary.png`) plots every stay. `.gitignore` excludes both, and both must stay on your own machine.

Everything in `rev_results_v8/` is aggregate:
- performance tables
- importance ranks and reference levels
- dependence curves, with cells of fewer than 10 stays suppressed
- simulation results

## Reproducing the results

### Requirements

- PostgreSQL with `psql`.
- MIMIC-IV v3.1 built with the [MIMIC Code Repository](https://github.com/MIT-LCP/mimic-code). The derived concepts must be in schema `mimiciv_derived`; the scripts use `bg`, `charlson`, `chemistry`, `coagulation`, `complete_blood_count`, `oxygen_delivery`, `rrt`, `urine_output_rate`, `ventilation`, `ventilator_setting` and `vitalsign`.
- eICU-CRD v2.0 built with the [eICU Code Repository](https://github.com/MIT-LCP/eicu-code). The scripts find the schema that holds the eICU tables.
- conda: `conda env create -f environment.yml` creates the environment `extub` (Python 3.11.15, XGBoost 1.7.6, scikit-learn 1.9.0, SHAP 0.48.0).

### 1. Cohorts and predictors (SQL)

From the repository root, replacing `mimiciv` and `eicu` with the names of your databases:

```bash
mkdir v8 && cd v8
for f in ../sql/mimic/*.sql; do psql -X -v ON_ERROR_STOP=1 -d mimiciv -f "$f" || break; done
for f in ../sql/eicu/*.sql;  do psql -X -v ON_ERROR_STOP=1 -d eicu    -f "$f" || break; done
cd ..
```

The scripts create the schemas `mimic_rev` (in MIMIC-IV) and `extub_rev` (in eICU-CRD). They print aggregate counts for the participant flow and write four CSV files to `v8/`. The files analysed in the article had these MD5 checksums:

| File | MD5 |
|---|---|
| `mimic_features_v3.csv` | `02abec820bd68522f8a84785635881a1` |
| `mimic_demo_v1.csv` | `f7540127add254d24133ba06e0df2d0a` |
| `eicu_features_v3.csv` | `02c61575b7c98b0862ccf8449917d546` |
| `eicu_demo_v1.csv` | `f58f4d271a8531832e854a25135dd536` |

Run on MIMIC-IV v3.1 and eICU-CRD v2.0, these scripts reproduce all four files exactly. If your checksums differ, compare the cohort sizes and Table 1 with `rev_results_v8/table1.md`.

### 2. Analysis (Python)

From the repository root:

```bash
conda run -n extub python rev_05_table1.py --datadir v8 --outdir my_run
conda run -n extub python rev_10_develop_validate.py --datadir v8 --outdir my_run
conda run -n extub python rev_20_framework.py --datadir v8 --outdir my_run --jobs 8
conda run -n extub python rev_30_figures.py --datadir v8 --outdir my_run
conda run -n extub python rev_25_sensitivity_hpm.py --datadir v8 --primary my_run --outdir my_run_HPM
conda run -n extub python rev_40_simulation.py --datadir v8 --realdir my_run --outdir my_run/sim --jobs 8
conda run -n extub python fig1_flow.py --out my_run/figures/Fig1_flow.png
```

Compare `my_run/` with `rev_results_v8/`; random seeds are fixed.

- **Run time.** `rev_20_framework.py` and `rev_40_simulation.py` run for hours. If interrupted, `rev_40_simulation.py` resumes from its checkpoints when started again with the same arguments.
- **Quick check.** `--quick` runs `rev_10`, `rev_20` or `rev_40` with fewer resamples.
- **Application files.** `conda run -n extub python make_app_bundle.py --resdir my_run --outdir my_app` writes `model.json` and `app_meta.json`, as in `app/`.

### Testing the code without credentialed access

`rev_make_synthetic.py` writes synthetic files with the layout of the four CSV files. They are unrelated to any patient, so the results are meaningless and serve only to check the installation:

```bash
conda run -n extub python rev_make_synthetic.py --outdir synthetic_data
conda run -n extub python rev_10_develop_validate.py --datadir synthetic_data --outdir synthetic_run --quick
conda run -n extub python rev_20_framework.py --datadir synthetic_data --outdir synthetic_run --quick
```

## Interactive application

https://extubation-failure-predictor-zbni7gfjubbsejmyo5ruki.streamlit.app

The application estimates the probability of reintubation within 48 hours and shows the SHAP explanation of that estimate. Predictors that were not measured are replaced by the training median, as in the study. It carries the same restriction as the model: research and education only.

- `app/model.json`: the XGBoost booster in its native JSON format, exported from `rev_results_v8/model/xgb_reint48_revision.pkl` (MD5 `0fb1766e11999551f36e094538f8b642`).
- `app/app_meta.json`: predictor order, training medians, thresholds and the validation summary (aggregate numbers only).
- To run it locally: `pip install -r app/requirements.txt`, then `streamlit run app/app.py`.

## How to cite

Please cite the article and the code archive (also available from `CITATION.cff`, or "Cite this repository" on GitHub):

- Li Z, Wang C, Yu M, Shi R, Kong J, Feng H, Zhao M, Dai Y, Zhou J, Tang Y, Li M, Wu Y. External validation of an extubation-failure model after cardiac surgery: are its SHAP feature-importance explanations reproducible across databases? Manuscript under review.
- Li Z, Wu Y. Extubation-failure predictor (cardiac surgery): extraction scripts, analysis code and aggregate outputs. Zenodo. https://doi.org/10.5281/zenodo.20965771. Cite the version you used; its own DOI is on the Zenodo page.

## Licence

The code is released under the MIT License (`LICENSE`). MIMIC-IV and eICU-CRD remain under their PhysioNet licences and data use agreements. Nothing in this repository gives access to them.

## Contact

Please open an issue on GitHub.
