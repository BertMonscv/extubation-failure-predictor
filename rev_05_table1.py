"""Table 1 (primary cohorts) with standardised mean differences; aggregate output only.

  conda run -n extub python rev_05_table1.py --datadir . --outdir rev_results
"""
import argparse
import os

import numpy as np
import pandas as pd

import rev_common as C


def race_group(s, db):
    s = s.fillna("").astype(str).str.upper()
    out = pd.Series("Other", index=s.index)
    if db == "mimic":
        out[s.str.startswith("WHITE")] = "White"
        out[s.str.startswith("BLACK")] = "Black"
        out[s.str.startswith("HISPANIC")] = "Hispanic"
        out[s.str.startswith("ASIAN")] = "Asian"
        out[s.isin(["UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", ""])] = "Unknown"
    else:
        out[s == "CAUCASIAN"] = "White"
        out[s == "AFRICAN AMERICAN"] = "Black"
        out[s == "HISPANIC"] = "Hispanic"
        out[s == "ASIAN"] = "Asian"
        out[s.isin(["OTHER/UNKNOWN", ""])] = "Unknown"
    return out


def procedures(df, db):
    if db == "mimic":
        return pd.DataFrame({"CABG": df["cabg"] == 1, "Valve surgery": df["valve"] == 1,
                             "CABG + valve": (df["cabg"] == 1) & (df["valve"] == 1),
                             "Thoracic aortic surgery": df["aortic"] == 1, "Heart transplant": df["transplant"] == 1,
                             "Cardiac surgical ICU": df["first_careunit"].fillna("").str.contains("CVICU|Cardiac", case=False)})
    dx = df["apacheadmissiondx"].fillna("")
    cabg = dx.str.contains("CABG", case=False); valve = dx.str.contains("valve", case=False)
    return pd.DataFrame({"CABG": cabg, "Valve surgery": valve, "CABG + valve": cabg & valve,
                         "Thoracic aortic surgery": dx.str.contains("thoracic aortic", case=False),
                         "Heart transplant": dx.str.contains("heart transplant", case=False),
                         "Cardiac surgical ICU": df["unittype"].fillna("").isin(["CSICU", "CTICU", "CCU-CTICU", "Cardiac ICU"])})


def smd_cont(a, b):
    a, b = a.dropna(), b.dropna()
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else np.nan


def smd_bin(a, b):
    p1, p2 = float(np.mean(a)), float(np.mean(b))
    s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return float((p1 - p2) / s) if s > 0 else np.nan


def fmt_cont(x, dec=1):
    x = x.dropna()
    f = "%%.%df" % dec
    return (f + " [" + f + ", " + f + "]") % (x.median(), x.quantile(0.25), x.quantile(0.75)) if len(x) else "-"


# display label, decimals, section (predictor windows: laboratory values ICU admission - 6 h to extubation;
# vital signs ICU admission to extubation, as hourly means)
LABELS = {
    "mv_duration_hours": ("Invasive ventilation, ICU admission to extubation, h", 1, "Ventilation"),
    "last_fio2": ("Last ventilator FiO2 before extubation, %", 0, "Ventilation"),
    "po2_min": ("PaO2, minimum, mmHg", 0, "Arterial blood gas"),
    "po2_max": ("PaO2, maximum, mmHg", 0, "Arterial blood gas"),
    "pco2_max": ("PaCO2, maximum, mmHg", 0, "Arterial blood gas"),
    "ph_min": ("pH, minimum", 2, "Arterial blood gas"),
    "lactate_max": ("Lactate, maximum (any specimen), mmol/L", 1, "Arterial blood gas"),
    "hemoglobin_min": ("Haemoglobin, minimum, g/dL", 1, "Haematology and coagulation"),
    "platelets_max": ("Platelets, maximum, x10^9/L", 0, "Haematology and coagulation"),
    "ptt_min": ("aPTT, minimum, s", 1, "Haematology and coagulation"),
    "ptt_max": ("aPTT, maximum, s", 1, "Haematology and coagulation"),
    "pt_max": ("Prothrombin time, maximum, s", 1, "Haematology and coagulation"),
    "inr_max": ("INR, maximum", 2, "Haematology and coagulation"),
    "fibrinogen_min": ("Fibrinogen, minimum, mg/dL", 0, "Haematology and coagulation"),
    "sodium_max": ("Sodium, maximum, mmol/L", 0, "Chemistry"),
    "potassium_min": ("Potassium, minimum, mmol/L", 1, "Chemistry"),
    "bicarbonate_min": ("Bicarbonate, minimum, mmol/L", 0, "Chemistry"),
    "aniongap_min": ("Anion gap, minimum, mmol/L", 0, "Chemistry"),
    "aniongap_max": ("Anion gap, maximum, mmol/L", 0, "Chemistry"),
    "bun_max": ("Blood urea nitrogen, maximum, mg/dL", 0, "Chemistry"),
    "creatinine_min": ("Creatinine, minimum, mg/dL", 2, "Chemistry"),
    "sbp_mean": ("Systolic blood pressure, mean, mmHg", 0, "Vital signs (hourly means)"),
    "sbp_max": ("Systolic blood pressure, maximum, mmHg", 0, "Vital signs (hourly means)"),
    "spo2_mean": ("SpO2, mean, %", 1, "Vital signs (hourly means)"),
    "resp_rate_mean": ("Respiratory rate, mean, /min", 1, "Vital signs (hourly means)"),
    "congestive_heart_failure": ("Congestive heart failure", 0, "Comorbidity and renal support"),
    "cerebrovascular_disease": ("Cerebrovascular disease", 0, "Comorbidity and renal support"),
    "received_rrt": ("Renal replacement therapy before extubation or chronic dialysis", 0, "Comorbidity and renal support"),
}
SECTION_ORDER = ["Ventilation", "Arterial blood gas", "Haematology and coagulation", "Chemistry",
                 "Vital signs (hourly means)", "Comorbidity and renal support"]


def fmt_bin(x):
    x = np.asarray(x, bool)
    return "%d (%.1f%%)" % (x.sum(), 100 * x.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=".")
    ap.add_argument("--outdir", default="rev_results")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    d = C.load_cohorts(a.datadir, "primary")
    M, E = d["mimic"]["df"], d["eicu"]["df"]
    rows = []

    def add(section, var, vm, ve, kind, miss_m=np.nan, miss_e=np.nan, feature="", dec=1):
        if kind == "cont":
            rows.append(dict(section=section, variable=var, feature=feature, MIMIC=fmt_cont(vm, dec), eICU=fmt_cont(ve, dec),
                             SMD=smd_cont(vm, ve), missing_MIMIC=miss_m, missing_eICU=miss_e))
        else:
            rows.append(dict(section=section, variable=var, feature=feature, MIMIC=fmt_bin(vm), eICU=fmt_bin(ve),
                             SMD=smd_bin(vm, ve), missing_MIMIC=miss_m, missing_eICU=miss_e))

    S0, S1, S2 = "Cohort", "Demographics", "Surgery and ICU"
    rows.append(dict(section=S0, variable="ICU stays (one per patient)", feature="", MIMIC=str(len(M)), eICU=str(len(E)), SMD=np.nan))
    rows.append(dict(section=S0, variable="Hospitals", feature="", MIMIC="1", eICU=str(E["hospitalid"].nunique()), SMD=np.nan))
    add(S0, "Reintubation within 48 h (primary outcome)", M["y_reint48"] == 1, E["y_reint48"] == 1, "bin")
    age_m, age_e = pd.to_numeric(M["age"], errors="coerce"), pd.to_numeric(E["age"], errors="coerce")
    add(S1, "Age, years", age_m, age_e, "cont", float(age_m.isna().mean()), float(age_e.isna().mean()), dec=0)
    add(S1, "Female sex", M["sex"].astype(str).str.upper().str[0] == "F", E["sex"].astype(str).str.upper().str[0] == "F", "bin")
    rm, re_ = race_group(M["race"], "mimic"), race_group(E["race"], "eicu")
    for g in ("White", "Black", "Hispanic", "Asian", "Other", "Unknown"):
        add(S1, "Race/ethnicity: " + g, rm == g, re_ == g, "bin")
    pm, pe = procedures(M, "mimic"), procedures(E, "eicu")
    for c in pm.columns:
        add(S2, c, pm[c], pe[c], "bin")
    for sec in SECTION_ORDER:
        for f in [f for f in LABELS if LABELS[f][2] == sec]:
            lab, dec, _ = LABELS[f]
            vm, ve = pd.to_numeric(M[f], errors="coerce"), pd.to_numeric(E[f], errors="coerce")
            if f in C.BINARY:
                add("Predictors: " + sec, lab, vm == 1, ve == 1, "bin", float(vm.isna().mean()), float(ve.isna().mean()), feature=f)
            else:
                add("Predictors: " + sec, lab, vm, ve, "cont", float(vm.isna().mean()), float(ve.isna().mean()), feature=f, dec=dec)
    if "sodium_source" in M.columns:
        S3 = "Measurement source (MIMIC-IV)"
        rows.append(dict(section=S3, variable="Sodium from blood-gas whole blood (no serum value)", feature="",
                         MIMIC=fmt_bin(M["sodium_source"] == "whole_blood"), eICU="-", SMD=np.nan))
        rows.append(dict(section=S3, variable="Potassium from blood-gas whole blood (no serum value)", feature="",
                         MIMIC=fmt_bin(M["potassium_source"] == "whole_blood"), eICU="-", SMD=np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.outdir, "table1.csv"), index=False)
    with open(os.path.join(a.outdir, "table1.md"), "w") as f:
        f.write("| Variable | MIMIC-IV | eICU-CRD | SMD | Missing MIMIC | Missing eICU |\n|---|---|---|---|---|---|\n")
        last = None
        for r in T.itertuples():
            if r.section != last:
                f.write("| **%s** | | | | | |\n" % r.section); last = r.section
            f.write("| %s | %s | %s | %s | %s | %s |\n" % (r.variable, r.MIMIC, r.eICU,
                    "" if pd.isna(r.SMD) else "%.2f" % r.SMD,
                    "" if pd.isna(getattr(r, "missing_MIMIC", np.nan)) else "%.1f%%" % (100 * r.missing_MIMIC),
                    "" if pd.isna(getattr(r, "missing_eICU", np.nan)) else "%.1f%%" % (100 * r.missing_eICU)))
    print(open(os.path.join(a.outdir, "table1.md")).read())


if __name__ == "__main__":
    main()
