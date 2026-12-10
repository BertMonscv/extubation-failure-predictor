"""Synthetic CSVs with the exact schema of the four real exports, for testing the pipeline only."""
import argparse
import os

import numpy as np
import pandas as pd

from rev_common import FEATURES

MEANS = dict(mv_duration_hours=12, po2_min=110, po2_max=400, lactate_max=2.8, aniongap_min=10, aniongap_max=12,
             last_fio2=45, sodium_max=140, sbp_mean=111, sbp_max=127, ptt_max=38, spo2_mean=98.8,
             platelets_max=170, bun_max=19, creatinine_min=1.0, bicarbonate_min=22.6, ptt_min=30,
             potassium_min=4.0, ph_min=7.31, hemoglobin_min=9.2, fibrinogen_min=215, resp_rate_mean=16.5,
             pco2_max=48, pt_max=16.5, inr_max=1.47)
SDS = dict(mv_duration_hours=0.8, po2_min=40, po2_max=80, lactate_max=1.2, aniongap_min=2.5, aniongap_max=2.8,
           last_fio2=8, sodium_max=3, sbp_mean=9, sbp_max=14, ptt_max=12, spo2_mean=1.2, platelets_max=55,
           bun_max=8, creatinine_min=0.4, bicarbonate_min=2.5, ptt_min=4, potassium_min=0.4, ph_min=0.05,
           hemoglobin_min=1.5, fibrinogen_min=70, resp_rate_mean=2.6, pco2_max=6, pt_max=2.5, inr_max=0.25)
SIGN = dict(mv_duration_hours=1.0, po2_min=-0.5, po2_max=-0.4, lactate_max=0.4, aniongap_min=0.3, bun_max=0.3,
            hemoglobin_min=-0.2, ph_min=-0.3, sbp_mean=-0.2, resp_rate_mean=0.3)


def gen(n, prev, rng, shift=0.0, miss=None):
    z = rng.normal(size=n)
    cols = {}
    for f in FEATURES:
        if f in ("received_rrt", "cerebrovascular_disease", "congestive_heart_failure"):
            base = dict(received_rrt=0.03, cerebrovascular_disease=0.10, congestive_heart_failure=0.25)[f]
            cols[f] = (rng.random(n) < base * np.exp(0.6 * z) / np.exp(0.18)).astype(int)
            continue
        noise = rng.normal(size=n)
        v = SIGN.get(f, 0.0) * z + np.sqrt(1 - min(SIGN.get(f, 0.0) ** 2, 0.9)) * noise
        if f == "mv_duration_hours":
            cols[f] = np.round(np.exp(np.log(MEANS[f]) + SDS[f] * v + shift), 3)
        else:
            cols[f] = MEANS[f] + SDS[f] * v
    X = pd.DataFrame(cols)
    for f, share in (miss or {}).items():
        X.loc[rng.random(n) < share, f] = np.nan
    a = np.log(prev / (1 - prev)) - 0.9
    y = (rng.random(n) < 1 / (1 + np.exp(-(a + 1.3 * z + 0.8 * X["received_rrt"])))).astype(int)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="synthetic_data")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    Xm, ym = gen(6821, 0.023, rng, miss=dict(fibrinogen_min=0.095, aniongap_min=0.08, aniongap_max=0.08))
    Xe, ye = gen(5434, 0.047, rng, shift=-0.3, miss=dict(lactate_max=0.86, fibrinogen_min=0.61, aniongap_min=0.3,
                                                         aniongap_max=0.3, pt_max=0.16, ptt_min=0.18, ptt_max=0.18))
    death_m = (rng.random(len(ym)) < 0.0005).astype(int); death_e = (rng.random(len(ye)) < 0.01).astype(int)
    m = pd.DataFrame({"stay_id": np.arange(30000000, 30000000 + len(ym)), "subject_id": np.arange(len(ym)),
                      "hadm_id": np.arange(len(ym))})
    m = pd.concat([m, Xm], axis=1)
    m["rrt_icu_before_extubation"] = 0; m["chronic_dialysis"] = m["received_rrt"]
    m["y_reint48"] = ym; m["death_48h"] = death_m; m["y_composite48"] = np.maximum(ym, death_m)
    m["in_primary_reint"] = np.where((death_m == 1) & (ym == 0), "f", "t"); m["in_composite_sensitivity"] = "t"
    m["definition"] = "mimic features v3"; m["sodium_source"] = "serum"; m["potassium_source"] = "serum"
    e = pd.DataFrame({"patientunitstayid": np.arange(100000, 100000 + len(ye)),
                      "hospitalid": rng.choice([73, 110, 176, 259, 443, 122, 300], len(ye))})
    e = pd.concat([e, Xe], axis=1)
    e["rrt_icu_before_extubation"] = 0; e["chronic_dialysis"] = e["received_rrt"]
    e["y_reint48"] = ye; e["death_48h"] = death_e; e["y_composite48"] = np.maximum(ye, death_e)
    keep = rng.random(len(ye)) < 0.83
    e["in_composite_sensitivity"] = np.where(keep, "t", "f")
    e["in_primary_reint"] = np.where(keep & ~((death_e == 1) & (ye == 0)), "t", "f")
    e["definition"] = "eicu features v2"
    md = pd.DataFrame({"stay_id": m["stay_id"], "age": rng.integers(30, 90, len(m)),
                       "sex": rng.choice(["M", "F"], len(m), p=[0.7, 0.3]), "race": "WHITE",
                       "year_group": "2014 - 2016", "cabg": 1, "valve": 0, "aortic": 0, "transplant": 0,
                       "first_careunit": "Cardiac Vascular Intensive Care Unit (CVICU)"})
    ed = pd.DataFrame({"patientunitstayid": e["patientunitstayid"], "age": rng.integers(30, 91, len(e)),
                       "sex": rng.choice(["Male", "Female"], len(e), p=[0.68, 0.32]), "race": "Caucasian",
                       "apacheadmissiondx": "CABG alone, coronary artery bypass grafting", "unittype": "CTICU",
                       "unitadmitsource": "Operating Room", "region": "Midwest", "teachingstatus": "f",
                       "numbedscategory": ">= 500", "surgery_cat": "cabg"})
    m.to_csv(os.path.join(a.outdir, "mimic_features_v3.csv"), index=False)
    e.to_csv(os.path.join(a.outdir, "eicu_features_v3.csv"), index=False)
    md.to_csv(os.path.join(a.outdir, "mimic_demo_v1.csv"), index=False)
    ed.to_csv(os.path.join(a.outdir, "eicu_demo_v1.csv"), index=False)
    print("synthetic CSVs written to", a.outdir, "| MIMIC events", ym.sum(), "| eICU events", ye.sum())


if __name__ == "__main__":
    main()
