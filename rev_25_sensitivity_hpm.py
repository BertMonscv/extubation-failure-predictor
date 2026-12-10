"""Sensitivity analyses with the larger configuration (HP_M), plus the full performance summary of the
internal logistic-regression predictions. Aggregate output only; the primary results are not touched.

1. HP_M XGBoost: pooled out-of-fold predictions in MIMIC-IV (rev_10's folds and code) and the HP_M model
   refit on all of MIMIC-IV applied to eICU-CRD -> full performance summaries (performance_extra.csv).
2. Logistic regression, MIMIC-IV out of fold: full performance summary (including the calibration error)
   from the primary run's local_only/mimic_oof_predictions.csv.
3. rev_20_framework with the configuration roles swapped (HP_M primary, HP_E alternative) and the HP_M
   model as the frozen MIMIC-IV model -> summary_rev20.txt and framework_results.json in --outdir.

  caffeinate -i conda run -n extub python rev_25_sensitivity_hpm.py --datadir v8 --primary rev_results_v8 --outdir rev_results_v8_HPM
"""
import os
import pickle
import sys

import pandas as pd

import rev_common as C


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    datadir, primary, outdir = arg("--datadir", "."), arg("--primary", "rev_results"), arg("--outdir", "rev_results_HPM")
    quick = "--quick" in sys.argv
    B = 100 if quick else 1000
    if os.path.exists(os.path.join(outdir, "summary_rev20.txt")):
        raise SystemExit("%s already holds results - use another --outdir" % outdir)
    oof_file = os.path.join(primary, "local_only", "mimic_oof_predictions.csv")
    if not os.path.exists(oof_file):
        raise SystemExit("not found: %s (pass the primary run's outdir with --primary)" % oof_file)
    os.makedirs(os.path.join(outdir, "model"), exist_ok=True)
    import rev_10_develop_validate as R10

    d = C.load_cohorts(datadir, "primary")
    Xm, ym, Xe, ye = d["mimic"]["X"], d["mimic"]["y"], d["eicu"]["X"], d["eicu"]["y"]
    C.log("HP_M: out-of-fold predictions in MIMIC-IV and refit on all of MIMIC-IV")
    oof, final = R10.xgb_oof_and_final(Xm, ym, C.HPS["HP_M"], C.FEATURES)
    pe = final.predict_proba(Xe[C.FEATURES])[:, 1]
    o = pd.read_csv(oof_file)
    rows = [dict(model="XGBoost HP_M", cohort="MIMIC internal (pooled OOF)", **C.perf_summary(ym, oof, B)),
            dict(model="XGBoost HP_M", cohort="eICU external", **C.perf_summary(ye, pe, B)),
            dict(model="LR", cohort="MIMIC internal (pooled OOF)",
                 **C.perf_summary(o["y"].to_numpy(), o["oof_LR"].to_numpy(), B))]
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(outdir, "performance_extra.csv"), index=False)
    for _, r in P.iterrows():
        C.log("%s | %s: n=%d events=%d AUROC %.3f (%.3f-%.3f) AUPRC %.3f Brier %.4f CITL %.2f slope %.2f ECE(q) %.4f"
              % (r.model, r.cohort, r.n, r.events, r.auroc, r.auroc_lo, r.auroc_hi, r.auprc, r.brier,
                 r.cal_intercept, r.cal_slope, r.ece_quantile))
    with open(os.path.join(outdir, "model", "xgb_reint48_revision.pkl"), "wb") as f:
        pickle.dump(dict(model=final, features=list(C.FEATURES), hp=C.HPS["HP_M"], hp_name="HP_M"), f)

    C.PRIMARY_HP_NAME, C.SENS_HP_NAME = "HP_M", "HP_E"
    C.PRIMARY_HP, C.SENS_HP = C.HPS["HP_M"], C.HPS["HP_E"]
    C.log("rev_20 with HP_M as the primary configuration")
    import rev_20_framework as F
    sys.argv = [sys.argv[0], "--datadir", datadir, "--outdir", outdir] + (["--quick"] if quick else [])
    F.main()


if __name__ == "__main__":
    main()
