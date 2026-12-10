"""Figures for the revision from rev_10 / rev_20 outputs (run after both).

  conda run -n extub python rev_30_figures.py --datadir . --outdir rev_results
Writes PNG (300 dpi) to <outdir>/figures/.
v4: labels only - "fitted" model (the manuscript's term) instead of "frozen", MIMIC-IV / eICU-CRD throughout, typographic
minus in the Fig. 2 legend, Spearman-Brown ceiling (open square) drawn just below the bootstrap-pair ceiling so that it is
visible, clearer axis label of the top-5 stability figure. No data or computation changed.
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import rev_common as C

COL = {"MIMIC": "#1f4e79", "eICU": "#c0504d", "eICU recal": "#e6a23c", "indep": "#2e8b57"}
LAB = dict(spearman="Spearman rho", rbo="RBO (p = 0.9)", jaccard5="Top-5 Jaccard")
NICE = {"mv_duration_hours": ("Ventilation duration", "h"), "last_fio2": ("Last FiO2", "%"),
        "po2_min": ("PaO2, min", "mmHg"), "po2_max": ("PaO2, max", "mmHg"), "pco2_max": ("PaCO2, max", "mmHg"),
        "ph_min": ("pH, min", ""), "lactate_max": ("Lactate, max", "mmol/L"), "hemoglobin_min": ("Haemoglobin, min", "g/dL"),
        "platelets_max": ("Platelets, max", "10^9/L"), "ptt_min": ("aPTT, min", "s"), "ptt_max": ("aPTT, max", "s"),
        "pt_max": ("PT, max", "s"), "inr_max": ("INR, max", ""), "fibrinogen_min": ("Fibrinogen, min", "mg/dL"),
        "sodium_max": ("Sodium, max", "mmol/L"), "potassium_min": ("Potassium, min", "mmol/L"),
        "bicarbonate_min": ("Bicarbonate, min", "mmol/L"), "aniongap_min": ("Anion gap, min", "mmol/L"),
        "aniongap_max": ("Anion gap, max", "mmol/L"), "bun_max": ("BUN, max", "mg/dL"), "creatinine_min": ("Creatinine, min", "mg/dL"),
        "sbp_mean": ("SBP, mean", "mmHg"), "sbp_max": ("SBP, max", "mmHg"), "spo2_mean": ("SpO2, mean", "%"),
        "resp_rate_mean": ("Respiratory rate, mean", "/min"), "congestive_heart_failure": ("Heart failure", ""),
        "cerebrovascular_disease": ("Cerebrovascular disease", ""), "received_rrt": ("Renal replacement therapy", "")}


def nice(f, unit=False):
    lab, u = NICE.get(f, (f, ""))
    return "%s (%s)" % (lab, u) if unit and u else lab


def minus(s):
    """typographic minus for negative numbers in label text"""
    return re.sub(r"(?<![\w.])-(?=\d)", "\u2212", s)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=300, bbox_inches="tight"); plt.close(fig)


def calib_points(y, p, n_bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return (np.array([p[idx == b].mean() for b in range(len(edges) - 1)]),
            np.array([y[idx == b].mean() for b in range(len(edges) - 1)]))


def fig_discrimination_calibration(res, out):
    m = pd.read_csv(os.path.join(res, "local_only", "mimic_oof_predictions.csv"))
    e = pd.read_csv(os.path.join(res, "local_only", "eicu_predictions.csv"))
    perf = pd.read_csv(os.path.join(res, "performance_primary.csv")).set_index("cohort")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for lab, y, p, c, key in (("MIMIC-IV internal (OOF)", m.y, m.oof_xgb, COL["MIMIC"], "MIMIC internal (pooled OOF)"),
                              ("eICU-CRD external", e.y, e.p_xgb, COL["eICU"], "eICU external")):
        fpr, tpr, _ = roc_curve(y, p); r = perf.loc[key]
        ax[0].plot(fpr, tpr, color=c, lw=1.6, label="%s  AUROC %.3f (%.3f–%.3f)" % (lab, r.auroc, r.auroc_lo, r.auroc_hi))
    ax[0].plot([0, 1], [0, 1], ls=":", color="0.6"); ax[0].set_xlabel("1 − specificity"); ax[0].set_ylabel("Sensitivity")
    ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_title("(a) Discrimination", fontsize=10)
    hi = 0
    for lab, y, p, c, key in (("MIMIC-IV internal (OOF)", m.y.values, m.oof_xgb.values, COL["MIMIC"], "MIMIC internal (pooled OOF)"),
                              ("eICU-CRD external", e.y.values, e.p_xgb.values, COL["eICU"], "eICU external"),
                              ("eICU-CRD, recalibrated (cross-fitted)", e.y.values, e.p_xgb_recal.values, COL["eICU recal"],
                               "eICU external, recalibrated (cross-fitted)")):
        px, py = calib_points(y, p); r = perf.loc[key]; hi = max(hi, px.max(), py.max())
        ax[1].plot(px, py, "o-", color=c, ms=3.5, lw=1.2,
                   label=minus(("%s  slope %.2f, CITL %.2f" % (lab, r.cal_slope, r.cal_intercept)).replace("-0.00", "0.00")))
    ax[1].plot([0, hi * 1.05], [0, hi * 1.05], ls=":", color="0.6")
    ax[1].set_xlabel("Mean predicted risk (decile groups)"); ax[1].set_ylabel("Observed reintubation rate")
    ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
    ax[1].set_title("(b) Calibration (equal-frequency deciles)", fontsize=10)
    save(fig, out, "Fig2_discrimination_calibration.png")


def fig_dca(res, out):
    m = pd.read_csv(os.path.join(res, "local_only", "mimic_oof_predictions.csv"))
    e = pd.read_csv(os.path.join(res, "local_only", "eicu_predictions.csv"))
    thr = pd.read_csv(os.path.join(res, "thresholds.csv"))
    ops = thr[thr.cohort == "MIMIC internal (pooled OOF)"].set_index("rule").threshold
    grid = np.linspace(0.002, 0.15, 150)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for k, (title, y, p) in enumerate((("(a) MIMIC-IV internal (OOF)", m.y.values, m.oof_xgb.values),
                                        ("(b) eICU-CRD external", e.y.values, e.p_xgb.values),
                                        ("(c) eICU-CRD, recalibrated (cross-fitted)", e.y.values, e.p_xgb_recal.values))):
        nb = [C.net_benefit(y, p, t) for t in grid]; ta = [C.treat_all_nb(y, t) for t in grid]
        ax[k].plot(grid, nb, color=COL["MIMIC"] if k == 0 else COL["eICU"] if k == 1 else COL["eICU recal"], lw=1.6, label="Model")
        ax[k].plot(grid, ta, color="0.4", lw=1, ls="--", label="Treat all"); ax[k].axhline(0, color="0.6", lw=1, label="Treat none")
        for rule in ("Youden", "Sens80"):
            ax[k].axvline(ops[rule], color="0.75", lw=0.8, ls=":")
        ax[k].set_ylim(-0.01, max(np.mean(y), 0.01) * 1.25); ax[k].set_xlabel("Threshold probability")
        ax[k].set_title(title, fontsize=10)
    ax[0].set_ylabel("Net benefit"); ax[0].legend(fontsize=7)
    save(fig, out, "Fig3_decision_curves.png")


def beeswarm(ax, S, X, order, xlim, vmin, vmax, title):
    rng = np.random.default_rng(1)
    for r, j in enumerate(order):
        s = S[:, j]; v = X[:, j]; n = len(s)
        sub = np.arange(n)
        yj = r + rng.uniform(-0.32, 0.32, len(sub))
        col = np.where(np.isnan(v[sub]), np.nan, v[sub])
        ax.scatter(s[sub][np.isnan(col)], yj[np.isnan(col)], s=2, color="0.75", alpha=0.5, lw=0)
        sc = ax.scatter(s[sub][~np.isnan(col)], yj[~np.isnan(col)], s=2, c=col[~np.isnan(col)],
                        cmap="coolwarm", vmin=0, vmax=1, alpha=0.6, lw=0)
    ax.set_yticks(range(len(order))); ax.set_ylim(len(order) - 0.5, -0.5); ax.set_xlim(*xlim)
    ax.axvline(0, color="0.5", lw=0.6); ax.set_xlabel("SHAP value (log-odds)"); ax.set_title(title, fontsize=10)
    return sc


def fig_beeswarm(res, datadir, out):
    z = np.load(os.path.join(res, "local_only", "shap_primary.npz"), allow_pickle=True)
    d = C.load_cohorts(datadir, "primary")
    Xm, Xe = d["mimic"]["X"].to_numpy(float), d["eicu"]["X"].to_numpy(float)
    S_M, S_ME = z["S_M"], z["S_ME"]
    order = list(np.argsort(-np.abs(S_M).mean(0))[:15])
    pooled = np.vstack([Xm, Xe]); scaled = []
    for X in (Xm, Xe):
        Z = np.full_like(X, np.nan)
        for j in range(X.shape[1]):
            lo, hi = np.nanpercentile(pooled[:, j], [5, 95])
            Z[:, j] = np.clip((X[:, j] - lo) / (hi - lo), 0, 1) if hi > lo else 0.5
            Z[np.isnan(X[:, j]), j] = np.nan
        scaled.append(Z)
    lim = np.nanmax(np.abs(np.vstack([S_M[:, order], S_ME[:, order]]))) * 1.05
    fig, ax = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    beeswarm(ax[0], S_M, scaled[0], order, (-lim, lim), 0, 1, "(a) Fitted MIMIC-IV model, MIMIC-IV")
    sc = beeswarm(ax[1], S_ME, scaled[1], order, (-lim, lim), 0, 1, "(b) Fitted MIMIC-IV model, eICU-CRD")
    ax[0].set_yticklabels([nice(C.FEATURES[j]) for j in order], fontsize=7)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Feature value (common scale: pooled 5th–95th percentile; grey = missing)", fontsize=7)
    save(fig, out, "Fig4_shap_summary.png")


def fig_beeswarm_check(res, datadir, out):
    """Aggregate twin of Fig. 4 with the same rows, axes and colour scale, for checking the layout without per-patient
    points: per predictor, SHAP 2.5-97.5th and 25-75th percentiles and median; above them, the mean SHAP within each decile
    of the predictor value (cells of at least 10 stays), coloured by the mean scaled value; grey square = missing values."""
    z = np.load(os.path.join(res, "local_only", "shap_primary.npz"), allow_pickle=True)
    d = C.load_cohorts(datadir, "primary")
    Xm, Xe = d["mimic"]["X"].to_numpy(float), d["eicu"]["X"].to_numpy(float)
    S_M, S_ME = z["S_M"], z["S_ME"]
    order = list(np.argsort(-np.abs(S_M).mean(0))[:15])
    pooled = np.vstack([Xm, Xe]); scaled = []
    for X in (Xm, Xe):
        Z = np.full_like(X, np.nan)
        for j in range(X.shape[1]):
            lo, hi = np.nanpercentile(pooled[:, j], [5, 95])
            Z[:, j] = np.clip((X[:, j] - lo) / (hi - lo), 0, 1) if hi > lo else 0.5
            Z[np.isnan(X[:, j]), j] = np.nan
        scaled.append(Z)
    lim = np.nanmax(np.abs(np.vstack([S_M[:, order], S_ME[:, order]]))) * 1.05
    cm = plt.get_cmap("coolwarm")
    fig, ax = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for a, S, Z, title in ((ax[0], S_M, scaled[0], "(a) Fitted MIMIC-IV model, MIMIC-IV"),
                           (ax[1], S_ME, scaled[1], "(b) Fitted MIMIC-IV model, eICU-CRD")):
        for r, j in enumerate(order):
            s, v = S[:, j], Z[:, j]
            q = np.percentile(s, [2.5, 25, 50, 75, 97.5])
            a.plot([q[0], q[4]], [r, r], color="0.6", lw=0.8); a.plot([q[1], q[3]], [r, r], color="0.3", lw=3)
            a.plot([q[2]], [r], "|", color="k", ms=8)
            ok = ~np.isnan(v)
            if ok.sum() >= 20:
                edges = np.unique(np.quantile(v[ok], np.linspace(0, 1, 11)))
                idx = np.clip(np.searchsorted(edges, v[ok], side="right") - 1, 0, max(len(edges) - 2, 0))
                for b in range(max(len(edges) - 1, 1)):
                    m = idx == b
                    if m.sum() >= 10:
                        a.scatter(s[ok][m].mean(), r - 0.28, s=16, color=cm(float(v[ok][m].mean())), zorder=3)
            if (~ok).sum() >= 10:
                a.scatter(s[~ok].mean(), r - 0.28, s=16, color="0.6", marker="s", zorder=3)
        a.set_yticks(range(len(order))); a.set_ylim(len(order) - 0.5, -0.7); a.set_xlim(-lim, lim)
        a.axvline(0, color="0.5", lw=0.6); a.set_xlabel("SHAP value (log-odds)"); a.set_title(title, fontsize=10)
    ax[0].set_yticklabels([nice(C.FEATURES[j]) for j in order], fontsize=7)
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Feature value (common scale: pooled 5th–95th percentile; grey = missing)", fontsize=7)
    fig.suptitle("Aggregate layout check of Fig. 4 (quantiles and decile means; no individual stays)", fontsize=9, y=0.995)
    save(fig, out, "Fig4_check_aggregate.png")
    C.log("Fig4 check: x-limits +/-%.3f (all points inside); stays plotted MIMIC %d, eICU %d; rows %s"
          % (lim, len(S_M), len(S_ME), [C.FEATURES[j] for j in order]))


def fig_dependence(res, out):
    D = pd.read_csv(os.path.join(res, "dependence_bins_primary.csv"))
    feats = list(dict.fromkeys(D.feature)); n = len(feats)
    fig, ax = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 6.2)); ax = ax.ravel()
    cols = {"frozen MIMIC model, MIMIC": COL["MIMIC"], "frozen MIMIC model, eICU": COL["eICU"],
            "independent eICU model, eICU": COL["indep"]}
    SRC_LAB = {"frozen MIMIC model, MIMIC": "Fitted MIMIC-IV model, MIMIC-IV", "frozen MIMIC model, eICU": "Fitted MIMIC-IV model, eICU-CRD",
               "independent eICU model, eICU": "Independent eICU-CRD model, eICU-CRD"}
    for k, f in enumerate(feats):
        for src, c in cols.items():
            dd = D[(D.feature == f) & (D.source == src) & (D.bin >= 0)].dropna(subset=["mean_shap"])
            ax[k].plot(dd.mean_value, dd.mean_shap, "o-", color=c, ms=3, lw=1.2, label=SRC_LAB[src])
        ax[k].axhline(0, color="0.7", lw=0.6); ax[k].set_title(nice(f, unit=True), fontsize=9); ax[k].tick_params(labelsize=7)
    for k in range(n, len(ax)):
        ax[k].axis("off")
    ax[0].set_ylabel("Mean SHAP (log-odds)"); ax[0].legend(fontsize=6)
    fig.tight_layout(); save(fig, out, "Fig5_dependence.png")


def fig_reference(res, out):
    R = json.load(open(os.path.join(res, "framework_results.json")))["primary"]
    s = "all28"; A = R["anchors"][s]; hp = C.PRIMARY_HP_NAME
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    labels = ["Chance floor (95th/99th percentile)", "R1: fitted model, two halves of MIMIC-IV",
              "Reliability, MIMIC-IV-trained profile on eICU-CRD", "Reliability, eICU-CRD cross-fitted profile",
              "Ceiling for C2 (geometric mean)", "C1: fitted model, two databases", "C2: independent models, same eICU-CRD data"]
    for k, m in enumerate(C.METRICS):
        a = ax[k]; fl = A["floor"][m]
        a.axvspan(-0.3, fl["p99"], color="0.92"); a.axvline(fl["p95"], color="0.6", ls=":", lw=0.8)
        a.axvline(fl["p99"], color="0.4", ls="--", lw=0.8)
        a.plot([fl["p95"], fl["p99"]], [0, 0], color="0.4", lw=1.2)
        a.plot([fl["p95"]], [0], marker="|", color="0.4", ms=10, mew=1.5); a.plot([fl["p99"]], [0], marker="|", color="0.2", ms=10, mew=2)
        def iv(y, med, lo, hi, c, mk="o"):
            a.plot([lo, hi], [y, y], color=c, lw=2.4, solid_capstyle="round"); a.plot([med], [y], mk, color=c, ms=6)
        iv(1, A["R1"][m]["median"], *A["R1"][m]["ci"], "0.35")
        iv(2, A[hp]["ME_boot_pair"][m]["median"], *A[hp]["ME_boot_pair"][m]["ci"], COL["MIMIC"])
        iv(3, A[hp]["E_boot_pair"][m]["median"], *A[hp]["E_boot_pair"][m]["ci"], COL["eICU"])
        g = A["ceilings"][m]["bootstrap_pair"]["geometric"]; a.plot([g], [4], "s", color="k", ms=6)
        if m == "spearman":
            a.plot([A["ceilings"][m]["spearman_brown"]["geometric"]], [4.3], "s", mfc="none", color="k", ms=6)
        for y, cmp_, c in ((5, "C1", COL["MIMIC"]), (6, "C2", COL["indep"])):
            pt = R["point"][s][cmp_][m]; bc = R["boot"][s][cmp_][m]["bc"]
            lo, hi = (bc if not any(v is None or (isinstance(v, float) and np.isnan(v)) for v in bc) else R["boot"][s][cmp_][m]["pct"])
            iv(y, pt, lo, hi, c, "D")
            sp = R.get("seed_points", {}).get(s, {}).get(cmp_, {}).get(m)
            if sp:
                a.plot([sp["min"], sp["max"]], [y + 0.25, y + 0.25], color=c, lw=0.8, alpha=0.6)
        a.set_xlim(-0.3 if m == "spearman" else 0, 1.02); a.set_xlabel(LAB[m]); a.set_title(LAB[m], fontsize=10)
    ax[0].set_yticks(range(len(labels))); ax[0].set_yticklabels(labels, fontsize=8); ax[0].set_ylim(6.6, -0.6)
    ax[0].text(-0.28, 0, "", fontsize=7)
    save(fig, out, "Fig6_reference_anchored.png")


def slope(ax, lv, rv, names, ll, rl, title):
    a = pd.Series(lv).rank(ascending=False).to_numpy(); b = pd.Series(rv).rank(ascending=False).to_numpy(); n = len(names)
    for i in range(n):
        ax.plot([0, 1], [a[i], b[i]], color="0.85", lw=0.7)
    left = list(np.argsort(-np.asarray(lv))[:8]); right = [i for i in np.argsort(-np.asarray(rv))[:5] if i not in left]
    cmap = plt.get_cmap("tab20")
    for k, i in enumerate(left + right):
        ax.plot([0, 1], [a[i], b[i]], lw=1.6, color=cmap(k % 20), ls="-" if i in left else "--")
        ax.text(-0.04, a[i], names[i], ha="right", va="center", fontsize=6.5)
        ax.text(1.04, b[i], names[i], ha="left", va="center", fontsize=6.5)
    ax.set_ylim(n + 0.6, 0.4); ax.set_xlim(-0.7, 1.7); ax.set_xticks([0, 1]); ax.set_xticklabels([ll, rl], fontsize=8)
    ax.set_yticks([]); ax.set_title(title, fontsize=9)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def fig_slopegraphs(res, out):
    K = pd.read_csv(os.path.join(res, "importance_ranks_primary.csv"))
    R = json.load(open(os.path.join(res, "framework_results.json")))["primary"]["point"]["all28"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 6))
    slope(ax[0], K.S_M, K.S_ME, [nice(f) for f in K.feature], "MIMIC-IV", "eICU-CRD",
          "(a) C1: fitted model, two databases\nSpearman %.3f, RBO %.3f, top-5 Jaccard %.3f" % (R["C1"]["spearman"], R["C1"]["rbo"], R["C1"]["jaccard5"]))
    slope(ax[1], K.S_ME, K.S_E, [nice(f) for f in K.feature], "MIMIC-IV-trained", "eICU-CRD-trained",
          "(b) C2: same eICU-CRD data, two training sources\nSpearman %.3f, RBO %.3f, top-5 Jaccard %.3f" % (R["C2"]["spearman"], R["C2"]["rbo"], R["C2"]["jaccard5"]))
    save(fig, out, "Fig7_slopegraphs.png")


def fig_supp(res, out):
    F = pd.read_csv(os.path.join(res, "floors_by_feature_count.csv"))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for m, c in zip(C.METRICS, ("k", COL["MIMIC"], COL["eICU"])):
        ax.plot(F.p, F[m + "_p99"], "o-", color=c, label=LAB[m] + " (99th)")
        ax.plot(F.p, F[m + "_p95"], "o:", color=c, ms=3, label=LAB[m] + " (95th)")
    ax.set_xlabel("Number of predictors ranked"); ax.set_ylabel("Chance floor"); ax.legend(fontsize=6)
    save(fig, out, "FigS_floors_by_feature_count.png")
    K = pd.read_csv(os.path.join(res, "importance_ranks_primary.csv")).sort_values("eicu_model_top5_freq", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([nice(f) for f in K.feature[::-1]], K.eicu_model_top5_freq[::-1], color=COL["indep"]); ax.set_xlim(0, 1)
    ax.set_xlabel("Share of 1000 bootstrap refits with the predictor in the eICU-CRD model's top 5")
    save(fig, out, "FigS_eicu_top5_stability.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=".")
    ap.add_argument("--outdir", default="rev_results")
    a = ap.parse_args()
    out = os.path.join(a.outdir, "figures"); os.makedirs(out, exist_ok=True)
    for fn, args in ((fig_discrimination_calibration, (a.outdir, out)), (fig_dca, (a.outdir, out)),
                     (fig_beeswarm, (a.outdir, a.datadir, out)), (fig_beeswarm_check, (a.outdir, a.datadir, out)),
                     (fig_dependence, (a.outdir, out)),
                     (fig_reference, (a.outdir, out)), (fig_slopegraphs, (a.outdir, out)), (fig_supp, (a.outdir, out))):
        fn(*args); C.log("wrote %s" % fn.__name__)
    print("figures in", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
