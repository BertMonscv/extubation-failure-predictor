# -*- coding: utf-8 -*-
"""Additional file 3: ground-truth simulation (ADEMP report).

Inputs (aggregate or synthetic only), read from rev_results_v8 (or $AF_RESULTS): sim/sim_raw.csv (one row per
simulated study) and sim/summary_rev40.txt from rev_40_simulation.py; the observed C2, its 30-seed distribution and
the ceilings from summary_rev20.txt; the chance floors from floors_by_feature_count.csv.
Run from the repository root:  conda run -n extub python additional_files/af3.py Additional_file_3.docx
(requires python-docx). Every number in the tables is
recomputed here from sim_raw.csv with the functions of rev_40 (likelihood, Wilson interval) or
parsed from summary_rev40.txt (reliability and discrimination scaffold), and the recomputed values
are checked against the run's own summary before the document is written."""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from af_builder import AF, neg

RES = os.environ.get("AF_RESULTS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rev_results_v8")
RAW = os.path.join(RES, "sim", "sim_raw.csv")
SUMM = os.path.join(RES, "sim", "summary_rev40.txt")
PASTE = os.path.join(RES, "summary_rev20.txt")
FLOORS = os.path.join(RES, "floors_by_feature_count.csv")
OUT = sys.argv[1] if len(sys.argv) > 1 else "Additional_file_3.docx"
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(OUT)), "figs_af3")
WORLDS = ["primary", "correlated", "auc_calibrated"]
WLAB = {"primary": "Primary", "correlated": "Correlated predictors", "auc_calibrated": "Calibrated to discrimination"}
KS = [1, 2, 4, 8]
NUM = r"(-?\d+\.\d+)"

# ------------------------------------------------------------------ inputs
d = pd.read_csv(RAW)
d["rho"] = d.rho_target.round(1)
S = open(SUMM).read()
P = open(PASTE).read()
fl = pd.read_csv(FLOORS).set_index("p").loc[28]
FLOOR = dict(spearman=(fl.spearman_p95, fl.spearman_p99), rbo=(fl.rbo_p95, fl.rbo_p99), jaccard5=(fl.jaccard5_p95, fl.jaccard5_p99))
m = re.search(r"all28 C2 across seeds \(full data\): spearman median " + NUM + r" IQR " + NUM + r"-" + NUM + r" range " + NUM + r"-" + NUM, P)
SEED = dict(median=float(m.group(1)), q1=float(m.group(2)), q3=float(m.group(3)), min=float(m.group(4)), max=float(m.group(5)))
m = re.search(r"real: n (\d+)/(\d+), events (\d+)/(\d+); AUROC MIMIC OOF " + NUM + r", eICU own model \(cross-fitted\) " + NUM +
              r", transfer " + NUM + r"; C1 " + NUM + r", R1 " + NUM + r"; bootstrap-pair reliability A " + NUM + r", B " + NUM +
              r"; C2 " + NUM + r" \(RBO " + NUM + r", top-5 Jaccard " + NUM + r"\)", S)
REAL = dict(nA=int(m.group(1)), nB=int(m.group(2)), eA=int(m.group(3)), eB=int(m.group(4)), aucA=float(m.group(5)), aucB=float(m.group(6)),
            auc_tr=float(m.group(7)), C1=float(m.group(8)), R1=float(m.group(9)), relA=float(m.group(10)), relB=float(m.group(11)),
            C2=dict(spearman=float(m.group(12)), rbo=float(m.group(13)), jaccard5=float(m.group(14))))
# the summary prints 3 decimals; the run compared the unrounded value. Top-5 Jaccard can only be i/(10 - i): snap to it.
REAL["C2"]["jaccard5"] = min((i / (10 - i) for i in range(6)), key=lambda v: abs(v - REAL["C2"]["jaccard5"]))
SC = {}
for w in WORLDS:
    a = re.search(r"\[%s\] scales A %s B %s" % (w, NUM, NUM), S)
    b = re.search(r"\[%s\] scaffold at rho_true=1, k=1 \(simulated \| real\): AUROC A OOF %s \| %s; B own OOF %s \| %s; transfer %s \| %s; "
                  r"C1 %s \| %s; R1 %s \| %s; bootstrap-pair reliability A %s \| %s, B %s \| %s; true-replicate reliability A %s, B %s"
                  % ((w,) + (NUM,) * 16), S)
    c = re.search(r"\[%s\] under full conservation: E\[C2\] %s; ceiling from bootstrap pairs %s \(E\[C2\]/ceiling %s\); "
                  r"from independent replicates %s \(%s\)" % ((w,) + (NUM,) * 5), S)
    g = [float(x) for x in b.groups()]
    SC[w] = dict(sA=float(a.group(1)), sB=float(a.group(2)), aucA=g[0], aucB=g[2], auc_tr=g[4], C1=g[6], R1=g[8], bpA=g[10], bpB=g[12],
                 trA=g[14], trB=g[15], EC2=float(c.group(1)), ceil_bp=float(c.group(2)), r_bp=float(c.group(3)),
                 ceil_tr=float(c.group(4)), r_tr=float(c.group(5)))
CEIL_STUDY = float(re.search(r"all28 ceiling spearman/bootstrap_pair: rME [\d.]+ rE [\d.]+ geo " + NUM, P).group(1))
CEIL_RBO = float(re.search(r"all28 ceiling rbo/bootstrap_pair: rME [\d.]+ rE [\d.]+ geo " + NUM, P).group(1))
CEIL_J5 = float(re.search(r"all28 ceiling jaccard5/bootstrap_pair: rME [\d.]+ rE [\d.]+ geo " + NUM, P).group(1))
CEIL_TR = {int(k): float(v) for k, v in re.findall(r"\[design k=(\d+), events [^\]]*\] under rho_true=1: E\[C2\] [\d.]+, ceiling \(independent replicates\) " + NUM, S)}


# ------------------------------------------------------------------ rev_40 read-out functions (copied verbatim in substance)
def loglik(c, groups, kind="normal"):
    ll = []
    for v in groups:
        v = np.asarray(v, float)
        if kind == "normal":
            ll.append(norm.logpdf(c, v.mean(), v.std(ddof=1)))
        else:
            h = 1.06 * v.std(ddof=1) * len(v) ** (-0.2)
            ll.append(np.log(np.mean(norm.pdf((c - v) / h)) / h + 1e-300))
    return np.array(ll)


def li(c, groups, rho, kind="normal", ratio=1 / 8):
    ll = loglik(c, groups, kind)
    fine = np.linspace(min(rho), max(rho), 2001)
    lf = np.interp(fine, rho, ll - ll.max())
    inside = fine[lf >= np.log(ratio)]
    return dict(hat=float(fine[np.argmax(lf)]), lo=float(inside.min()), hi=float(inside.max()), rel=np.exp(ll - ll.max()))


def wilson(x, n, z=1.96):
    p = x / n; dd = 1 + z * z / n
    c = (p + z * z / (2 * n)) / dd; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return float(c - h), float(c + h)


def groups_of(v, k, metric="spearman"):
    g = d[(d.variant == v) & (d.k == k)]
    levels = sorted(g.level.unique())
    rho = [float(g[g.level == l_].rho_true.iloc[0]) for l_ in levels]
    return [g[g.level == l_]["C2_" + metric].to_numpy(float) for l_ in levels], rho


def lis(x):
    return neg("%.2f–%.2f" % (x["lo"], x["hi"]))


# ------------------------------------------------------------------ recompute and check against the run's summary
LIK = {}
for w in WORLDS:
    LIK[w] = {}
    for met in ("spearman", "rbo", "jaccard5"):
        G, rho = groups_of(w, 1, met)
        obs = REAL["C2"][met]; full = G[-1]; x = int(np.sum(full <= obs))
        e = dict(p=x / len(full), w=wilson(x, len(full)), n=len(full))
        if met != "jaccard5":
            e["N"], e["K"] = li(obs, G, rho, "normal"), li(obs, G, rho, "kde")
        LIK[w][met] = e
    for met in ("spearman", "rbo", "jaccard5"):
        mm = re.search(r"\[%s k=1\] observed C2 %s [\d.]+: P\(C2 <= observed \| rho_true=1\) = %s" % (w, met, NUM), S)
        assert abs(float(mm.group(1)) - LIK[w][met]["p"]) < 6e-4, (w, met)
    mm = re.search(r"\[%s k=1\] observed C2 spearman [\d.]+: .*?maximum-likelihood rho_true %s; 1/8 likelihood interval %s-%s" % (w, NUM, NUM, NUM), S)
    e = LIK[w]["spearman"]["N"]
    assert abs(float(mm.group(1)) - e["hat"]) < 6e-3 and abs(float(mm.group(2)) - e["lo"]) < 6e-3 and abs(float(mm.group(3)) - e["hi"]) < 6e-3, w

DES = {}
for k in KS:
    G, rho = groups_of("primary", k)
    full = G[-1]; g = d[(d.variant == "primary") & (d.k == k)]
    L = [li(c, G, rho) for c in full]
    DES[k] = dict(eA=g.events_A.mean(), eB=g.events_B.mean(), mean=full.mean(), sd=full.std(ddof=1),
                  p99=np.mean(full > FLOOR["spearman"][1]), p95=np.mean(full > FLOOR["spearman"][0]),
                  excl=np.mean([x["lo"] > 0.6 for x in L]), med=li(float(np.median(full)), G, rho), n=len(full))
    mm = re.search(r"\[design k=%d, [^\]]*\] under rho_true=1: E\[C2\] %s, ceiling \(independent replicates\) %s; P\(C2 > p99 floor\) %s; "
                   r"P\(1/8 LI excludes rho_true<=0.6\) %s" % (k, NUM, NUM, NUM, NUM), S)
    assert abs(float(mm.group(1)) - DES[k]["mean"]) < 6e-4 and abs(float(mm.group(3)) - DES[k]["p99"]) < 6e-3 and abs(float(mm.group(4)) - DES[k]["excl"]) < 6e-3, k

SEEDLI = {}
for w in WORLDS:
    G, rho = groups_of(w, 1)
    SEEDLI[w] = {lab: li(SEED[lab] if lab in SEED else REAL["C2"]["spearman"], G, rho) for lab in ("min", "q1", "obs", "median", "q3", "max")}

dev = float((d.rho_true - d.rho_target).abs().max())
cells = d.groupby(["variant", "k", "rho"]).agg(n=("C2_spearman", "size"), m=("C2_spearman", "mean"), sd=("C2_spearman", "std"),
                                                 rbo=("C2_rbo", "mean"), j5=("C2_jaccard5", "mean"), c1=("C1_spearman", "mean"),
                                                 auc=("auc_transfer", "mean"),
                                                 p99=("C2_spearman", lambda x: np.mean(x > FLOOR["spearman"][1])),
                                                 p95=("C2_spearman", lambda x: np.mean(x > FLOOR["spearman"][0]))).reset_index()
cells["mcse"] = cells.sd / np.sqrt(cells.n)
mcse_k1 = cells[(cells.variant == "primary") & (cells.k == 1)].mcse.max()
mcse_other = cells[cells.variant.isin(["correlated", "auc_calibrated"]) | ((cells.variant == "primary") & (cells.k > 1))].mcse.max()
NREP = d.groupby(["variant", "k"]).size()


def cell(v, k, r, f="%.3f (%.3f)"):
    c = cells[(cells.variant == v) & (cells.k == k) & (cells.rho == r)].iloc[0]
    return neg(f % ((c.m, c.sd) if f.count("%") == 2 else c.m))


def cellv(v, k, r, col):
    return cells[(cells.variant == v) & (cells.k == k) & (cells.rho == r)].iloc[0][col]


# ------------------------------------------------------------------ figure
def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
    RAMP = {1: "#0e3d7e", 2: "#1b64be", 4: "#338ced", 8: "#84b9f3"}
    WSTY = {"primary": (BLUE, "o", "-"), "correlated": (ORANGE, "s", "--"), "auc_calibrated": (AQUA, "^", ":")}
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.42, wspace=0.32)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    p95, p99 = FLOOR["spearman"]
    a.axhspan(p95, p99, color="#e6e6e6", zorder=0, lw=0)
    a.text(0.005, p99 + 0.012, "Chance floor (95th–99th percentile)", color=MUTED, fontsize=7.5, va="bottom")
    a.plot([0, 1], [0, 1], ls=(0, (4, 3)), color="#b3b3b3", lw=0.8, zorder=1)
    a.text(0.93, 0.975, "identity", color="#999999", fontsize=7.5, ha="right", va="bottom")
    for k in KS:
        s = cells[(cells.variant == "primary") & (cells.k == k)].sort_values("rho")
        lab = "%d/%d events (×%d)" % (round(DES[k]["eA"]), round(DES[k]["eB"]), k)
        if k == 1:
            a.errorbar(s.rho, s.m, yerr=s.sd, color=RAMP[k], marker="o", ms=4, lw=1.6, elinewidth=0.8, capsize=2, label="Primary world, " + lab + "; mean ± SD", zorder=4)
        else:
            a.plot(s.rho, s.m, color=RAMP[k], marker="o", ms=3.2, lw=1.2, label="Primary world, " + lab, zorder=3)
    for w in ("correlated", "auc_calibrated"):
        col, mk, ls = WSTY[w]
        s = cells[(cells.variant == w) & (cells.k == 1)].sort_values("rho")
        a.plot(s.rho, s.m, color=col, marker=mk, ms=3.6, lw=1.1, ls=ls, label="%s, study size" % WLAB[w], zorder=3)
    a.axhline(REAL["C2"]["spearman"], color=INK, lw=0.9, ls="-.", zorder=2)
    a.text(1.0, REAL["C2"]["spearman"] - 0.035, "observed C2 = %.3f" % REAL["C2"]["spearman"], ha="right", va="top", fontsize=7.5, color=INK)
    a.set_xlim(-0.03, 1.03); a.set_ylim(-0.2, 1.0)
    a.set_xlabel("True conservation of the importance ranking, ρ$_{true}$")
    a.set_ylabel("C2 (Spearman)")
    a.set_title("a   Agreement returned by C2 at each true degree of conservation", loc="left", fontsize=9, fontweight="bold")
    h, lab_ = a.get_legend_handles_labels()
    order = sorted(range(len(lab_)), key=lambda i: (0 if "(×1)" in lab_[i] else 1, i))
    a.legend([h[i] for i in order], [lab_[i] for i in order], fontsize=7, loc="upper left", frameon=False, handlelength=2.6)
    # b: relative likelihood
    for j, w in enumerate(WORLDS):
        col, mk, ls = WSTY[w]
        G, rho = groups_of(w, 1)
        e = LIK[w]["spearman"]["N"]
        b.plot(rho, e["rel"], color=col, marker=mk, ms=3.6, lw=1.1, ls=ls, label=WLAB[w])
        y = -0.07 - 0.07 * j
        b.plot([e["lo"], e["hi"]], [y, y], color=col, lw=3, solid_capstyle="butt")
    b.axhline(1 / 8, color="#999999", ls=(0, (2, 2)), lw=0.8)
    b.text(0.0, 1 / 8 + 0.02, "1/8", color=MUTED, fontsize=7.5)
    b.text(0.5, -0.29, "bars: 1/8 likelihood intervals", ha="center", fontsize=7, color=MUTED)
    b.set_ylim(-0.33, 1.08); b.set_xlim(-0.03, 1.03)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_xlabel("ρ$_{true}$"); b.set_ylabel("Relative likelihood of C2 = %.3f" % REAL["C2"]["spearman"])
    b.set_title("b   Degrees of conservation compatible\n     with the observed C2", loc="left", fontsize=9, fontweight="bold")
    b.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1)
    # c: design
    ev = [DES[k]["eA"] for k in KS]
    y1 = [DES[k]["p99"] for k in KS]; y2 = [DES[k]["excl"] for k in KS]
    c.plot(ev, y1, color=RAMP[1], marker="o", ms=4, lw=1.4, label="C2 above the 99th-percentile floor")
    c.plot(ev, y2, color=RAMP[4], marker="s", ms=4, lw=1.4, ls="--", label="1/8 likelihood interval\nexcludes ρ$_{true}$ ≤ 0.6")
    box = dict(fc="white", ec="none", pad=0.6)
    for j, (x_, a1, a2) in enumerate(zip(ev, y1, y2)):
        c.annotate("%.2f" % a1, (x_, a1), xytext=(0, 6) if j else (0, -12), textcoords="offset points", ha="center", fontsize=6.8,
                   color=INK, bbox=box)
        c.annotate("%.2f" % a2, (x_, a2), xytext=(7, -9), textcoords="offset points", ha="left", fontsize=6.8, color=INK, bbox=box)
    c.axhline(0.8, color="#999999", ls=(0, (2, 2)), lw=0.8)
    c.set_xscale("log"); c.minorticks_off(); c.set_xticks(ev)
    c.set_xticklabels(["%d/%d\n×%d" % (round(DES[k]["eA"]), round(DES[k]["eB"]), k) for k in KS], fontsize=7)
    c.set_ylim(-0.02, 1.1); c.set_xlim(ev[0] / 1.35, ev[-1] * 1.35)
    c.set_xlabel("Events per database (development/external)")
    c.set_ylabel("Probability under full conservation")
    c.set_title("c   Events needed for a decisive\n     comparison", loc="left", fontsize=9, fontweight="bold")
    c.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, ncol=1)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


os.makedirs(FIGDIR, exist_ok=True)
FIG = os.path.join(FIGDIR, "FigS3_1_simulation.png")
figure(FIG)

# ------------------------------------------------------------------ document
af = AF()
af.title("Additional file 3. Ground-truth simulation",
         "What the cross-database comparison of SHAP importance rankings (C2) can resolve at the size of this study: a simulation "
         "planned and reported with the ADEMP structure (aims, data-generating mechanisms, estimands, methods, performance measures).")

af.h1("Summary")
af.para("Two synthetic databases with the sizes, prevalences and importance profiles of the two cohorts were generated with a known "
        "degree of conservation of the predictor–outcome mechanism, and the main-analysis code was applied to them unchanged. At the "
        "study size, the expected C2 rose from about 0 when importance was unrelated between the databases to %.3f when it was fully "
        "conserved, close to the reliability ceiling estimated from independent replicates (%.3f) but %d%% below the ceiling estimated "
        "from bootstrap pairs of one dataset (%.3f), the estimator that real data allow. The observed C2 of %.3f was compatible with every "
        "degree of conservation from none to full (1/8 likelihood interval %s) and therefore, by the reading rule fixed before the "
        "simulation was run on the final cohorts, indeterminate; the reading was not robust, because with block-correlated predictors "
        "the interval was %s and excluded full conservation. A comparison that excludes weak conservation (ρ_true ≤ 0.6) with 80%% "
        "probability when conservation is in fact full needs about four times the present number of events, some %d and %d per database."
        % (SC["primary"]["EC2"], SC["primary"]["ceil_tr"], round(100 * (1 - SC["primary"]["r_bp"])), SC["primary"]["ceil_bp"],
           REAL["C2"]["spearman"], lis(LIK["primary"]["spearman"]["N"]), lis(LIK["correlated"]["spearman"]["N"]),
           round(DES[4]["eA"], -1), round(DES[4]["eB"], -1)))

rows = [
    ["Aims", "(1) Does C2 recover a known degree of conservation of predictor importance between two databases, and how does its "
             "expectation under full conservation compare with the reliability ceilings used to read it? (2) Which degrees of "
             "conservation are compatible with the observed C2 (%.3f)? (3) How many events per database does a decisive comparison "
             "need?" % REAL["C2"]["spearman"]],
    ["Data-generating mechanisms", "Two databases, A (development, MIMIC-IV-like) and B (external, eICU-CRD-like), each with 28 Gaussian "
                                   "predictors and an outcome from an additive logistic model, with the sizes (%d and %d stays) and "
                                   "prevalences (%.2f%% and %.2f%%) of the two cohorts. Coefficient magnitudes follow the shapes of the "
                                   "observed importance profiles; conservation is set by ρ_true, the rank correlation between the two "
                                   "databases' coefficient magnitudes (11 levels, 0 to 1). Factors: event count (1, 2, 4 and 8 times "
                                   "the study size) and three worlds (primary; block-correlated predictors; calibrated to "
                                   "discrimination instead of reliability)."
                                   % (REAL["nA"], REAL["nB"], 100 * REAL["eA"] / REAL["nA"], 100 * REAL["eB"] / REAL["nB"])],
    ["Estimands", "ρ_true itself (the truth against which C2 is read) and, as reference quantities, the reliability of each importance "
                  "profile at full size and the expected C2 under full conservation."],
    ["Methods", "The main-analysis code, unchanged: XGBoost with the primary configuration, path-dependent TreeSHAP, mean |SHAP| profiles "
                "composed at the external prevalence, C2 between the A-trained model scored on B and a 5-fold cross-fitted B model; "
                "C1, RBO and top-5 Jaccard recorded alongside; reliabilities from full-size bootstrap pairs (the real-data estimator) "
                "and, in simulation only, from independent replicate databases."],
    ["Performance measures", "Mean and SD of C2 by ρ_true with Monte Carlo standard errors; probability of a C2 at or below the "
                             "observed value under full conservation (Wilson 95% CI); likelihood of the observed C2 across ρ_true and its "
                             "1/8 likelihood interval; by event count, the probabilities under full conservation that C2 exceeds the "
                             "99th-percentile chance floor and that the 1/8 likelihood interval excludes ρ_true ≤ 0.6."],
]
af.table("**Table S3.1** Simulation design (ADEMP)", ["Element", "Content"], rows, widths=[1.4, 6], size=9)

af.h1("Data-generating mechanisms")
af.bullets([
    "**Predictors.** X ~ N(μ, Σ) with 28 predictors of unit variance. Σ = I in the primary world; in the correlated world the "
    "predictors form seven blocks of four with a within-block correlation of 0.45. The synthetic columns carry the names of the 28 "
    "real predictors, so the estimator runs exactly as in the main analysis, but no real data are used.",
    "**Outcome.** y ~ Bernoulli(expit(α + Xβ)). In database A, |β_A| has the shape of the observed S_M profile (the fitted model's "
    "mean |SHAP| on MIMIC-IV, sorted and rescaled to unit root mean square) multiplied by a signal scale s_A, and μ = 0. In database B, "
    "|β_B| has the shape of the observed S_E profile (the independently trained eICU-CRD model) times s_B, and each predictor's mean is "
    "shifted by minus the standardised mean difference of the real predictor at the same S_M rank (Table 1 of the manuscript), so "
    "that B differs from A in case mix as the real databases do. The signs of the coefficients were drawn once and are shared by A and "
    "B, so the direction of every effect is conserved; only the magnitudes, and hence the importance ranking, differ. Intercepts were "
    "found by bisection to reproduce the two prevalences.",
    "**Conservation.** The B magnitudes were assigned to predictors through a Gaussian copula with the A ranking, searching 30 copula "
    "correlations × 60 draws for the assignment whose Spearman correlation with |β_A| was closest to each target ρ_true = 0, 0.1, …, 1 "
    "(realised values within %.4f of the targets). For an additive logistic model with unit-variance predictors, the true mean |SHAP| "
    "of a predictor on the log-odds scale is proportional to |β|, so ρ_true is the rank correlation between the two databases' true "
    "importance rankings." % dev,
    "**Signal strength.** The scales s_A and s_B decide how noisy the importance profiles are and were therefore calibrated to the "
    "study: in the primary and correlated worlds by bisection (8 steps; 4 simulated studies × 10 bootstrap pairs per step) so that the "
    "simulated full-size bootstrap-pair reliabilities, computed with the real-data estimator, matched the observed values (%.3f for the "
    "MIMIC-trained profile on eICU-CRD and %.3f for the cross-fitted eICU-CRD profile); in the world calibrated to discrimination, so "
    "that an XGBoost model trained on 80%% of a full-size sample reached the observed MIMIC-IV out-of-fold AUROC (%.3f) and the "
    "cross-fitted AUROC of the independently trained eICU-CRD model (%.3f) on 40,000 test draws. The calibrated scales were "
    "%s." % (REAL["relA"], REAL["relB"], REAL["aucA"], REAL["aucB"],
             "; ".join("%s, s_A %.3f and s_B %.3f" % (WLAB[w].lower(), SC[w]["sA"], SC[w]["sB"]) for w in WORLDS)),
    "**Event count.** The sizes of both databases were multiplied by k = 1, 2, 4 and 8 in the primary world (about %s events "
    "per database); the sensitivity worlds were run at the study size. A limit check at k = 32 (about %d and %d events) used two "
    "replicates per level." % (", ".join("%d/%d" % (round(DES[k]["eA"]), round(DES[k]["eB"])) for k in KS),
                               round(d[d.variant == "primary_limit"].events_A.mean()), round(d[d.variant == "primary_limit"].events_B.mean())),
])

af.h1("Estimands and methods")
af.bullets([
    "**Truth.** ρ_true. C2 is an estimate of agreement between two estimated rankings, so even under full conservation its expectation "
    "is below 1 by an amount that depends on the reliability of each ranking; the simulation measures that expectation directly.",
    "**Estimator.** In each replicate, A and B were drawn; an XGBoost model with the primary configuration was trained on A and its "
    "path-dependent TreeSHAP values were computed on A and on B (S_A, S_AB); a second model of the same configuration produced "
    "cross-fitted SHAP values on B (5 folds; S_B). Profiles were composed at the B prevalence (%.2f%%; all events kept, non-events "
    "subsampled, 20 subsamples). C1 = Spearman(S_A, S_AB) and C2 = Spearman(S_AB, S_B), with RBO (persistence 0.9) and top-5 Jaccard "
    "recorded for both. These are the functions of the main analysis, imported, not re-implemented." % (100 * REAL["eB"] / REAL["nB"]),
    "**Reliabilities under full conservation.** (i) Bootstrap pairs: in each of 8 simulated studies, 25 pairs of full-size bootstrap "
    "refits were scored exactly as in the real analysis. (ii) Independent replicates, possible only in simulation: two independent A "
    "databases gave two models scored on one B database, and two independent B databases gave two cross-fitted profiles (100 replicate "
    "pairs at the study size, 40 at larger sizes, 60 in the sensitivity worlds). Ceilings are geometric means of the median "
    "reliabilities, as in the main analysis.",
    "**Likelihood.** For each ρ_true level, the simulated sampling distribution of C2 was approximated by a normal distribution with "
    "the simulated mean and SD (a Gaussian kernel density with Silverman's bandwidth as a check); the log-likelihood of the observed C2 "
    "was interpolated linearly between levels on a grid of 2001 points, and the 1/8 likelihood interval is the set of ρ_true whose "
    "likelihood is at least 1/8 of the maximum [Royall 1997]. The same was done for RBO; the top-5 Jaccard index takes too few values "
    "for a likelihood, so only the probability of the observed value or lower is given.",
    "**Design read-outs.** For each event count, under full conservation, the proportion of replicates with C2 above the 95th- and "
    "99th-percentile chance floors (%.3f and %.3f for 28 predictors), and the proportion whose own 1/8 likelihood interval, computed "
    "against the simulated distributions at that event count, excludes every ρ_true ≤ 0.6." % FLOOR["spearman"],
    "**Replicates and Monte Carlo error.** At the study size in the primary world, 500 replicates per level and 1000 under full "
    "conservation (%d); at k = 2, 4 and 8, 200 per level (%d each); in each sensitivity world, 300 per level (%d each). The Monte Carlo "
    "standard error of a mean C2 was at most %.3f at the study size and %.3f elsewhere; that of the probability of the observed value "
    "under full conservation is given by its Wilson interval. Each replicate has its own seed derived from a fixed master seed, and "
    "completed cells were checkpointed, so the run is reproducible and resumable."
    % (NREP[("primary", 1)], NREP[("primary", 2)], NREP[("correlated", 1)], mcse_k1, mcse_other),
])

af.h1("Reading rule, fixed before the simulation was run on the final cohorts")
af.para("The observed C2 (Spearman, primary world) would be read from its 1/8 likelihood interval for ρ_true: (a) if the interval "
        "included full conservation and extended to ρ_true ≤ 0.6, the comparison was indeterminate at this size (compatible with "
        "full and with substantially weaker conservation); (b) if it included 1 but lay above 0.6, the data were compatible with full "
        "or near-full conservation; (c) if it excluded 1, agreement was lower than full conservation produces at this size. The "
        "probability of a C2 at or below the observed value under full conservation was to be reported descriptively, the reading was "
        "to be called robust only if both sensitivity worlds gave the same category, and the interval at the median of the 30 seed "
        "values of the observed C2 was to be reported as a sensitivity reading.")

af.h1("Results")
af.h2("Calibration to the study")
rows = []
q = lambda w, key, f="%.3f": f % SC[w][key]
rows.append(["Signal scale, A / B", "–"] + ["%.3f / %.3f" % (SC[w]["sA"], SC[w]["sB"]) for w in WORLDS])
rows.append(["AUROC, development model out of fold", "%.3f" % REAL["aucA"]] + [q(w, "aucA") for w in WORLDS])
rows.append(["AUROC, external model cross-fitted", "%.3f" % REAL["aucB"]] + [q(w, "aucB") for w in WORLDS])
rows.append(["AUROC, development model on the external data", "%.3f" % REAL["auc_tr"]] + [q(w, "auc_tr") for w in WORLDS])
rows.append(["C1 (fitted model scored on both databases)", "%.3f" % REAL["C1"]] + [q(w, "C1") for w in WORLDS])
rows.append(["R1 (structural ceiling of C1)", "%.3f" % REAL["R1"]] + [q(w, "R1") for w in WORLDS])
rows.append(["Reliability, development-model profile on B: bootstrap pairs", "%.3f" % REAL["relA"]] + [q(w, "bpA") for w in WORLDS])
rows.append(["Reliability, external-model profile: bootstrap pairs", "%.3f" % REAL["relB"]] + [q(w, "bpB") for w in WORLDS])
rows.append(["Reliability, development-model profile on B: independent replicates", "–"] + [q(w, "trA") for w in WORLDS])
rows.append(["Reliability, external-model profile: independent replicates", "–"] + [q(w, "trB") for w in WORLDS])
rows.append("§Under full conservation (ρ_true = 1), study size")
rows.append(["Expected C2", "–"] + [q(w, "EC2") for w in WORLDS])
rows.append(["Ceiling from bootstrap pairs (expected C2 / ceiling)", "%.3f" % CEIL_STUDY] +
            ["%.3f (%.2f)" % (SC[w]["ceil_bp"], SC[w]["r_bp"]) for w in WORLDS])
rows.append(["Ceiling from independent replicates (expected C2 / ceiling)", "–"] +
            ["%.3f (%.2f)" % (SC[w]["ceil_tr"], SC[w]["r_tr"]) for w in WORLDS])
af.table("**Table S3.2** Simulated worlds against the study (ρ_true = 1, study size)",
         ["Quantity", "Study", WLAB["primary"], WLAB["correlated"], WLAB["auc_calibrated"]], rows, widths=[3.6, 0.9, 1.1, 1.3, 1.5],
         size=8.5,
         notes=["AUROCs are means of 30 simulated studies; reliabilities are medians (bootstrap pairs: medians of the per-study "
                "medians of 8 studies × 25 pairs). In the primary world the external model discriminated better than the real one "
                "(%.3f against %.3f), which the world calibrated to discrimination corrects at the cost of a lower external reliability. "
                "The study's ceiling is the geometric mean of its two bootstrap-pair reliabilities." % (SC["primary"]["aucB"], REAL["aucB"])])

below = sorted(round(100 * (1 - SC[w]["r_bp"])) for w in WORLDS)
af.para("Under full conservation the expected C2 matched the ceiling estimated from independent replicates in all three worlds "
        "(ratios %s), whereas it was %d–%d%% below the ceiling estimated from bootstrap pairs of one dataset (%s in the primary world): "
        "two bootstrap resamples of one dataset are drawn from the same observations (about 40%% of them appear in both), so their "
        "profiles agree more than profiles from two independent databases would. The ceiling reported for the study (%.3f) is of the "
        "bootstrap-pair kind and is therefore optimistic as a benchmark for C2."
        % (", ".join("%.2f" % SC[w]["r_tr"] for w in WORLDS), below[0], below[-1],
           "%d%%" % round(100 * (1 - SC["primary"]["r_bp"])), CEIL_STUDY))

af.h2("Recovery of known conservation")
rows = []
for r in [round(0.1 * i, 1) for i in range(11)]:
    rows.append(["%.1f" % r] + [cell("primary", k, r) for k in KS] +
                [cell("primary_limit", 32, r, "%.3f")] + [cell(w, 1, r) for w in ("correlated", "auc_calibrated")])
af.table("**Table S3.3** Mean (SD) of C2 (Spearman) by true conservation, event count and world",
         ["ρ_true", "Primary ×1", "Primary ×2", "Primary ×4", "Primary ×8", "Primary ×32", "Correlated ×1", "Discrimination ×1"],
         rows, widths=[0.7, 1.25, 1.25, 1.25, 1.25, 0.95, 1.25, 1.35], size=8,
         notes=["×k: database sizes multiplied by k (×1 = study size, about %d/%d events). Replicates per cell: %d (1000 at ρ_true = 1) "
                "at ×1 in the primary world, %d at ×2, ×4 and ×8, %d in the sensitivity worlds and 2 at ×32 (mean only; a limit check). "
                "Monte Carlo standard error of a mean at most %.3f." % (round(DES[1]["eA"]), round(DES[1]["eB"]),
                                                                       cellv("primary", 1, 0.5, "n"), cellv("primary", 2, 0.5, "n"),
                                                                       cellv("correlated", 1, 0.5, "n"), max(mcse_k1, mcse_other))])

rows = []
for r in [round(0.1 * i, 1) for i in range(11)]:
    rows.append(["%.1f" % r, "%.3f" % cellv("primary", 1, r, "rbo"), "%.3f" % cellv("primary", 1, r, "j5"), "%.3f" % cellv("primary", 1, r, "c1"),
                 "%.3f" % cellv("primary", 1, r, "auc")] + ["%.3f" % cellv(w, 1, r, "p99") for w in WORLDS])
af.table("**Table S3.4** Study size: other agreement metrics, transported discrimination, and the probability that C2 exceeds the "
         "99th-percentile chance floor (%.3f)" % FLOOR["spearman"][1],
         ["ρ_true", "Mean C2 RBO", "Mean C2 top-5 Jaccard", "Mean C1", "AUROC of the A model on B", "P(C2 > floor), primary",
          "P(C2 > floor), correlated", "P(C2 > floor), discrimination"],
         rows, widths=[0.7, 1.0, 1.1, 0.9, 1.1, 1.15, 1.2, 1.3], size=8,
         notes=["First four data columns: primary world. With no conservation (ρ_true = 0) C2 exceeded the 99th-percentile floor in "
                "%.1f%% (primary), %.1f%% (correlated) and %.1f%% (discrimination) of replicates and the 95th-percentile floor in "
                "%.1f%%, %.1f%% and %.1f%%: the permutation floors held their nominal level with independent predictors but not with "
                "block-correlated ones, in which correlated predictors share importance in both models."
                % tuple([100 * cellv(w, 1, 0.0, "p99") for w in WORLDS] + [100 * cellv(w, 1, 0.0, "p95") for w in WORLDS])])

af.para("Mean C2 stayed below 0.1 up to ρ_true = 0.4 and then rose steeply, so C2 separates weak from strong conservation but is "
        "compressed far below the identity line at the study size; quadrupling or octupling the events raised the expected C2 under "
        "full conservation to %.3f and %.3f. Mean C1 was %.3f–%.3f at every level of conservation, as in the real data: agreement of one "
        "fitted model scored on two databases carries no information about conservation."
        % (DES[4]["mean"], DES[8]["mean"], cells[(cells.variant == "primary") & (cells.k == 1)].c1.min(),
           cells[(cells.variant == "primary") & (cells.k == 1)].c1.max()))

af.h2("Degrees of conservation compatible with the observed C2")
rows = []
for w in WORLDS:
    for met, lab in (("spearman", "Spearman"), ("rbo", "RBO (not interpreted)"), ("jaccard5", "Top-5 Jaccard")):
        e = LIK[w][met]
        base = [WLAB[w] if met == "spearman" else "", lab, "%.3f" % REAL["C2"][met],
                "%.3f (%.3f–%.3f)" % (e["p"], e["w"][0], e["w"][1])]
        if met == "jaccard5":
            rows.append(base + ["–", "–", "–", "–"])
        else:
            rows.append(base + ["%.2f" % e["N"]["hat"], "%.2f" % e["N"]["rel"][-1], lis(e["N"]), lis(e["K"])])
af.table("**Table S3.5** Compatibility of the observed agreement with each degree of conservation (study size)",
         ["World", "Metric", "Observed", "P(value ≤ observed | ρ_true = 1) (Wilson 95% CI)", "Maximum-likelihood ρ_true",
          "Relative likelihood at ρ_true = 1", "1/8 likelihood interval", "Same, kernel density"],
         rows, widths=[1.3, 1.15, 0.85, 1.6, 0.95, 0.95, 0.95, 0.95], size=8,
         notes=["Replicates under full conservation: %d (primary) and %d (each sensitivity world). RBO and top-5 Jaccard are not "
                "interpreted because the worlds were calibrated on the Spearman reliabilities and their top-weighted agreement under full "
                "conservation (mean C2 RBO %.2f–%.2f, top-5 Jaccard %.2f–%.2f) exceeds the real ceilings for these metrics (%.3f and "
                "%.3f), so their likelihoods are miscalibrated."
                % (LIK["primary"]["spearman"]["n"], LIK["correlated"]["spearman"]["n"],
                   min(cellv(w, 1, 1.0, "rbo") for w in WORLDS), max(cellv(w, 1, 1.0, "rbo") for w in WORLDS),
                   min(cellv(w, 1, 1.0, "j5") for w in WORLDS), max(cellv(w, 1, 1.0, "j5") for w in WORLDS), CEIL_RBO, CEIL_J5)])

e = LIK["primary"]["spearman"]
af.para("**Reading by the pre-specified rule.** In the primary world the likelihood of the observed C2 (%.3f) peaked at ρ_true = %.1f but "
        "was flat: full conservation retained %.2f of the maximum likelihood, and the 1/8 likelihood interval spanned %s. By the rule the "
        "comparison is indeterminate at this size. A value this low or lower occurred in %.1f%% of studies with fully conserved "
        "importance (95%% CI %.1f–%.1f%%). With calibration to discrimination the interval was again %s (probability %.1f%%), but with "
        "block-correlated predictors it was %s and excluded full conservation (probability %.1f%%), so the reading is not robust to the "
        "correlation structure of the predictors and is reported as such."
        % (REAL["C2"]["spearman"], e["N"]["hat"], e["N"]["rel"][-1], lis(e["N"]), 100 * e["p"], 100 * e["w"][0], 100 * e["w"][1],
           lis(LIK["auc_calibrated"]["spearman"]["N"]), 100 * LIK["auc_calibrated"]["spearman"]["p"],
           lis(LIK["correlated"]["spearman"]["N"]), 100 * LIK["correlated"]["spearman"]["p"]))

rows = []
for lab, key, val in (("Lowest seed", "min", SEED["min"]), ("First quartile", "q1", SEED["q1"]), ("Primary estimate", "obs", REAL["C2"]["spearman"]),
                      ("Median", "median", SEED["median"]), ("Third quartile", "q3", SEED["q3"]), ("Highest seed", "max", SEED["max"])):
    rows.append([lab, "%.3f" % val] + ["%s (%.2f)" % (lis(SEEDLI[w][key]), SEEDLI[w][key]["hat"]) for w in WORLDS])
af.table("**Table S3.6** Dependence of the reading on the random seed of the observed C2: 1/8 likelihood interval (maximum-likelihood "
         "ρ_true) at the distribution of the full-data C2 over 30 seeds",
         ["Observed C2 taken at", "C2", WLAB["primary"], WLAB["correlated"], WLAB["auc_calibrated"]], rows,
         widths=[1.7, 0.7, 1.6, 1.7, 1.8], size=8.5,
         notes=["Approximate: the simulated distributions are those of single-seed estimates, so a seed-averaged C2 is not exactly on the "
                "scale of the likelihood."])
af.para("The seed of the observed C2 alone moved the primary-world interval from %s, which just excludes full conservation "
        "(reading c), to %s, which excludes conservation below %.2f but not weak conservation (reading a); at the median of the seed "
        "distribution it was %s (reading a). No seed value gave reading b."
        % (lis(SEEDLI["primary"]["min"]), lis(SEEDLI["primary"]["max"]), SEEDLI["primary"]["max"]["lo"], lis(SEEDLI["primary"]["median"])))
assert SEEDLI["primary"]["min"]["hi"] < 0.995 and SEEDLI["primary"]["max"]["lo"] <= 0.6 and SEEDLI["primary"]["median"]["hi"] > 0.999

af.h2("Events needed for a decisive comparison")
rows = []
for k in KS:
    x = DES[k]
    rows.append(["×%d" % k, "%d / %d" % (round(x["eA"]), round(x["eB"])), "%.3f (%.3f)" % (x["mean"], x["sd"]), "%.3f" % CEIL_TR[k],
                 "%.2f" % x["p95"], "%.2f" % x["p99"], "%.2f" % x["excl"], lis(x["med"])])
af.table("**Table S3.7** Operating characteristics under full conservation by event count (primary world)",
         ["Size", "Events, A / B", "Mean (SD) of C2", "Ceiling, independent replicates", "P(C2 > 95th-percentile floor)",
          "P(C2 > 99th-percentile floor)", "P(1/8 interval excludes ρ_true ≤ 0.6)", "1/8 interval at the median C2"],
         rows, widths=[0.6, 1.1, 1.1, 1.1, 1.05, 1.05, 1.15, 1.05], size=8,
         notes=["Each replicate's 1/8 likelihood interval was computed against the simulated distributions at the same event count "
                "(%d replicates under full conservation at ×1, %d at the other sizes)." % (DES[1]["n"], DES[2]["n"])])
af.para("At the study size a fully conserved importance ranking produced a C2 above the 99th-percentile floor in only %d%% of studies, "
        "and a likelihood interval that excluded weak conservation in %d%%. Both probabilities rose with the number of events; the "
        "interval at the median simulated C2 excluded ρ_true ≤ 0.6 from twice the study size, and 80%% of studies achieved this at "
        "four times the study size (about %d/%d events per database)."
        % (round(100 * DES[1]["p99"]), round(100 * DES[1]["excl"]), round(DES[4]["eA"]), round(DES[4]["eB"])))

af.figure(FIG, "**Figure S3.1** (a) Mean C2 by true conservation (error bars: ±1 SD at the study size) for four event counts in the "
               "primary world and at the study size in the two sensitivity worlds; grey band, 95th–99th-percentile chance floors for 28 "
               "predictors. (b) Relative likelihood of the observed C2 across true conservation in the three worlds, with 1/8 "
               "likelihood intervals (bars, from top: primary, correlated, discrimination). (c) Probabilities under full conservation that C2 exceeds the 99th-percentile floor and "
               "that the 1/8 likelihood interval excludes ρ_true ≤ 0.6, by event count (development/external events, multiple of the "
               "study size).", width_cm=15.5)

af.h1("Limitations of the simulation")
af.bullets([
    "The mechanism is a deliberately simple caricature: Gaussian predictors, an additive logistic outcome without interactions or "
    "non-linearity, no missing values, no clustering by hospital, and case-mix differences limited to mean shifts. Real predictors are "
    "skewed, partly missing and correlated in ways that, as the correlated world shows, change both the floors' false-positive rate and "
    "the reading.",
    "Conservation is varied only through the ranking of coefficient magnitudes; the directions of effects are conserved by "
    "construction, and partial conservation of functional form is not represented.",
    "The magnitude shapes were taken from the observed profiles, which are themselves noisy estimates; the S_E shape in particular is "
    "flatter than the true eICU-CRD profile is likely to be.",
    "Signal scales were calibrated with Monte Carlo error (in the primary world the simulated bootstrap-pair reliabilities were %.3f "
    "and %.3f against targets of %.3f and %.3f), and no world matched the study on reliability and discrimination at once."
    % (SC["primary"]["bpA"], SC["primary"]["bpB"], REAL["relA"], REAL["relB"]),
    "The event requirement therefore applies to this design (28 predictors, this configuration, these profile shapes and these "
    "prevalences); it indicates an order of magnitude rather than a sample-size calculation for other studies.",
])

af.h1("Code and reproduction")
af.para("rev_40_simulation.py (MD5 f8325cbb…) imports the estimator from the main-analysis modules (rev_common.py, "
        "rev_20_framework.py) and reads only aggregate outputs of the main analysis (importance profiles, standardised mean differences, "
        "performance and reference levels). It writes only synthetic results: one row per simulated study (sim_raw.csv), the reliability "
        "and discrimination checks, a text summary and the figure. Run from the repository root:")
p = af.para("conda run -n extub python rev_40_simulation.py --datadir v8 --realdir rev_results_v8 --outdir rev_results_v8/sim --jobs 8", size=9)
af.para("The tables and Figure S3.1 of this file were produced from sim_raw.csv and the run's summary by af3.py (folder "
        "additional_files of the code archive), "
        "which recomputes every likelihood and probability with the read-out functions of rev_40 and stops if any value differs from "
        "the run's own summary. Both scripts are in the code archive (see Availability of data and materials).")
af.save(OUT)
print("written", OUT)
