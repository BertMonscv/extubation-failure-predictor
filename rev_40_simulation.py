"""Ground-truth simulation for the reference-anchored cross-database SHAP framework (revision of
Additional file 3).

Question: when the predictor-outcome mechanism of a cardiac-surgery extubation-failure model is
conserved to a KNOWN degree between two databases, what does the C2 comparison of the main
analysis return; which degrees of conservation are compatible with the observed C2; and how many
events per database does a decisive comparison need?

The estimator is the main-analysis code itself (rev_common / rev_20_framework): XGBoost with the
primary configuration, path-dependent TreeSHAP from xgboost pred_contribs, mean |SHAP| profiles
composed to the target prevalence, C2 against a 5-fold cross-fitted target-database model,
reliabilities from pairs of full-size bootstrap refits. Nothing is re-implemented.

Data-generating mechanism (a transparent caricature, calibrated only with aggregate outputs):
  28 predictors, X ~ N(mu, Sigma) (Sigma = I, or block-equicorrelated in the correlated variant);
  y ~ Bernoulli(expit(alpha + X beta)).
  Source A (MIMIC-like): mu = 0, |beta_A| shaped like the observed S_M profile (sorted).
  Source B (eICU-like): mu_j = -SMD_j of the real predictor at the same S_M rank (Table 1),
                        |beta_B| shaped like the observed S_E profile and assigned to predictors
                        so that rho_true = Spearman(|beta_A|, |beta_B|) hits a grid 0, 0.1, ..., 1.
  Sizes and prevalences = the primary cohorts; event-count multipliers k = 1, 2, 4, 8.
  Signal scales: bisection so that an HP model trained on 80% of an A-sized (B-sized) sample reaches
  the real MIMIC pooled out-of-fold AUROC (the real cross-fitted AUROC of the independent eICU model,
  computed here from the analysis CSVs; aggregate only).

Outputs (synthetic data only; no patient-level data written): sim_raw.csv, sim_reliability.csv,
sim_results.json, summary_rev40.txt, sim_figure.png/pdf. Cells are checkpointed in <outdir>/cells,
so an interrupted run resumes where it stopped.

  caffeinate -i conda run -n extub python rev_40_simulation.py --datadir . --realdir rev_results \
      --outdir rev_results/sim --jobs 8
  (--quick: plumbing check in a few minutes)
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import rev_common as C
import rev_20_framework as F

warnings.filterwarnings("ignore")
P = len(C.FEATURES)
HP = C.PRIMARY_HP
METRICS = C.METRICS
MASTER = C.SEED + 400000


# ---------------------------------------------------------------- real-data anchors (aggregate)
def read_real(realdir, datadir, auc_b_own=None):
    rk = pd.read_csv(os.path.join(realdir, "importance_ranks_primary.csv"))
    t1 = pd.read_csv(os.path.join(realdir, "table1.csv"))
    fr = json.load(open(os.path.join(realdir, "framework_results.json")))["primary"]
    perf = pd.read_csv(os.path.join(realdir, "performance_primary.csv"))
    order = rk.sort_values("rank_S_M")
    names_arank = order["feature"].tolist()
    key = "feature" if "feature" in t1.columns else "variable"
    smd = {str(v): float(s) for v, s in zip(t1[key], t1["SMD"]) if str(v) in C.FEATURES}
    missing = [f for f in C.FEATURES if f not in smd]
    if missing:
        raise SystemExit("table1.csv lacks SMDs for %s (run rev_05_table1.py first)" % missing)
    pt, an = fr["point"]["all28"], fr["anchors"]["all28"]
    hp = C.PRIMARY_HP_NAME
    pm = perf.set_index("cohort")
    real = dict(
        names_arank=names_arank,
        shapeA=np.sort(rk["S_M"].to_numpy(float))[::-1],
        shapeB=np.sort(rk["S_E"].to_numpy(float))[::-1],
        shift_arank=np.array([-smd[f] for f in names_arank]),
        nA=int(pm.loc["MIMIC internal (pooled OOF)", "n"]), eA=int(pm.loc["MIMIC internal (pooled OOF)", "events"]),
        nB=int(pm.loc["eICU external", "n"]), eB=int(pm.loc["eICU external", "events"]),
        prev_target=float(fr["prevalence_target"]),
        auc_A=float(pm.loc["MIMIC internal (pooled OOF)", "auroc"]),
        auc_transfer=float(pm.loc["eICU external", "auroc"]),
        C1=pt["C1"]["spearman"], R1=an["R1"]["spearman"]["median"],
        C2={m: pt["C2"][m] for m in METRICS},
        relA={m: an[hp]["ME_boot_pair"][m]["median"] for m in METRICS},
        relB={m: an[hp]["E_boot_pair"][m]["median"] for m in METRICS},
        floor={m: an["floor"][m] for m in METRICS},
    )
    if auc_b_own is None:
        data = C.load_cohorts(datadir, "primary")
        Xe, ye = data["eicu"]["X"], data["eicu"]["y"]
        real["auc_B_own"] = float(roc_auc_score(ye, crossfit_pred(Xe, ye, HP, C.SEED + 7)))
    else:
        real["auc_B_own"] = float(auc_b_own)
    C.log("real anchors: n %d/%d events %d/%d; AUROC MIMIC OOF %.3f, eICU own (cross-fitted) %.3f, transfer %.3f"
          % (real["nA"], real["nB"], real["eA"], real["eB"], real["auc_A"], real["auc_B_own"], real["auc_transfer"]))
    return real


def crossfit_pred(X, y, hp, seed, n_splits=5):
    y = np.asarray(y); out = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        m = C.make_xgb(hp, seed, n_jobs=1).fit(X.iloc[tr], y[tr])
        out[te] = m.predict_proba(X.iloc[te])[:, 1]
    return out


# ---------------------------------------------------------------- mechanism
def block_cholesky(p, block, rho_w):
    S = np.eye(p); i = 0
    while i < p:
        b = min(block, p - i); S[i:i + b, i:i + b] = rho_w; np.fill_diagonal(S, 1.0); i += b
    return np.linalg.cholesky(S)


def draw(n, beta, icpt, mu, L, rng):
    Z = rng.standard_normal((n, P))
    X = (Z @ L.T if L is not None else Z) + mu
    y = (rng.random(n) < expit(icpt + X @ beta)).astype(int)
    return X, y


def calibrate_intercept(beta, prev, mu, L, n=400_000, seed=1):
    lin = draw(n, beta, 0.0, mu, L, np.random.default_rng(seed))[0] @ beta
    lo, hi = -40.0, 40.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expit(mid + lin).mean() < prev else (lo, mid)
    return 0.5 * (lo + hi)


def unit_rms(v):
    v = np.asarray(v, float)
    return v / np.sqrt(np.mean(v ** 2))


def magnitudes_for_level(uA, uB, target, seed):
    """Assign B's magnitudes to predictors so that Spearman(|beta_A|, |beta_B|) is close to target.
    Predictors are indexed in A-rank order (0 = most important in A)."""
    zA = norm.ppf((P - np.arange(P)) / (P + 1.0))
    if target >= 0.999:
        return uB.copy(), float(spearmanr(uA, uB).correlation)
    best = None
    rng = np.random.default_rng(seed)
    for rl in np.linspace(max(0.0, target - 0.30), min(0.999, target + 0.35), 30):
        for _ in range(60):
            zB = rl * zA + np.sqrt(1 - rl ** 2) * rng.standard_normal(P)
            mag = np.empty(P); mag[np.argsort(-zB)] = uB
            rt = spearmanr(uA, mag).correlation
            if best is None or abs(rt - target) < best[0]:
                best = (abs(rt - target), mag, rt)
    return best[1], float(best[2])


class World:
    """Mechanism for one variant. Internally A-rank order; data frames in C.FEATURES order.
    Scales are set by calibrate_auc() (discrimination) or calibrate_rel() (bootstrap-pair reliability)."""

    def __init__(self, real, grid, rho_w=0.0, block=4, seed=MASTER):
        rng = np.random.default_rng(seed)
        self.perm = np.array([real["names_arank"].index(f) for f in C.FEATURES])
        self.signs = rng.choice([-1.0, 1.0], P)
        self.uA, self.uB = unit_rms(real["shapeA"]), unit_rms(real["shapeB"])
        self.muB = real["shift_arank"]
        self.L = block_cholesky(P, block, rho_w) if rho_w > 0 else None
        self.prevA, self.prevB = real["eA"] / real["nA"], real["eB"] / real["nB"]
        self.nA, self.nB, self.prev_t = real["nA"], real["nB"], real["prev_target"]
        self.levels = [magnitudes_for_level(self.uA, self.uB, g, seed + 17 * i) for i, g in enumerate(grid)]
        self.rho_true = [r for _, r in self.levels]
        self.true_rank = []
        for mag, _ in self.levels:
            a = np.abs(self.uA)[self.perm] + 1e-12 * np.arange(P)[::-1][self.perm]
            self.true_rank.append(C.rank_metrics(a, np.abs(mag)[self.perm], C.FEATURES))
        self.sA = self.sB = None
        self.calibration = {}

    def set_scales(self, sA, sB):
        self.sA, self.sB = float(sA), float(sB)
        self.betaA = self.sA * self.uA * self.signs
        self.icA = calibrate_intercept(self.betaA, self.prevA, 0.0, self.L)
        self.betaB = [self.sB * mag * self.signs for mag, _ in self.levels]
        self.icB = [calibrate_intercept(b, self.prevB, self.muB, self.L) for b in self.betaB]

    # -- calibration to discrimination (serial)
    def _auc_at(self, which, s, reps):
        out = []
        for r in range(reps):
            rng = np.random.default_rng(MASTER + 999 + r)
            if which == "A":
                beta, mu, prev, n = s * self.uA * self.signs, 0.0, self.prevA, self.nA
            else:
                beta, mu, prev, n = s * self.uB * self.signs, self.muB, self.prevB, self.nB
            ic = calibrate_intercept(beta, prev, mu, self.L, n=100_000, seed=3)
            Xtr, ytr = draw(int(round(0.8 * n)), beta, ic, mu, self.L, rng)
            Xte, yte = draw(40_000, beta, ic, mu, self.L, rng)
            m = C.make_xgb(HP, MASTER + r, n_jobs=1).fit(self.df(Xtr), ytr)
            out.append(roc_auc_score(yte, m.predict_proba(self.df(Xte))[:, 1]))
        return float(np.mean(out))

    def calibrate_auc(self, auc_A, auc_B, reps=4, iters=11):
        sc = {}
        for which, target in (("A", auc_A), ("B", auc_B)):
            lo, hi = 0.05, 4.0
            for _ in range(iters):
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if self._auc_at(which, mid, reps) < target else (lo, mid)
            sc[which] = float(np.sqrt(lo * hi))
            C.log("  AUROC calibration: scale %s = %.3f (target AUROC %.3f)" % (which, sc[which], target))
        self.calibration["auc"] = dict(scale_A=sc["A"], scale_B=sc["B"], target_A=auc_A, target_B=auc_B)
        self.set_scales(sc["A"], sc["B"])

    # -- calibration to the real-data reliability estimator (parallel)
    def calibrate_rel(self, rel_A, rel_B, jobs, studies=3, pairs=8, iters=8, lo0=0.05, hi0=1.5):
        sB_eval = self.sB if self.sB is not None else 0.2
        bB_eval = sB_eval * self.uB * self.signs
        icB_eval = calibrate_intercept(bB_eval, self.prevB, self.muB, self.L, n=100_000, seed=5)
        seeds = [(MASTER + 8_000_000 + 1000 * st, MASTER + 9_000_000 + 1000 * st + j) for st in range(studies) for j in range(pairs)]
        sc, trace = {}, {}
        for which, target in (("A", rel_A), ("B", rel_B)):
            lo, hi = lo0, hi0; trace[which] = []
            for _ in range(iters):
                mid = float(np.sqrt(lo * hi))
                if which == "A":
                    bA = mid * self.uA * self.signs; icA = calibrate_intercept(bA, self.prevA, 0.0, self.L, n=100_000, seed=5)
                    args = (bA, icA, bB_eval, icB_eval)
                else:
                    bB = mid * self.uB * self.signs; icB = calibrate_intercept(bB, self.prevB, self.muB, self.L, n=100_000, seed=5)
                    bA = (self.sA or 0.2) * self.uA * self.signs
                    args = (bA, calibrate_intercept(bA, self.prevA, 0.0, self.L, n=100_000, seed=5), bB, icB)
                vals = Parallel(n_jobs=jobs, prefer="processes")(
                    delayed(rel_pair_task)(which, *args, self.muB, self.L, self.perm, self.nA, self.nB, self.prev_t, st, pr)
                    for st, pr in seeds)
                med = float(np.median(vals)); trace[which].append((mid, med))
                lo, hi = (mid, hi) if med < target else (lo, mid)
            sc[which] = float(np.sqrt(lo * hi))
            C.log("  reliability calibration: scale %s = %.3f (target bootstrap-pair reliability %.3f; trace %s)"
                  % (which, sc[which], target, ", ".join("%.3f:%.3f" % t for t in trace[which])))
        self.calibration["reliability"] = dict(scale_A=sc["A"], scale_B=sc["B"], target_A=rel_A, target_B=rel_B, trace=trace)
        self.set_scales(sc["A"], sc["B"])

    def df(self, X):
        return pd.DataFrame(X[:, self.perm], columns=C.FEATURES)

    def draw_A(self, n, rng):
        return draw(n, self.betaA, self.icA, 0.0, self.L, rng)

    def draw_B(self, n, lev, rng):
        return draw(n, self.betaB[lev], self.icB[lev], self.muB, self.L, rng)


def rel_pair_task(which, bA, icA, bB, icB, muB, L, perm, nA, nB, prev_t, study_seed, pair_seed):
    """One bootstrap pair of the real-data reliability estimator in one simulated study (Spearman)."""
    rng = np.random.default_rng(study_seed)
    XA, yA = draw(nA, bA, icA, 0.0, L, rng); XB, yB = draw(nB, bB, icB, muB, L, rng)
    dA = pd.DataFrame(XA[:, perm], columns=C.FEATURES); dB = pd.DataFrame(XB[:, perm], columns=C.FEATURES)
    if which == "A":
        a = F.rep_me_boot_pair(dA, yA, dB, yB, HP, prev_t, pair_seed)
    else:
        a = F.rep_e_boot_pair(dB, yB, HP, prev_t, pair_seed)
    return C.rank_metrics(*a, C.FEATURES)["spearman"]


def rep_auc_check(world, seed):
    """Discrimination of the simulated world, measured like the real analysis (pooled 5-fold OOF)."""
    rng = np.random.default_rng(seed); lev = len(world.levels) - 1; s = seed % (2 ** 31)
    XA, yA = world.draw_A(world.nA, rng); XB, yB = world.draw_B(world.nB, lev, rng)
    dA, dB = world.df(XA), world.df(XB)
    m = C.make_xgb(HP, s, n_jobs=1).fit(dA, yA)
    return dict(auc_A_oof=float(roc_auc_score(yA, crossfit_pred(dA, yA, HP, s + 1))),
                auc_B_own_oof=float(roc_auc_score(yB, crossfit_pred(dB, yB, HP, s + 2))),
                auc_transfer=float(roc_auc_score(yB, m.predict_proba(dB)[:, 1])))


# ---------------------------------------------------------------- replicate workers
def profiles(world, XA, yA, XB, yB, seed, rng):
    dA, dB = world.df(XA), world.df(XB)
    m = C.make_xgb(HP, seed, n_jobs=1).fit(dA, yA)
    SA = C.composed_profile(np.abs(C.tree_shap(m, dA)), yA, world.prev_t, rng, F.N_REP_POINT)
    SAB = C.composed_profile(np.abs(C.tree_shap(m, dB)), yB, world.prev_t, rng, F.N_REP_POINT)
    SB = C.composed_profile(np.abs(F.crossfit_shap(dB, yB, HP, seed + 7)), yB, world.prev_t, rng, F.N_REP_POINT)
    return m, dA, dB, SA, SAB, SB


def rep_main(world, k, lev, seed):
    rng = np.random.default_rng(seed)
    XA, yA = world.draw_A(world.nA * k, rng)
    XB, yB = world.draw_B(world.nB * k, lev, rng)
    m, dA, dB, SA, SAB, SB = profiles(world, XA, yA, XB, yB, seed % (2 ** 31), rng)
    c1, c2 = C.rank_metrics(SA, SAB, C.FEATURES), C.rank_metrics(SAB, SB, C.FEATURES)
    row = dict(k=k, level=lev, seed=seed, events_A=int(yA.sum()), events_B=int(yB.sum()),
               auc_transfer=float(roc_auc_score(yB, m.predict_proba(dB)[:, 1])))
    row.update({"C1_" + mm: c1[mm] for mm in METRICS})
    row.update({"C2_" + mm: c2[mm] for mm in METRICS})
    return row


def rep_rel_true(world, k, seed):
    """Reliabilities from independent replicate datasets (only possible in simulation), at rho_true = 1."""
    rng = np.random.default_rng(seed); lev = len(world.levels) - 1; s = seed % (2 ** 31)
    XB0, yB0 = world.draw_B(world.nB * k, lev, rng); dB0 = world.df(XB0)
    prof_AB, prof_B, r1 = [], [], None
    for j in range(2):
        XA, yA = world.draw_A(world.nA * k, rng); dA = world.df(XA)
        m = C.make_xgb(HP, s + 11 * (j + 1), n_jobs=1).fit(dA, yA)
        prof_AB.append(C.composed_profile(np.abs(C.tree_shap(m, dB0)), yB0, world.prev_t, rng, F.N_REP_POINT))
        if j == 0:
            A_A = np.abs(C.tree_shap(m, dA)); h1, h2 = F.strat_halves(yA, rng)
            r1 = C.rank_metrics(C.composed_profile(A_A[h1], yA[h1], world.prev_t, rng, F.N_REP_INNER),
                                C.composed_profile(A_A[h2], yA[h2], world.prev_t, rng, F.N_REP_INNER), C.FEATURES)
        XB, yB = world.draw_B(world.nB * k, lev, rng); dB = world.df(XB)
        prof_B.append(C.composed_profile(np.abs(F.crossfit_shap(dB, yB, HP, s + 13 * (j + 1))), yB, world.prev_t, rng, F.N_REP_POINT))
    ra, rb = C.rank_metrics(*prof_AB, C.FEATURES), C.rank_metrics(*prof_B, C.FEATURES)
    row = dict(kind="true_replicate", k=k, seed=seed)
    row.update({"relA_" + mm: ra[mm] for mm in METRICS}); row.update({"relB_" + mm: rb[mm] for mm in METRICS})
    row.update({"R1_" + mm: r1[mm] for mm in METRICS})
    return row


def rep_rel_boot(world, study_seed, pair_seed):
    """The real-data estimator: one simulated study (rho_true = 1, k = 1); a pair of full-size bootstrap refits."""
    rng = np.random.default_rng(study_seed); lev = len(world.levels) - 1
    XA, yA = world.draw_A(world.nA, rng); XB, yB = world.draw_B(world.nB, lev, rng)
    dA, dB = world.df(XA), world.df(XB)
    a = F.rep_me_boot_pair(dA, yA, dB, yB, HP, world.prev_t, pair_seed)
    b = F.rep_e_boot_pair(dB, yB, HP, world.prev_t, pair_seed)
    ra, rb = C.rank_metrics(*a, C.FEATURES), C.rank_metrics(*b, C.FEATURES)
    row = dict(kind="bootstrap_pair", k=1, study=study_seed, seed=pair_seed)
    row.update({"relA_" + mm: ra[mm] for mm in METRICS}); row.update({"relB_" + mm: rb[mm] for mm in METRICS})
    return row


def run_cell(path, fn, args, seeds, jobs):
    if os.path.exists(path):
        done = pd.read_csv(path)
        if len(done) >= len(seeds):
            return done
    t0 = time.time()
    rows = Parallel(n_jobs=jobs, prefer="processes")(delayed(fn)(*args, s) for s in seeds)
    out = pd.DataFrame(rows); out.to_csv(path, index=False)
    C.log("    %s: %d replicates in %.0f s" % (os.path.basename(path), len(rows), time.time() - t0))
    return out


# ---------------------------------------------------------------- likelihood
def loglik(c, groups, rho, kind="normal"):
    """Log-likelihood of an observed statistic c at each grid level, from the simulated
    sampling distributions (normal approximation, or Gaussian KDE with Silverman bandwidth)."""
    ll = []
    for v in groups:
        v = np.asarray(v, float)
        if kind == "normal":
            ll.append(norm.logpdf(c, v.mean(), v.std(ddof=1)))
        else:
            h = 1.06 * v.std(ddof=1) * len(v) ** (-0.2)
            ll.append(np.log(np.mean(norm.pdf((c - v) / h)) / h + 1e-300))
    return np.array(ll)


def likelihood_interval(c, groups, rho, kind="normal", ratio=1 / 8):
    ll = loglik(c, groups, rho, kind)
    fine = np.linspace(min(rho), max(rho), 2001)
    lf = np.interp(fine, rho, ll - ll.max())
    inside = fine[lf >= np.log(ratio)]
    return dict(rho_hat=float(fine[np.argmax(lf)]), lo=float(inside.min()), hi=float(inside.max()),
                rel_lik=dict(zip([round(r, 3) for r in rho], np.exp(ll - ll.max()).round(4).tolist())))


def wilson(x, n, z=1.96):
    p = x / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=".")
    ap.add_argument("--realdir", default="rev_results")
    ap.add_argument("--outdir", default="rev_results/sim")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--auc-b-own", type=float, default=None,
                    help="override: cross-fitted AUROC of the independent eICU model (default: computed from the CSVs)")
    a = ap.parse_args()
    q = a.quick
    grid = [0.0, 0.5, 1.0] if q else [round(0.1 * i, 1) for i in range(11)]
    ks = [1, 2] if q else [1, 2, 4, 8]
    R = dict(main1=6, main1_full=6, mainK=4, other=4, relK1=3, relK=2, rel_other=2, studies=2, pairs=3, auc=2,
             limit=1, limit_k=4, cal_studies=1, cal_pairs=2, cal_iters=3) if q else \
        dict(main1=500, main1_full=1000, mainK=200, other=300, relK1=100, relK=40, rel_other=60, studies=8, pairs=25, auc=30,
             limit=2, limit_k=32, cal_studies=4, cal_pairs=10, cal_iters=8)
    os.makedirs(os.path.join(a.outdir, "cells"), exist_ok=True)
    cell = lambda name: os.path.join(a.outdir, "cells", name + ".csv")

    real = read_real(a.realdir, a.datadir, a.auc_b_own)
    worlds = {}
    calib_path = os.path.join(a.outdir, "cells", "calibration.json")
    stored = json.load(open(calib_path)) if os.path.exists(calib_path) else {}
    for vname, rho_w in (("primary", 0.0), ("correlated", 0.45), ("auc_calibrated", 0.0)):
        W = World(real, grid, rho_w=rho_w, block=4)
        if vname in stored:
            W.calibration = stored[vname]["calibration"]; W.set_scales(stored[vname]["scale_A"], stored[vname]["scale_B"])
            C.log("[%s] scales restored from checkpoint: A %.3f B %.3f" % (vname, W.sA, W.sB))
        else:
            C.log("[%s] calibrating (%s predictors)" % (vname, "block-correlated" if rho_w else "independent"))
            W.calibrate_auc(real["auc_A"], real["auc_B_own"], reps=2 if q else 4)
            if vname != "auc_calibrated":
                W.calibrate_rel(real["relA"]["spearman"], real["relB"]["spearman"], a.jobs,
                                studies=R["cal_studies"], pairs=R["cal_pairs"], iters=R["cal_iters"])
            stored[vname] = dict(scale_A=W.sA, scale_B=W.sB, calibration=W.calibration)
            json.dump(stored, open(calib_path, "w"), indent=1)
        worlds[vname] = W

    raw, rel, auc = [], [], []
    for vname, W in worlds.items():
        k_list = ks if vname == "primary" else [1]
        for k in k_list:
            for lev in range(len(grid)):
                full = lev == len(grid) - 1
                if vname == "primary" and k == 1:
                    n = R["main1_full"] if full else R["main1"]
                else:
                    n = R["mainK"] if vname == "primary" else R["other"]
                base = MASTER + 1_000_000 * ["primary", "correlated", "auc_calibrated"].index(vname) + 100_000 * k + 5_000 * lev
                d = run_cell(cell("%s_k%d_l%02d" % (vname, k, lev)), rep_main, (W, k, lev), range(base, base + n), a.jobs)
                d["variant"], d["rho_target"], d["rho_true"] = vname, grid[lev], W.rho_true[lev]
                raw.append(d)
            n = R["relK1"] if (k == 1 and vname == "primary") else (R["relK"] if vname == "primary" else R["rel_other"])
            base = MASTER + 3_000_000 + 1_000_000 * ["primary", "correlated", "auc_calibrated"].index(vname) + 10_000 * k
            d = run_cell(cell("rel_true_%s_k%d" % (vname, k)), rep_rel_true, (W, k), range(base, base + n), a.jobs)
            d["variant"] = vname; rel.append(d)
        seeds = [(MASTER + 5_000_000 + 1000 * s_, MASTER + 6_000_000 + 1000 * s_ + j) for s_ in range(R["studies"]) for j in range(R["pairs"])]
        path = cell("rel_boot_%s" % vname)
        if os.path.exists(path) and len(pd.read_csv(path)) >= len(seeds):
            d = pd.read_csv(path)
        else:
            t0 = time.time()
            d = pd.DataFrame(Parallel(n_jobs=a.jobs, prefer="processes")(delayed(rep_rel_boot)(W, s_, p_) for s_, p_ in seeds))
            d.to_csv(path, index=False); C.log("    %s: %d pairs in %.0f s" % (os.path.basename(path), len(d), time.time() - t0))
        d["variant"] = vname; rel.append(d)
        base = MASTER + 4_000_000 + 100_000 * ["primary", "correlated", "auc_calibrated"].index(vname)
        d = run_cell(cell("auc_check_%s" % vname), rep_auc_check, (W,), range(base, base + R["auc"]), a.jobs)
        d["variant"] = vname; auc.append(d)
    W = worlds["primary"]
    for lev in range(len(grid)):
        base = MASTER + 7_000_000 + 1000 * lev
        d = run_cell(cell("primary_limit_l%02d" % lev), rep_main, (W, R["limit_k"], lev),
                     range(base, base + R["limit"]), max(1, min(a.jobs, R["limit"])))
        d["variant"], d["rho_target"], d["rho_true"] = "primary_limit", grid[lev], W.rho_true[lev]
        raw.append(d)
    raw = pd.concat(raw, ignore_index=True); rel = pd.concat(rel, ignore_index=True); auc = pd.concat(auc, ignore_index=True)
    raw.to_csv(os.path.join(a.outdir, "sim_raw.csv"), index=False)
    rel.to_csv(os.path.join(a.outdir, "sim_reliability.csv"), index=False)
    auc.to_csv(os.path.join(a.outdir, "sim_auc_check.csv"), index=False)

    res, lines = summarise(raw, rel, auc, worlds, real, grid, ks, a.outdir)
    C.save_json(res, os.path.join(a.outdir, "sim_results.json"))
    with open(os.path.join(a.outdir, "summary_rev40.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        figure(res, real, grid, ks, a.outdir)
    except Exception as e:
        C.log("figure skipped: %s" % e)


def summarise(raw, rel, auc, worlds, real, grid, ks, outdir):
    fl = real["floor"]; c2obs = real["C2"]; top = len(grid) - 1
    res = dict(real={k: v for k, v in real.items() if k not in ("shapeA", "shapeB", "shift_arank", "names_arank")},
               worlds={}, cells=[], reliability={}, auc_check={}, likelihood={}, design={}, scaffold={})
    L = ["== AF3 simulation (revision): estimator = main-analysis code, configuration %s ==" % C.PRIMARY_HP_NAME,
         "real: n %d/%d, events %d/%d; AUROC MIMIC OOF %.3f, eICU own model (cross-fitted) %.3f, transfer %.3f; C1 %.3f, R1 %.3f; "
         "bootstrap-pair reliability A %.3f, B %.3f; C2 %.3f (RBO %.3f, top-5 Jaccard %.3f)"
         % (real["nA"], real["nB"], real["eA"], real["eB"], real["auc_A"], real["auc_B_own"], real["auc_transfer"], real["C1"], real["R1"],
            real["relA"]["spearman"], real["relB"]["spearman"], c2obs["spearman"], c2obs["rbo"], c2obs["jaccard5"])]
    for vname, W in worlds.items():
        res["worlds"][vname] = dict(scale_A=W.sA, scale_B=W.sB, rho_true=W.rho_true, calibration=W.calibration,
                                    true_rank_metrics=W.true_rank)
        L.append("[%s] scales A %.3f B %.3f; realised rho_true %s" % (vname, W.sA, W.sB, [round(r, 3) for r in W.rho_true]))
    for (v, k, lev), g in raw.groupby(["variant", "k", "level"]):
        row = dict(variant=v, k=int(k), level=int(lev), rho_true=float(g["rho_true"].iloc[0]), n=len(g),
                   events_A=float(g["events_A"].mean()), events_B=float(g["events_B"].mean()), auc_transfer=float(g["auc_transfer"].mean()))
        for mm in METRICS:
            for c in ("C1", "C2"):
                x = g["%s_%s" % (c, mm)].to_numpy(float)
                row["%s_%s_mean" % (c, mm)] = float(x.mean())
                row["%s_%s_sd" % (c, mm)] = float(x.std(ddof=1)) if len(x) > 1 else np.nan
                row["%s_%s_mcse" % (c, mm)] = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
            row["P_C2_%s_gt_p99" % mm] = float(np.mean(g["C2_" + mm] > fl[mm]["p99"]))
            row["P_C2_%s_gt_p95" % mm] = float(np.mean(g["C2_" + mm] > fl[mm]["p95"]))
        res["cells"].append(row)
    cells = pd.DataFrame(res["cells"]); cells.to_csv(os.path.join(outdir, "sim_cells.csv"), index=False)
    for (v, kind, k), g in rel.groupby(["variant", "kind", "k"]):
        if kind == "bootstrap_pair":
            st = g.groupby("study")[["relA_" + m for m in METRICS] + ["relB_" + m for m in METRICS]].median()
            ent = {c: dict(median=float(st[c].median()), min=float(st[c].min()), max=float(st[c].max())) for c in st.columns}
        else:
            ent = {c: dict(median=float(g[c].median()), q25=float(g[c].quantile(.25)), q75=float(g[c].quantile(.75)))
                   for c in g.columns if c.startswith(("relA_", "relB_", "R1_"))}
        res["reliability"]["%s|%s|k%d" % (v, kind, k)] = ent
    for v, g in auc.groupby("variant"):
        res["auc_check"][v] = {c: float(g[c].mean()) for c in ("auc_A_oof", "auc_B_own_oof", "auc_transfer")}
    for v in worlds:
        c = cells[(cells.variant == v) & (cells.k == 1) & (cells.level == top)].iloc[0]
        tr = res["reliability"]["%s|true_replicate|k1" % v]; bp = res["reliability"]["%s|bootstrap_pair|k1" % v]
        ac = res["auc_check"][v]
        ceil_bp = float(np.sqrt(max(bp["relA_spearman"]["median"], 0) * max(bp["relB_spearman"]["median"], 0)))
        ceil_tr = float(np.sqrt(max(tr["relA_spearman"]["median"], 0) * max(tr["relB_spearman"]["median"], 0)))
        res["scaffold"][v] = dict(auc_A_oof=ac["auc_A_oof"], auc_B_own_oof=ac["auc_B_own_oof"], auc_transfer=ac["auc_transfer"],
                                  C1=float(c["C1_spearman_mean"]), R1=tr["R1_spearman"]["median"],
                                  relA_bp=bp["relA_spearman"]["median"], relB_bp=bp["relB_spearman"]["median"],
                                  relA_true=tr["relA_spearman"]["median"], relB_true=tr["relB_spearman"]["median"],
                                  ceiling_bp=ceil_bp, ceiling_true=ceil_tr, E_C2_full=float(c["C2_spearman_mean"]),
                                  ratio_bp=float(c["C2_spearman_mean"]) / ceil_bp if ceil_bp > 0 else np.nan,
                                  ratio_true=float(c["C2_spearman_mean"]) / ceil_tr if ceil_tr > 0 else np.nan)
        sc = res["scaffold"][v]
        L.append("[%s] scaffold at rho_true=1, k=1 (simulated | real): AUROC A OOF %.3f | %.3f; B own OOF %.3f | %.3f; transfer %.3f | %.3f; "
                 "C1 %.3f | %.3f; R1 %.3f | %.3f; bootstrap-pair reliability A %.3f | %.3f, B %.3f | %.3f; true-replicate reliability A %.3f, B %.3f"
                 % (v, sc["auc_A_oof"], real["auc_A"], sc["auc_B_own_oof"], real["auc_B_own"], sc["auc_transfer"], real["auc_transfer"],
                    sc["C1"], real["C1"], sc["R1"], real["R1"], sc["relA_bp"], real["relA"]["spearman"], sc["relB_bp"], real["relB"]["spearman"],
                    sc["relA_true"], sc["relB_true"]))
        L.append("[%s] under full conservation: E[C2] %.3f; ceiling from bootstrap pairs %.3f (E[C2]/ceiling %.2f); from independent replicates %.3f (%.2f)"
                 % (v, sc["E_C2_full"], sc["ceiling_bp"], sc["ratio_bp"], sc["ceiling_true"], sc["ratio_true"]))
    for v in list(worlds) + ["primary_limit"]:
        for k in sorted(cells[cells.variant == v].k.unique()):
            sub = cells[(cells.variant == v) & (cells.k == k)].sort_values("level")
            L.append("[%s k=%d, events ~%.0f/%.0f] E[C2 spearman] (sd) by rho_true: %s" % (
                v, k, sub.events_A.mean(), sub.events_B.mean(),
                "; ".join("%.2f->%.3f (%.3f)" % (r.rho_true, r.C2_spearman_mean, r.C2_spearman_sd) for r in sub.itertuples())))
            if v in worlds and k == 1:
                L.append("[%s k=1] mean transfer AUROC (frozen A model on B) by rho_true: %s" % (v, "; ".join(
                    "%.2f->%.3f" % (r.rho_true, r.auc_transfer) for r in sub.itertuples())))
            if v == "primary" and k == 1:
                for mm in ("rbo", "jaccard5"):
                    L.append("[%s k=1] E[C2 %s] by rho_true: %s" % (v, mm, "; ".join(
                        "%.2f->%.3f" % (r.rho_true, getattr(r, "C2_%s_mean" % mm)) for r in sub.itertuples())))
    for v in worlds:
        g = raw[(raw.variant == v) & (raw.k == 1)]
        rho = [float(g[g.level == l_]["rho_true"].iloc[0]) for l_ in range(len(grid))]
        res["likelihood"][v] = {}
        for mm in METRICS:
            groups = [g[g.level == l_]["C2_" + mm].to_numpy(float) for l_ in range(len(grid))]
            full = groups[-1]; x = int(np.sum(full <= c2obs[mm]))
            ent = dict(observed=c2obs[mm], P_le_obs_given_full=x / len(full), wilson=wilson(x, len(full)), n_full=len(full))
            if mm != "jaccard5":
                ent["LI_normal"] = likelihood_interval(c2obs[mm], groups, rho, "normal")
                ent["LI_kde"] = likelihood_interval(c2obs[mm], groups, rho, "kde")
            res["likelihood"][v][mm] = ent
            line = "[%s k=1] observed C2 %s %.3f: P(C2 <= observed | rho_true=1) = %.3f (Wilson %.3f-%.3f, n=%d)" % (
                v, mm, c2obs[mm], ent["P_le_obs_given_full"], *ent["wilson"], len(full))
            if mm != "jaccard5":
                li, lk = ent["LI_normal"], ent["LI_kde"]
                line += "; maximum-likelihood rho_true %.2f; 1/8 likelihood interval %.2f-%.2f (KDE %.2f-%.2f)" % (
                    li["rho_hat"], li["lo"], li["hi"], lk["lo"], lk["hi"])
            L.append(line)
    g0 = raw[raw.variant == "primary"]
    for k in ks:
        g = g0[g0.k == k]
        rho = [float(g[g.level == l_]["rho_true"].iloc[0]) for l_ in range(len(grid))]
        groups = [g[g.level == l_]["C2_spearman"].to_numpy(float) for l_ in range(len(grid))]
        full = groups[-1]
        lis = [likelihood_interval(c, groups, rho, "normal") for c in full]
        excl = float(np.mean([li["lo"] > 0.6 for li in lis]))
        med = likelihood_interval(float(np.median(full)), groups, rho, "normal")
        tr = res["reliability"].get("primary|true_replicate|k%d" % k)
        ceil = float(np.sqrt(max(tr["relA_spearman"]["median"], 0) * max(tr["relB_spearman"]["median"], 0))) if tr else np.nan
        ev = (float(g.events_A.mean()), float(g.events_B.mean()))
        res["design"]["k%d" % k] = dict(events_A=ev[0], events_B=ev[1], E_C2_full=float(full.mean()), ceiling_true_replicate=ceil,
                                        P_gt_p99_full=float(np.mean(full > fl["spearman"]["p99"])),
                                        P_gt_p95_full=float(np.mean(full > fl["spearman"]["p95"])),
                                        P_LI_excludes_le06_full=excl, LI_at_median_full=med)
        L.append("[design k=%d, events ~%.0f/%.0f] under rho_true=1: E[C2] %.3f, ceiling (independent replicates) %.3f; P(C2 > p99 floor) %.2f; "
                 "P(1/8 LI excludes rho_true<=0.6) %.2f; LI at the median C2 %.2f-%.2f"
                 % (k, ev[0], ev[1], full.mean(), ceil, res["design"]["k%d" % k]["P_gt_p99_full"], excl, med["lo"], med["hi"]))
    need = [k for k in ks if res["design"]["k%d" % k]["LI_at_median_full"]["lo"] > 0.6]
    need80 = [k for k in ks if res["design"]["k%d" % k]["P_LI_excludes_le06_full"] >= 0.8]
    res["design"]["first_k_median_LI_excludes_0.6"] = need[0] if need else None
    res["design"]["first_k_80pct_LI_excludes_0.6"] = need80[0] if need80 else None
    L.append("events needed (primary world): the median observation's 1/8 LI excludes rho_true<=0.6 from k=%s; in >=80%% of replicates "
             "from k=%s (k=1 = %d/%d events)" % (need[0] if need else ">%d" % max(ks), need80[0] if need80 else ">%d" % max(ks),
                                                 real["eA"], real["eB"]))
    return res, L


def figure(res, real, grid, ks, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = pd.DataFrame(res["cells"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    cols = {1: "#1f4e79", 2: "#2e75b6", 4: "#5b9bd5", 8: "#9dc3e6"}
    fl = real["floor"]["spearman"]
    ax[0].axhspan(fl["p95"], fl["p99"], color="#dddddd", zorder=0, label="chance floor (95th-99th percentile)")
    ax[0].plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="identity")
    for k in ks:
        s = cells[(cells.variant == "primary") & (cells.k == k)].sort_values("level")
        ax[0].errorbar(s.rho_true, s.C2_spearman_mean, yerr=s.C2_spearman_sd, color=cols.get(k, "k"), marker="o", ms=3.5,
                       lw=1.4, capsize=2, label="~%.0f events per database" % s.events_A.mean())
    for v, c, mk in (("correlated", "#c55a11", "s"), ("auc_calibrated", "#7f7f7f", "^")):
        s = cells[(cells.variant == v) & (cells.k == 1)].sort_values("level")
        if len(s):
            ax[0].plot(s.rho_true, s.C2_spearman_mean, color=c, ls=":", marker=mk, ms=3, lw=1.2, label="study size, %s" % v.replace("_", " "))
    ax[0].axhline(real["C2"]["spearman"], color="#c00000", lw=1, label="observed C2 = %.2f" % real["C2"]["spearman"])
    ax[0].set_xlabel("true conservation  rho_true = Spearman(|beta_A|, |beta_B|)"); ax[0].set_ylabel("C2 (Spearman), mean +/- SD")
    ax[0].set_title("a  Recovery of known conservation", loc="left", fontsize=11); ax[0].legend(fontsize=7, loc="upper left")
    for v, c in (("primary", "#1f4e79"), ("correlated", "#c55a11"), ("auc_calibrated", "#7f7f7f")):
        if v not in res["likelihood"]:
            continue
        li = res["likelihood"][v]["spearman"]["LI_normal"]; rl = li["rel_lik"]
        ax[1].plot([float(r) for r in rl], list(rl.values()), marker="o", ms=3.5, color=c, label=v.replace("_", " "))
        ax[1].hlines(1 / 8, li["lo"], li["hi"], color=c, lw=3, alpha=0.5)
    ax[1].axhline(1 / 8, color="#999999", ls="--", lw=0.8)
    ax[1].set_xlabel("rho_true"); ax[1].set_ylabel("relative likelihood of the observed C2")
    ax[1].set_title("b  Conservation levels compatible with C2 = %.2f" % real["C2"]["spearman"], loc="left", fontsize=11)
    ax[1].legend(fontsize=8)
    ev = [res["design"]["k%d" % k]["events_A"] for k in ks]
    ax[2].plot(ev, [res["design"]["k%d" % k]["P_gt_p99_full"] for k in ks], marker="o", color="#1f4e79", label="P(C2 > 99th-percentile floor)")
    ax[2].plot(ev, [res["design"]["k%d" % k]["P_LI_excludes_le06_full"] for k in ks], marker="s", color="#c55a11",
               label="P(1/8 LI excludes rho_true <= 0.6)")
    ax[2].axhline(0.8, color="#999999", ls="--", lw=0.8); ax[2].set_xscale("log"); ax[2].set_ylim(-0.02, 1.02)
    ax[2].minorticks_off(); ax[2].set_xticks(ev); ax[2].set_xticklabels(["%.0f" % e for e in ev])
    ax[2].set_xlabel("events per database"); ax[2].set_ylabel("probability under full conservation")
    ax[2].set_title("c  Events needed for a decisive comparison", loc="left", fontsize=11); ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "sim_figure.png"), dpi=300); fig.savefig(os.path.join(outdir, "sim_figure.pdf"))


if __name__ == "__main__":
    import rev_40_simulation as _module  # workers unpickle classes/functions from the importable module
    _module.main()
