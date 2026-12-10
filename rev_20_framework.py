"""Reference-anchored cross-database SHAP framework (revision).

  conda run -n extub python rev_20_framework.py --datadir . --outdir rev_results --jobs 8
  (--quick for a fast plumbing check). Run rev_10_develop_validate.py first: the frozen
  MIMIC model is loaded from <outdir>/model/xgb_reint48_revision.pkl.
"""
import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import rev_common as C

warnings.filterwarnings("ignore")
METRICS = C.METRICS
N_REP_POINT, N_REP_INNER = 20, 5


# ---------------------------------------------------------------- SHAP pieces
def crossfit_shap(X, y, hp, seed, n_splits=5, groups=None):
    """Signed SHAP for every row from a model that did not see that row (5-fold cross-fitting).
    With `groups`, duplicated bootstrap rows stay in the same fold (no leakage)."""
    y = np.asarray(y); out = np.zeros((len(y), X.shape[1]))
    if groups is None:
        it = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)
    else:
        it = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups)
    for tr, te in it:
        m = C.make_xgb(hp, seed, n_jobs=1).fit(X.iloc[tr], y[tr])
        out[te] = C.tree_shap(m, X.iloc[te])
    return out


def strat_boot(y, rng):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def strat_halves(y, rng):
    pos = rng.permutation(np.where(y == 1)[0]); neg = rng.permutation(np.where(y == 0)[0])
    return (np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]]),
            np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]]))


# ---------------------------------------------------------------- replicate workers (return profile pairs)
def rep_r1(A, y, prev, seed):
    rng = np.random.default_rng(seed); h1, h2 = strat_halves(y, rng)
    return (C.composed_profile(A[h1], y[h1], prev, rng, N_REP_INNER),
            C.composed_profile(A[h2], y[h2], prev, rng, N_REP_INNER))


def rep_split_half(X, y, hp, prev, seed):
    """Disjoint stratified halves; profile of each half from cross-fitted SHAP within that half."""
    rng = np.random.default_rng(seed); out = []
    for k, h in enumerate(strat_halves(y, rng)):
        A = np.abs(crossfit_shap(X.iloc[h].reset_index(drop=True), y[h], hp, seed + 7 * (k + 1)))
        out.append(C.composed_profile(A, y[h], prev, rng, N_REP_INNER))
    return tuple(out)


def rep_me_split_half(Xm, ym, Xe, ye, hp, prev, seed):
    """Reliability of S_ME at half size: models on disjoint MIMIC halves, both evaluated on all of eICU."""
    rng = np.random.default_rng(seed); out = []
    for k, h in enumerate(strat_halves(ym, rng)):
        m = C.make_xgb(hp, seed + 11 * (k + 1), n_jobs=1).fit(Xm.iloc[h], ym[h])
        out.append(C.composed_profile(np.abs(C.tree_shap(m, Xe)), ye, prev, rng, N_REP_INNER))
    return tuple(out)


def rep_me_boot_pair(Xm, ym, Xe, ye, hp, prev, seed):
    """Reliability of S_ME at full size: models on two independent full-size MIMIC bootstrap resamples,
    both evaluated on all of eICU (the evaluation data of C2)."""
    rng = np.random.default_rng(seed); out = []
    for k in range(2):
        idx = strat_boot(ym, rng)
        m = C.make_xgb(hp, seed + 11 * (k + 1), n_jobs=1).fit(Xm.iloc[idx], ym[idx])
        out.append(C.composed_profile(np.abs(C.tree_shap(m, Xe)), ye, prev, rng, N_REP_INNER))
    return tuple(out)


def rep_e_boot_pair(Xe, ye, hp, prev, seed):
    """Reliability of S_E at full size: the C2 procedure (5-fold cross-fitted SHAP) repeated on two
    independent full-size eICU bootstrap resamples; duplicates kept within one fold."""
    rng = np.random.default_rng(seed); out = []
    for k in range(2):
        idx = strat_boot(ye, rng)
        Xb = Xe.iloc[idx].reset_index(drop=True); yb = ye[idx]
        A = np.abs(crossfit_shap(Xb, yb, hp, seed + 13 * (k + 1), groups=idx))
        out.append(C.composed_profile(A, yb, prev, rng, N_REP_INNER))
    return tuple(out)


def rep_c1_boot(A_M, y_M, A_ME, y_E, prev, seed):
    """C1 interval, conditional on the deployed (frozen) model: resample both cohorts' rows."""
    rng = np.random.default_rng(seed); im = strat_boot(y_M, rng); ie = strat_boot(y_E, rng)
    return (C.composed_profile(A_M[im], y_M[im], prev, rng, N_REP_INNER),
            C.composed_profile(A_ME[ie], y_E[ie], prev, rng, N_REP_INNER))


def rep_c2_boot(Xm, ym, Xe, ye, hp_m, hp_e, prev, seed):
    """C2 interval at the procedure level: resample both databases, refit both models."""
    rng = np.random.default_rng(seed); im = strat_boot(ym, rng); ie = strat_boot(ye, rng)
    mm = C.make_xgb(hp_m, seed, n_jobs=1).fit(Xm.iloc[im], ym[im])
    Xb = Xe.iloc[ie].reset_index(drop=True); yb = ye[ie]
    A_MEb = np.abs(C.tree_shap(mm, Xb))
    A_Eb = np.abs(crossfit_shap(Xb, yb, hp_e, seed, groups=ie))
    return (C.composed_profile(A_MEb, yb, prev, rng, N_REP_INNER),
            C.composed_profile(A_Eb, yb, prev, rng, N_REP_INNER))


def rep_seed_point(Xm, ym, Xe, ye, hp, prev, seed):
    """Full-data C1/C2 with a different random seed for both models (no resampling of patients)."""
    rng = np.random.default_rng(seed)
    mm = C.make_xgb(hp, seed, n_jobs=1).fit(Xm, ym)
    A_M = np.abs(C.tree_shap(mm, Xm)); A_ME = np.abs(C.tree_shap(mm, Xe))
    A_E = np.abs(crossfit_shap(Xe, ye, hp, seed + 1))
    return (C.composed_profile(A_M, ym, prev, rng, N_REP_INNER), C.composed_profile(A_ME, ye, prev, rng, N_REP_INNER),
            C.composed_profile(A_E, ye, prev, rng, N_REP_INNER))


def run_reps(fn, args, seeds, jobs):
    return Parallel(n_jobs=jobs, prefer="processes")(delayed(fn)(*args, s) for s in seeds)


def pair_metrics(pairs, names, keep=None):
    rows = [C.rank_metrics(a, b, names, keep) for a, b in pairs]
    return {m: np.array([r[m] for r in rows]) for m in METRICS}


# ---------------------------------------------------------------- floors (data-independent)
def floors(p, n_perm, seed=C.SEED):
    rng = np.random.default_rng(seed)
    base = np.arange(1, p + 1)
    perms = np.array([rng.permutation(p) + 1 for _ in range(n_perm)])
    sp = 1 - 6 * ((perms - base) ** 2).sum(axis=1) / (p * (p ** 2 - 1))
    names = list(range(p)); ra = names[:]
    rb_vals = np.empty(n_perm); jac = np.empty(n_perm)
    for i in range(n_perm):
        rb = [names[j] for j in np.argsort(perms[i])]
        rb_vals[i] = C.rbo(ra, rb, C.RBO_P)
        jac[i] = len(set(ra[:C.TOPK]) & set(rb[:C.TOPK])) / len(set(ra[:C.TOPK]) | set(rb[:C.TOPK]))
    return dict(spearman=sp, rbo=rb_vals, jaccard5=jac)


# ---------------------------------------------------------------- extras
def binary_positive_shap(A_signed, X, label):
    rows = []
    for f in C.BINARY:
        j = C.FEATURES.index(f); pos = np.asarray(X[f] == 1)
        rows.append(dict(model_data=label, feature=f, share_positive=float(pos.mean()),
                         mean_abs_shap_all=float(np.abs(A_signed[:, j]).mean()),
                         mean_abs_shap_positive=float(np.abs(A_signed[pos, j]).mean()) if pos.any() else np.nan,
                         mean_abs_shap_negative=float(np.abs(A_signed[~pos, j]).mean()) if (~pos).any() else np.nan))
    return rows


def dependence_bins(feature, sources, n_bins=10, min_cell=10):
    """Aggregate dependence curves: mean signed SHAP per pooled-quantile bin (cells < 10 suppressed)."""
    vals = np.concatenate([np.asarray(X[feature], float) for _, X, _ in sources])
    vals = vals[~np.isnan(vals)]
    if feature in C.BINARY:
        edges = np.array([-0.5, 0.5, 1.5])
    else:
        edges = np.unique(np.quantile(vals, np.linspace(0, 1, n_bins + 1)))
    rows = []
    j = C.FEATURES.index(feature)
    for label, X, S in sources:
        x = np.asarray(X[feature], float); s = S[:, j]
        for b in range(len(edges) - 1):
            sel = (x >= edges[b]) & ((x < edges[b + 1]) if b < len(edges) - 2 else (x <= edges[b + 1]))
            n = int(sel.sum())
            rows.append(dict(feature=feature, source=label, bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=n,
                             mean_value=float(x[sel].mean()) if n >= min_cell else np.nan,
                             mean_shap=float(s[sel].mean()) if n >= min_cell else np.nan))
        miss = np.isnan(x); n = int(miss.sum())
        rows.append(dict(feature=feature, source=label, bin=-1, lo=np.nan, hi=np.nan, n=n, mean_value=np.nan,
                         mean_shap=float(s[miss].mean()) if n >= min_cell else np.nan))
    return rows


def q(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def ci_block(boot, point, alpha=0.05):
    """Percentile and bias-corrected (BC) percentile intervals. Models refit on bootstrap resamples see
    fewer unique rows, so replicate agreement can sit systematically below the full-data estimate;
    BC re-centres the interval on the point estimate (Efron 1981)."""
    from scipy.stats import norm
    boot = np.asarray(boot, float)
    prop = (np.sum(boot < point) + 0.5 * np.sum(boot == point)) / len(boot)
    if 0 < prop < 1:
        z0 = norm.ppf(prop)
        lo, hi = norm.cdf(2 * z0 + norm.ppf(alpha / 2)), norm.cdf(2 * z0 + norm.ppf(1 - alpha / 2))
        bc = (float(np.percentile(boot, 100 * lo)), float(np.percentile(boot, 100 * hi)))
    else:
        bc = (np.nan, np.nan)
    return dict(pct=q(boot), bc=bc, prop_below_point=float(prop), boot_median=float(np.median(boot)),
                boot_sd=float(np.std(boot, ddof=1)))


# ---------------------------------------------------------------- main analysis for one outcome
def analyse(data, frozen, hp_main, prev, it, jobs, outdir, tag, full=True):
    Xm, ym, Xe, ye = data["mimic"]["X"], data["mimic"]["y"], data["eicu"]["X"], data["eicu"]["y"]
    names = C.FEATURES
    S_M_signed = C.tree_shap(frozen, Xm); S_ME_signed = C.tree_shap(frozen, Xe)
    S_E_signed = crossfit_shap(Xe, ye, hp_main, C.SEED + 7)
    A_M, A_ME, A_E = np.abs(S_M_signed), np.abs(S_ME_signed), np.abs(S_E_signed)
    rng = np.random.default_rng(C.SEED)
    S_M = C.composed_profile(A_M, ym, prev, rng, N_REP_POINT)
    S_ME = C.composed_profile(A_ME, ye, prev, rng, N_REP_POINT)
    S_E = C.composed_profile(A_E, ye, prev, rng, N_REP_POINT)
    degen = sorted({d["feature"] for d in C.degenerate_features(Xm)} | {d["feature"] for d in C.degenerate_features(Xe)})
    sets = {"all28": None, "protocol": [f for f in names if f not in degen]}
    res = dict(tag=tag, prevalence_target=prev, degenerate=degen, point={}, boot={}, anchors={})
    for sname, keep in sets.items():
        res["point"][sname] = dict(C1=C.rank_metrics(S_M, S_ME, names, keep), C2=C.rank_metrics(S_ME, S_E, names, keep))

    C.log("[%s] bootstraps C1 (B=%d) and C2 (B=%d, eICU model refit each resample)" % (tag, it["B"], it["B"]))
    c1_pairs = run_reps(rep_c1_boot, (A_M, ym, A_ME, ye, prev), range(C.SEED + 50000, C.SEED + 50000 + it["B"]), jobs)
    c2_pairs = run_reps(rep_c2_boot, (Xm, ym, Xe, ye, hp_main, hp_main, prev), range(C.SEED + 1, C.SEED + 1 + it["B"]), jobs)
    top5 = np.zeros(len(names))
    for _, s_e in c2_pairs:
        top5[np.argsort(-s_e)[:C.TOPK]] += 1
    top5 /= len(c2_pairs)
    for sname, keep in sets.items():
        b1, b2 = pair_metrics(c1_pairs, names, keep), pair_metrics(c2_pairs, names, keep)
        res["boot"][sname] = {cmp_: {m: ci_block(arr[m], res["point"][sname][cmp_][m]) for m in METRICS}
                              for cmp_, arr in (("C1", b1), ("C2", b2))}

    if full:
        C.log("[%s] seed distribution of full-data C1/C2 (%d seeds)" % (tag, it["seeds"]))
        sp = run_reps(rep_seed_point, (Xm, ym, Xe, ye, hp_main, prev), range(C.SEED + 90000, C.SEED + 90000 + it["seeds"]), jobs)
        res["seed_points"] = {}
        for sname, keep in sets.items():
            c1s = pair_metrics([(a_, b_) for a_, b_, _ in sp], names, keep)
            c2s = pair_metrics([(b_, c_) for _, b_, c_ in sp], names, keep)
            res["seed_points"][sname] = {cmp_: {m: dict(median=float(np.median(v[m])), q25=float(np.percentile(v[m], 25)),
                                                      q75=float(np.percentile(v[m], 75)), min=float(np.min(v[m])), max=float(np.max(v[m])))
                                                for m in METRICS} for cmp_, v in (("C1", c1s), ("C2", c2s))}
        C.log("[%s] R1 and within-database reproducibility (%d replicates each)" % (tag, it["S"]))
        seeds = range(C.SEED + 3000, C.SEED + 3000 + it["S"])
        r1 = run_reps(rep_r1, (A_M, ym, prev), seeds, jobs)
        rep = {}
        for hp_name, hp in ((C.PRIMARY_HP_NAME, C.PRIMARY_HP), (C.SENS_HP_NAME, C.SENS_HP)):
            S = it["S"] if hp_name == C.PRIMARY_HP_NAME else it["S_sens"]
            sd = range(C.SEED + 7000, C.SEED + 7000 + S)
            rep[hp_name] = dict(
                ME_boot_pair=run_reps(rep_me_boot_pair, (Xm, ym, Xe, ye, hp, prev), sd, jobs),
                E_boot_pair=run_reps(rep_e_boot_pair, (Xe, ye, hp, prev), sd, jobs),
                ME_split_half=run_reps(rep_me_split_half, (Xm, ym, Xe, ye, hp, prev), sd, jobs),
                E_split_half=run_reps(rep_split_half, (Xe, ye, hp, prev), sd, jobs),
                M_split_half=run_reps(rep_split_half, (Xm, ym, hp, prev), sd, jobs))
        c2_alt = C.composed_profile(np.abs(crossfit_shap(Xe, ye, C.SENS_HP, C.SEED + 9)), ye, prev, rng, N_REP_POINT)
        for sname, keep in sets.items():
            p = len(names) if keep is None else len(keep)
            fl = floors(p, it["perm"])
            a = {"floor": {m: dict(p95=float(np.percentile(fl[m], 95)), p99=float(np.percentile(fl[m], 99)))
                           for m in METRICS}, "p": p}
            r1m = pair_metrics(r1, names, keep)
            a["R1"] = {m: dict(median=float(np.median(r1m[m])), ci=q(r1m[m])) for m in METRICS}
            for hp_name in (C.PRIMARY_HP_NAME, C.SENS_HP_NAME):
                block = {}
                for key, pairs in rep[hp_name].items():
                    pm = pair_metrics(pairs, names, keep)
                    block[key] = {m: dict(median=float(np.median(pm[m])), ci=q(pm[m])) for m in METRICS}
                block["spearman_brown"] = {k: 2 * block[k]["spearman"]["median"] / (1 + block[k]["spearman"]["median"])
                                           for k in ("ME_split_half", "E_split_half", "M_split_half")}
                a[hp_name] = block
            c2_point = res["point"][sname]["C2"]
            ceil = {}
            for m in METRICS:
                hm = a[C.PRIMARY_HP_NAME]
                cands = {"bootstrap_pair": (hm["ME_boot_pair"][m]["median"], hm["E_boot_pair"][m]["median"]),
                         "split_half": (hm["ME_split_half"][m]["median"], hm["E_split_half"][m]["median"])}
                if m == "spearman":
                    cands["spearman_brown"] = (hm["spearman_brown"]["ME_split_half"], hm["spearman_brown"]["E_split_half"])
                ceil[m] = {}
                for k, (rm, re_) in cands.items():
                    geo = float(np.sqrt(max(rm, 0) * max(re_, 0)))
                    ceil[m][k] = dict(r_mimic=rm, r_eicu=re_, geometric=geo, minimum=float(min(rm, re_)),
                                      c2_over_geometric=(c2_point[m] / geo) if geo > 0 else np.nan,
                                      fraction_floor_to_ceiling=((c2_point[m] - a["floor"][m]["p99"]) /
                                                                 (geo - a["floor"][m]["p99"])) if geo > a["floor"][m]["p99"] else np.nan)
            a["ceilings"] = ceil
            a["C2_alt_hp_point"] = C.rank_metrics(S_ME, c2_alt, names, keep)
            res["anchors"][sname] = a

        # extras
        rows = binary_positive_shap(S_M_signed, Xm, "frozen MIMIC model on MIMIC")
        rows += binary_positive_shap(S_ME_signed, Xe, "frozen MIMIC model on eICU")
        rows += binary_positive_shap(S_E_signed, Xe, "independent eICU model on eICU (cross-fitted)")
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "binary_predictors_shap_%s.csv" % tag), index=False)
        rk = pd.DataFrame({"feature": names, "S_M": S_M, "S_ME": S_ME, "S_E": S_E, "eicu_model_top5_freq": top5})
        for c in ("S_M", "S_ME", "S_E"):
            rk["rank_" + c] = rk[c].rank(ascending=False).astype(int)
        rk.sort_values("rank_S_M").to_csv(os.path.join(outdir, "importance_ranks_%s.csv" % tag), index=False)
        top6 = list(rk.sort_values("rank_S_M").feature[:6]) + ["po2_max"]
        dep = []
        for f in dict.fromkeys(top6):
            dep += dependence_bins(f, [("frozen MIMIC model, MIMIC", Xm, S_M_signed),
                                       ("frozen MIMIC model, eICU", Xe, S_ME_signed),
                                       ("independent eICU model, eICU", Xe, S_E_signed)])
        pd.DataFrame(dep).to_csv(os.path.join(outdir, "dependence_bins_%s.csv" % tag), index=False)
        np.savez_compressed(os.path.join(outdir, "local_only", "shap_%s.npz" % tag), S_M=S_M_signed, S_ME=S_ME_signed,
                            S_E=S_E_signed, features=np.array(names))
    res["profiles"] = dict(S_M=S_M, S_ME=S_ME, S_E=S_E, features=names)
    return res


def summary_lines(res):
    L = ["== framework [%s] primary configuration %s (aggregate only) ==" % (res["tag"], C.PRIMARY_HP_NAME), "target prevalence %.4f; degenerate (protocol rule): %s"
         % (res["prevalence_target"], res["degenerate"])]
    for sname in res["point"]:
        for cmp_ in ("C1", "C2"):
            pt = res["point"][sname][cmp_]; bt = res["boot"][sname][cmp_]
            L.append("%s %s: " % (sname, cmp_) + "; ".join("%s %.3f pct(%.3f-%.3f) bc(%.3f-%.3f) below %.2f"
                     % (m, pt[m], *bt[m]["pct"], *bt[m]["bc"], bt[m]["prop_below_point"]) for m in METRICS))
        if "seed_points" in res:
            for cmp_ in ("C1", "C2"):
                v = res["seed_points"][sname][cmp_]
                L.append("%s %s across seeds (full data): " % (sname, cmp_) + "; ".join("%s median %.3f IQR %.3f-%.3f range %.3f-%.3f"
                         % (m, v[m]["median"], v[m]["q25"], v[m]["q75"], v[m]["min"], v[m]["max"]) for m in METRICS))
        if sname in res["anchors"]:
            a = res["anchors"][sname]
            L.append("%s floors (p=%d): " % (sname, a["p"]) + "; ".join("%s p95 %.3f p99 %.3f" % (m, a["floor"][m]["p95"], a["floor"][m]["p99"]) for m in METRICS))
            L.append("%s R1: " % sname + "; ".join("%s %.3f (%.3f-%.3f)" % (m, a["R1"][m]["median"], *a["R1"][m]["ci"]) for m in METRICS))
            for hp_name in (C.PRIMARY_HP_NAME, C.SENS_HP_NAME):
                b = a[hp_name]
                for key in ("ME_boot_pair", "E_boot_pair", "ME_split_half", "E_split_half", "M_split_half"):
                    L.append("%s %s %s: " % (sname, hp_name, key) + "; ".join("%s %.3f (%.3f-%.3f)" % (m, b[key][m]["median"], *b[key][m]["ci"]) for m in METRICS))
                L.append("%s %s Spearman-Brown: " % (sname, hp_name) + "; ".join("%s %.3f" % (k, v) for k, v in b["spearman_brown"].items()))
            for m in METRICS:
                for k, v in a["ceilings"][m].items():
                    L.append("%s ceiling %s/%s: rME %.3f rE %.3f geo %.3f min %.3f C2/geo %.3f frac %.3f"
                             % (sname, m, k, v["r_mimic"], v["r_eicu"], v["geometric"], v["minimum"], v["c2_over_geometric"], v["fraction_floor_to_ceiling"]))
            L.append("%s C2 with %s eICU model: " % (sname, C.SENS_HP_NAME) + "; ".join("%s %.3f" % (m, a["C2_alt_hp_point"][m]) for m in METRICS))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=".")
    ap.add_argument("--outdir", default="rev_results")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    it = dict(B=20, S=10, S_sens=6, perm=2000, B_comp=10, seeds=6) if a.quick else dict(B=1000, S=200, S_sens=100, perm=50000, B_comp=500, seeds=30)
    os.makedirs(os.path.join(a.outdir, "local_only"), exist_ok=True)

    data = C.load_cohorts(a.datadir, "primary")
    prev = float(data["eicu"]["y"].mean())
    with open(os.path.join(a.outdir, "model", "xgb_reint48_revision.pkl"), "rb") as f:
        frozen = pickle.load(f)["model"]
    try:
        import shap
        sv = shap.TreeExplainer(frozen.named_steps["clf"]).shap_values(
            frozen.named_steps["imputer"].transform(data["eicu"]["X"].iloc[:300]))
        diff = float(np.max(np.abs(np.asarray(sv) - C.tree_shap(frozen, data["eicu"]["X"].iloc[:300]))))
        C.log("check: max |shap.TreeExplainer - xgboost pred_contribs| = %.2e" % diff)
    except Exception as e:
        C.log("check vs shap package skipped (%s)" % type(e).__name__)

    res = analyse(data, frozen, C.PRIMARY_HP, prev, it, a.jobs, a.outdir, "primary", full=True)
    lines = summary_lines(res)

    C.log("composite-outcome sensitivity (R1-2)")
    comp = C.load_cohorts(a.datadir, "composite")
    frozen_c = C.make_xgb(C.PRIMARY_HP, C.SEED_CV, n_jobs=-1).fit(comp["mimic"]["X"], comp["mimic"]["y"])
    it_c = dict(it); it_c["B"] = it["B_comp"]
    res_c = analyse(comp, frozen_c, C.PRIMARY_HP, float(comp["eicu"]["y"].mean()), it_c, a.jobs, a.outdir, "composite", full=False)
    lines += summary_lines(res_c)

    C.save_json(dict(primary={k: v for k, v in res.items() if k != "profiles"},
                     composite={k: v for k, v in res_c.items() if k != "profiles"}),
                os.path.join(a.outdir, "framework_results.json"))
    fl_rows = []
    for p in (5, 10, 15, 20, 26, 28, 40):
        fl = floors(p, it["perm"])
        fl_rows.append(dict(p=p, **{"%s_p%d" % (m, k): float(np.percentile(fl[m], k)) for m in METRICS for k in (95, 99)}))
    pd.DataFrame(fl_rows).to_csv(os.path.join(a.outdir, "floors_by_feature_count.csv"), index=False)
    lines.append("floors by feature count (Spearman p99): " + ", ".join("p=%d %.3f" % (r["p"], r["spearman_p99"]) for r in fl_rows))
    with open(os.path.join(a.outdir, "summary_rev20.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
