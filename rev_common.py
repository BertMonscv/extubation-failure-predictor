"""Shared configuration and helpers for the revision analysis.

Run everything in the `extub` environment from the folder that holds the four CSVs
(mimic_features_v3.csv, eicu_features_v3.csv, mimic_demo_v1.csv, eicu_demo_v1.csv),
or pass --datadir. Row-level outputs go to <outdir>/local_only/ and must stay on this
machine (PhysioNet DUA); everything else in <outdir> is aggregate.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

FEATURES = [
    "mv_duration_hours", "po2_min", "received_rrt", "cerebrovascular_disease",
    "sbp_mean", "po2_max", "lactate_max", "aniongap_min",
    "congestive_heart_failure", "last_fio2", "sodium_max", "sbp_max",
    "ptt_max", "spo2_mean", "platelets_max", "bun_max", "creatinine_min",
    "bicarbonate_min", "ptt_min", "potassium_min", "ph_min", "hemoglobin_min",
    "fibrinogen_min", "resp_rate_mean", "aniongap_max", "pco2_max", "pt_max",
    "inr_max",
]
BINARY = ["received_rrt", "cerebrovascular_disease", "congestive_heart_failure"]

SEED_CV = 42
SEED = 20240611
HP_M = dict(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist")
HP_E = dict(n_estimators=120, max_depth=3, learning_rate=0.05, min_child_weight=5, reg_lambda=2.0,
            subsample=0.9, colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
            tree_method="hist")
PRIMARY_HP_NAME, SENS_HP_NAME = "HP_E", "HP_M"
HPS = {"HP_M": HP_M, "HP_E": HP_E}
PRIMARY_HP, SENS_HP = HPS[PRIMARY_HP_NAME], HPS[SENS_HP_NAME]
RBO_P = 0.9
TOPK = 5
DEGENERATE_MISSING = 0.50
DEGENERATE_MODE = 0.99

CSV_NAMES = dict(mimic="mimic_features_v3.csv", eicu="eicu_features_v3.csv",
                 mimic_demo="mimic_demo_v1.csv", eicu_demo="eicu_demo_v1.csv")
OUTCOMES = dict(primary=("in_primary_reint", "y_reint48"),
                composite=("in_composite_sensitivity", "y_composite48"))


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def as_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["t", "true", "1", "1.0"])


def load_cohorts(data_dir, outcome="primary"):
    """Return dict with X/y/meta for MIMIC (development) and eICU (external)."""
    flag, ycol = OUTCOMES[outcome]
    m = pd.read_csv(os.path.join(data_dir, CSV_NAMES["mimic"]))
    e = pd.read_csv(os.path.join(data_dir, CSV_NAMES["eicu"]))
    md = pd.read_csv(os.path.join(data_dir, CSV_NAMES["mimic_demo"]))
    ed = pd.read_csv(os.path.join(data_dir, CSV_NAMES["eicu_demo"]))
    m = m.merge(md, on="stay_id", how="left", validate="one_to_one").rename(columns={"stay_id": "id"})
    e = e.merge(ed, on="patientunitstayid", how="left", validate="one_to_one").rename(columns={"patientunitstayid": "id"})
    out = {}
    for tag, df in (("mimic", m), ("eicu", e)):
        df = df[as_bool(df[flag])].reset_index(drop=True)
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            raise SystemExit("%s CSV lacks features: %s" % (tag, missing))
        X = df[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
        y = df[ycol].astype(int).to_numpy()
        sex = df["sex"].astype(str).str.upper().str[0]
        meta = pd.DataFrame({
            "id": df["id"].to_numpy(),
            "female": np.where(sex == "F", 1, np.where(sex == "M", 0, np.nan)),
            "age": pd.to_numeric(df.get("age"), errors="coerce"),
            "hospitalid": df["hospitalid"].to_numpy() if "hospitalid" in df.columns else np.nan,
        })
        out[tag] = dict(X=X, y=y, meta=meta, df=df)
        log("%s (%s): n=%d events=%d prevalence=%.4f" % (tag, outcome, len(y), int(y.sum()), y.mean()))
    return out


# ---------------------------------------------------------------- models
def make_xgb(hp, seed, n_jobs=1):
    from xgboost import XGBClassifier
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("clf", XGBClassifier(**hp, random_state=seed, n_jobs=n_jobs, verbosity=0)),
    ])


def tree_shap(pipe, X_df):
    """Path-dependent TreeSHAP from XGBoost's own implementation (pred_contribs), on the
    imputed matrix the model saw. Returns an (n, p) array of signed SHAP values (logit scale)."""
    import xgboost as xgb
    Xt = pipe.named_steps["imputer"].transform(X_df[FEATURES] if isinstance(X_df, pd.DataFrame) else X_df)
    booster = pipe.named_steps["clf"].get_booster()
    contrib = booster.predict(xgb.DMatrix(np.asarray(Xt, dtype=float)), pred_contribs=True)
    return np.asarray(contrib)[:, :-1]


# ---------------------------------------------------------------- performance metrics
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _newton_logistic(Z, y, offset=None, iters=50):
    """Unpenalised logistic regression by Newton-Raphson; Z includes the intercept column."""
    beta = np.zeros(Z.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(iters):
        eta = Z @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-12
        grad = Z.T @ (y - mu)
        H = (Z * W[:, None]).T @ Z
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def calibration_intercept_slope(y, p):
    y = np.asarray(y, float); lp = _logit(p)
    slope = _newton_logistic(np.column_stack([np.ones_like(lp), lp]), y)[1]
    citl = _newton_logistic(np.ones((len(y), 1)), y, offset=lp)[0]
    return float(citl), float(slope)


def ece(y, p, n_bins=10, scheme="quantile"):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if scheme == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    tot = 0.0
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.any():
            tot += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(tot)


def youden_thr(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def sens_target_thr(y, p, target=0.80):
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[np.argmin(fpr[ok])]]) if len(ok) else float(thr[np.argmax(tpr)])


def net_benefit(y, p, t):
    y = np.asarray(y); n = len(y); flag = np.asarray(p) >= t
    tp = np.sum(flag & (y == 1)); fp = np.sum(flag & (y == 0))
    return float(tp / n - fp / n * t / (1 - t))


def treat_all_nb(y, t):
    prev = float(np.mean(y))
    return float(prev - (1 - prev) * t / (1 - t))


def threshold_row(y, p, t):
    y = np.asarray(y); flag = np.asarray(p) >= t
    tp = int(np.sum(flag & (y == 1))); fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1))); tn = int(np.sum(~flag & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(threshold=float(t), sensitivity=sens, specificity=spec, ppv=ppv, npv=npv, f1=f1,
                net_benefit=net_benefit(y, p, t), treat_all_nb=treat_all_nb(y, t), flagged=float(flag.mean()))


def perf_summary(y, p, B=1000, seed=SEED):
    """Point estimates + percentile bootstrap CIs (stratified resampling of events/non-events)."""
    y = np.asarray(y); p = np.asarray(p, float)
    citl, slope = calibration_intercept_slope(y, p)
    point = dict(n=len(y), events=int(y.sum()), prevalence=float(y.mean()),
                 auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                 brier=brier_score_loss(y, p), cal_intercept=citl, cal_slope=slope,
                 ece_quantile=ece(y, p, 10, "quantile"), ece_width=ece(y, p, 10, "width"),
                 mean_pred=float(p.mean()))
    rng = np.random.default_rng(seed); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    keys = ["auroc", "auprc", "brier", "cal_intercept", "cal_slope", "ece_quantile"]
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yb, pb = y[idx], p[idx]
        boot["auroc"].append(roc_auc_score(yb, pb)); boot["auprc"].append(average_precision_score(yb, pb))
        boot["brier"].append(brier_score_loss(yb, pb))
        a, s = calibration_intercept_slope(yb, pb); boot["cal_intercept"].append(a); boot["cal_slope"].append(s)
        boot["ece_quantile"].append(ece(yb, pb, 10, "quantile"))
    for k in keys:
        lo, hi = np.percentile(boot[k], [2.5, 97.5]); point[k + "_lo"] = float(lo); point[k + "_hi"] = float(hi)
    return point


def recalibrate_crossfit(y, p, n_splits=5, seed=SEED):
    """Out-of-sample logistic recalibration (intercept + slope on logit), 5-fold cross-fitted."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y); lp = _logit(p); out = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(lp, y):
        a, b = _newton_logistic(np.column_stack([np.ones(len(tr)), lp[tr]]), y[tr].astype(float))
        out[te] = 1 / (1 + np.exp(-(a + b * lp[te])))
    return out


# ---------------------------------------------------------------- ranking metrics
def rbo(list_a, list_b, p=RBO_P):
    k = max(len(list_a), len(list_b)); sa, sb = set(), set(); s = 0.0
    for d in range(1, k + 1):
        if d - 1 < len(list_a): sa.add(list_a[d - 1])
        if d - 1 < len(list_b): sb.add(list_b[d - 1])
        s += (p ** (d - 1)) * (len(sa & sb) / d)
    return (1 - p) * s + (p ** k) * (len(sa & sb) / k)


def rank_metrics(a, b, names, keep=None, rbo_p=RBO_P, topk=TOPK):
    """Agreement between two importance profiles. `keep` restricts to a feature subset."""
    a = np.asarray(a, float); b = np.asarray(b, float); names = list(names)
    if keep is not None:
        sel = [i for i, f in enumerate(names) if f in set(keep)]
        a, b, names = a[sel], b[sel], [names[i] for i in sel]
    ra = [names[i] for i in np.argsort(-a)]; rb = [names[i] for i in np.argsort(-b)]
    jac = len(set(ra[:topk]) & set(rb[:topk])) / len(set(ra[:topk]) | set(rb[:topk]))
    eps = 1e-12
    return dict(spearman=float(spearmanr(a, b).correlation), rbo=float(rbo(ra, rb, rbo_p)),
                jaccard5=float(jac), pearson_log=float(pearsonr(np.log(a + eps), np.log(b + eps))[0]))


METRICS = ["spearman", "rbo", "jaccard5"]


def permutation_floor(p, n_perm=200000, seed=SEED, rbo_p=RBO_P, topk=TOPK):
    """Null distribution of each metric between a fixed ranking and a random one over p items.
    Data-independent: depends only on p (and RBO p / k)."""
    rng = np.random.default_rng(seed); base = np.arange(p)[::-1].astype(float)
    names = list(range(p)); out = {m: np.empty(n_perm) for m in METRICS}
    ra = [names[i] for i in np.argsort(-base)]
    for i in range(n_perm):
        perm = rng.permutation(p).astype(float)
        out["spearman"][i] = spearmanr(base, perm).correlation
        rb = [names[j] for j in np.argsort(-perm)]
        out["rbo"][i] = rbo(ra, rb, rbo_p)
        out["jaccard5"][i] = len(set(ra[:topk]) & set(rb[:topk])) / len(set(ra[:topk]) | set(rb[:topk]))
    return out


# ---------------------------------------------------------------- composition
def composed_indices(y, target_prev, rng):
    y = np.asarray(y); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    need_neg = int(round(len(pos) * (1 - target_prev) / target_prev))
    if need_neg <= len(neg):
        sel_pos, sel_neg = pos, rng.choice(neg, max(need_neg, 1), replace=False)
    else:
        need_pos = int(round(len(neg) * target_prev / (1 - target_prev)))
        sel_pos, sel_neg = rng.choice(pos, max(min(need_pos, len(pos)), 1), replace=False), neg
    return np.concatenate([sel_pos, sel_neg])


def composed_profile(abs_matrix, y, target_prev, rng, n_repeats):
    return np.mean([abs_matrix[composed_indices(y, target_prev, rng)].mean(axis=0)
                    for _ in range(n_repeats)], axis=0)


def degenerate_features(X, max_missing=DEGENERATE_MISSING, max_mode=DEGENERATE_MODE):
    """Pre-specified rule: >50% missing, or after median imputation one value covers >99% of rows."""
    out = []
    for f in FEATURES:
        col = X[f]
        miss = float(col.isna().mean())
        filled = col.fillna(col.median()) if col.notna().any() else col.fillna(0)
        mode_share = float(filled.value_counts(normalize=True).iloc[0]) if len(filled) else 1.0
        if miss > max_missing or mode_share > max_mode:
            out.append(dict(feature=f, share_missing=miss, mode_share=mode_share))
    return out


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
