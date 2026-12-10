"""Development on MIMIC-IV and external validation on eICU-CRD (revision, primary outcome = reintubation 48 h).

  conda run -n extub python rev_10_develop_validate.py --datadir . --outdir rev_results
  add --quick for a fast plumbing check (fewer bootstrap draws).
"""
import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import rev_common as C

warnings.filterwarnings("ignore")
DCA_GRID = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]


def make_comparators():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier
    models = {
        "LR": LogisticRegression(max_iter=2000, random_state=C.SEED_CV),
        "RF": RandomForestClassifier(n_estimators=300, max_depth=8, n_jobs=-1, random_state=C.SEED_CV),
        "XGBoost": XGBClassifier(**C.PRIMARY_HP, random_state=C.SEED_CV, n_jobs=-1, verbosity=0),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=C.SEED_CV),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=C.SEED_CV),
    }
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                            colsample_bytree=0.8, n_jobs=-1, random_state=C.SEED_CV, verbosity=-1)
    except ImportError:
        C.log("lightgbm not installed -> LightGBM comparator skipped")
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                                                random_seed=C.SEED_CV, verbose=0)
    except ImportError:
        C.log("catboost not installed -> CatBoost comparator skipped")
    return models


SCALE = {"LR", "SVM", "MLP"}


def cv_oof(X, y, models):
    oof = {n: np.zeros(len(y)) for n in models}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED_CV)
    for k, (tr, va) in enumerate(skf.split(X, y), 1):
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X.iloc[tr])
        Xtr, Xva = imp.transform(X.iloc[tr]), imp.transform(X.iloc[va])
        sc = StandardScaler().fit(Xtr); Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
        for name, mdl in models.items():
            from sklearn.base import clone
            m = clone(mdl)
            if name in SCALE:
                m.fit(Xtr_s, y[tr]); oof[name][va] = m.predict_proba(Xva_s)[:, 1]
            else:
                m.fit(Xtr, y[tr]); oof[name][va] = m.predict_proba(Xva)[:, 1]
        C.log("  CV fold %d/5 done" % k)
    return oof


def xgb_oof_and_final(X, y, hp, feats):
    """XGBoost OOF (same folds as the comparators) + final model on all rows."""
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED_CV).split(X, y):
        m = C.make_xgb(hp, C.SEED_CV, n_jobs=-1).fit(X.iloc[tr][feats], y[tr])
        oof[va] = m.predict_proba(X.iloc[va][feats])[:, 1]
    final = C.make_xgb(hp, C.SEED_CV, n_jobs=-1).fit(X[feats], y)
    return oof, final


def lr_pipeline():
    from sklearn.pipeline import Pipeline
    return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, random_state=C.SEED_CV))])


def auroc_ci(y, p, B, seed=C.SEED):
    y = np.asarray(y); p = np.asarray(p); rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; a = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a.append(roc_auc_score(y[idx], p[idx]))
    return float(roc_auc_score(y, p)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def subgroup_rows(cohort, label, y, p, meta, B):
    rows = []
    groups = {"female": meta["female"] == 1, "male": meta["female"] == 0,
              "age<65": meta["age"] < 65, "age>=65": meta["age"] >= 65}
    for g, mask in groups.items():
        mask = np.asarray(mask.fillna(False)) if hasattr(mask, "fillna") else np.asarray(mask)
        yy, pp = y[mask], p[mask]
        if yy.sum() >= 5 and (yy == 0).sum() >= 5:
            a, lo, hi = auroc_ci(yy, pp, B)
            rows.append(dict(cohort=cohort, model=label, subgroup=g, n=int(mask.sum()), events=int(yy.sum()),
                             auroc=a, auroc_lo=lo, auroc_hi=hi))
        else:
            rows.append(dict(cohort=cohort, model=label, subgroup=g, n=int(mask.sum()), events=int(yy.sum()),
                             auroc=np.nan, auroc_lo=np.nan, auroc_hi=np.nan))
    return rows


def run_core(data, hp, feats, B, tag):
    """Short summary for sensitivity arms: internal OOF AUROC, external AUROC and calibration."""
    Xm, ym, Xe, ye = data["mimic"]["X"], data["mimic"]["y"], data["eicu"]["X"], data["eicu"]["y"]
    oof, final = xgb_oof_and_final(Xm, ym, hp, feats)
    pe = final.predict_proba(Xe[feats])[:, 1]
    ai = auroc_ci(ym, oof, B); ae = auroc_ci(ye, pe, B)
    a, s = C.calibration_intercept_slope(ye, pe)
    return dict(arm=tag, n_mimic=len(ym), events_mimic=int(ym.sum()), n_eicu=len(ye), events_eicu=int(ye.sum()),
                internal_auroc=ai[0], internal_lo=ai[1], internal_hi=ai[2],
                external_auroc=ae[0], external_lo=ae[1], external_hi=ae[2],
                external_cal_intercept=a, external_cal_slope=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=".")
    ap.add_argument("--outdir", default="rev_results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    B = 100 if a.quick else 1000
    os.makedirs(os.path.join(a.outdir, "local_only"), exist_ok=True)
    os.makedirs(os.path.join(a.outdir, "model"), exist_ok=True)
    feats = C.FEATURES

    data = C.load_cohorts(a.datadir, "primary")
    Xm, ym, Xe, ye = data["mimic"]["X"], data["mimic"]["y"], data["eicu"]["X"], data["eicu"]["y"]

    # 1. missingness and degenerate-feature rule
    miss = pd.DataFrame({"feature": feats,
                         "missing_mimic": [float(Xm[f].isna().mean()) for f in feats],
                         "missing_eicu": [float(Xe[f].isna().mean()) for f in feats]})
    miss.to_csv(os.path.join(a.outdir, "missingness.csv"), index=False)
    degen = {"mimic": C.degenerate_features(Xm), "eicu": C.degenerate_features(Xe)}
    C.save_json(degen, os.path.join(a.outdir, "degenerate_features.json"))
    C.log("degenerate features: MIMIC %s | eICU %s" % ([d["feature"] for d in degen["mimic"]],
                                                      [d["feature"] for d in degen["eicu"]]))

    # 2. internal validation: 7 model families, pooled OOF
    C.log("internal 5-fold CV, comparators")
    oof = cv_oof(Xm[feats], ym, make_comparators())
    rows = []
    for name, p in oof.items():
        auc, lo, hi = auroc_ci(ym, p, B)
        citl, slope = C.calibration_intercept_slope(ym, p)
        rows.append(dict(model=name, auroc=auc, auroc_lo=lo, auroc_hi=hi, auprc=float(
            __import__("sklearn.metrics", fromlist=["average_precision_score"]).average_precision_score(ym, p)),
            brier=float(np.mean((p - ym) ** 2)), cal_intercept=citl, cal_slope=slope))
    pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "internal_models.csv"), index=False)

    # 3. primary XGBoost: OOF, thresholds, final model
    C.log("primary XGBoost (%s)" % C.PRIMARY_HP_NAME)
    oof_x, final = xgb_oof_and_final(Xm, ym, C.PRIMARY_HP, feats)
    thr_y, thr_s = C.youden_thr(ym, oof_x), C.sens_target_thr(ym, oof_x)
    pe = final.predict_proba(Xe[feats])[:, 1]
    pe_recal = C.recalibrate_crossfit(ye, pe)

    perf = []
    for cohort, y, p in (("MIMIC internal (pooled OOF)", ym, oof_x), ("eICU external", ye, pe),
                         ("eICU external, recalibrated (cross-fitted)", ye, pe_recal)):
        perf.append(dict(cohort=cohort, **C.perf_summary(y, p, B)))
    pd.DataFrame(perf).to_csv(os.path.join(a.outdir, "performance_primary.csv"), index=False)

    thr_rows = []
    for cohort, y, p in (("MIMIC internal (pooled OOF)", ym, oof_x), ("eICU external", ye, pe),
                         ("eICU external, recalibrated (cross-fitted)", ye, pe_recal)):
        for lab, t in (("Youden", thr_y), ("Sens80", thr_s), ("0.5", 0.5)):
            thr_rows.append(dict(cohort=cohort, rule=lab, **C.threshold_row(y, p, t)))
    pd.DataFrame(thr_rows).to_csv(os.path.join(a.outdir, "thresholds.csv"), index=False)

    dca = []
    for cohort, y, p in (("MIMIC internal (pooled OOF)", ym, oof_x), ("eICU external", ye, pe),
                         ("eICU external, recalibrated (cross-fitted)", ye, pe_recal)):
        for t in sorted(set(DCA_GRID + [round(thr_y, 4), round(thr_s, 4)])):
            dca.append(dict(cohort=cohort, threshold=t, nb_model=C.net_benefit(y, p, t),
                            nb_treat_all=C.treat_all_nb(y, t), nb_treat_none=0.0))
    pd.DataFrame(dca).to_csv(os.path.join(a.outdir, "dca.csv"), index=False)

    # 4. comparators externally (LR), subgroups
    lr = lr_pipeline().fit(Xm[feats], ym); pe_lr = lr.predict_proba(Xe[feats])[:, 1]
    lr_ext = dict(cohort="eICU external", model="LR (refit on full MIMIC)", **C.perf_summary(ye, pe_lr, B))
    pd.DataFrame([lr_ext]).to_csv(os.path.join(a.outdir, "lr_external.csv"), index=False)
    sub = subgroup_rows("MIMIC internal (pooled OOF)", "XGBoost", ym, oof_x, data["mimic"]["meta"], B)
    sub += subgroup_rows("eICU external", "XGBoost", ye, pe, data["eicu"]["meta"], B)
    pd.DataFrame(sub).to_csv(os.path.join(a.outdir, "subgroups.csv"), index=False)

    # 5. sensitivity arms (summaries)
    C.log("sensitivity arms")
    sens = [run_core(data, C.SENS_HP, feats, B, "XGBoost %s (sensitivity configuration)" % C.SENS_HP_NAME)]
    feats_red = [f for f in feats if f not in ("lactate_max", "fibrinogen_min")]
    sens.append(run_core(data, C.PRIMARY_HP, feats_red, B, "drop lactate_max, fibrinogen_min"))
    keep = np.asarray(data["eicu"]["meta"]["hospitalid"] != 443)
    a443 = auroc_ci(ye[keep], pe[keep], B)
    sens.append(dict(arm="eICU without hospital 443 (same model)", n_eicu=int(keep.sum()),
                     events_eicu=int(ye[keep].sum()), external_auroc=a443[0], external_lo=a443[1], external_hi=a443[2]))
    comp = C.load_cohorts(a.datadir, "composite")
    sens.append(run_core(comp, C.PRIMARY_HP, feats, B, "composite outcome (reintubation or death 48 h)"))
    pd.DataFrame(sens).to_csv(os.path.join(a.outdir, "sensitivity_performance.csv"), index=False)

    # 6. save model bundle + row-level predictions (local only)
    bundle = dict(model=final, features=feats, thresholds=dict(youden=thr_y, sens80=thr_s, default=0.5),
                  outcome="reintubation within 48 h of extubation (y_reint48)",
                  train_medians=dict(zip(feats, final.named_steps["imputer"].statistics_.tolist())),
                  hp=C.PRIMARY_HP, hp_name=C.PRIMARY_HP_NAME, n_train=int(len(ym)), events_train=int(ym.sum()),
                  scope="extubation after cardiac surgery (CABG, valve, thoracic aortic) in adult ICU patients")
    with open(os.path.join(a.outdir, "model", "xgb_reint48_revision.pkl"), "wb") as f:
        pickle.dump(bundle, f)
    pd.DataFrame({"id": data["mimic"]["meta"]["id"], "y": ym, "oof_xgb": oof_x, **{"oof_" + k: v for k, v in oof.items()}}
                 ).to_csv(os.path.join(a.outdir, "local_only", "mimic_oof_predictions.csv"), index=False)
    pd.DataFrame({"id": data["eicu"]["meta"]["id"], "hospitalid": data["eicu"]["meta"]["hospitalid"], "y": ye,
                  "p_xgb": pe, "p_xgb_recal": pe_recal, "p_lr": pe_lr}
                 ).to_csv(os.path.join(a.outdir, "local_only", "eicu_predictions.csv"), index=False)

    # 7. aggregate summary for pasting into the chat
    P = pd.DataFrame(perf).set_index("cohort")
    lines = ["== rev_10 summary (aggregate only) ==",
             "primary configuration %s | MIMIC n=%d events=%d | eICU n=%d events=%d" % (C.PRIMARY_HP_NAME, len(ym), ym.sum(), len(ye), ye.sum()),
             "thresholds from MIMIC OOF: Youden=%.4f Sens80=%.4f" % (thr_y, thr_s)]
    for cohort, r in P.iterrows():
        lines.append("%s: AUROC %.3f (%.3f-%.3f) AUPRC %.3f Brier %.4f CITL %.2f slope %.2f ECE(q) %.4f ECE(w) %.4f"
                     % (cohort, r.auroc, r.auroc_lo, r.auroc_hi, r.auprc, r.brier, r.cal_intercept, r.cal_slope,
                        r.ece_quantile, r.ece_width))
    lines.append("internal comparators: " + "; ".join("%s %.3f" % (r["model"], r["auroc"]) for r in rows))
    lines.append("LR external AUROC %.3f (%.3f-%.3f)" % (lr_ext["auroc"], lr_ext["auroc_lo"], lr_ext["auroc_hi"]))
    for r in sens:
        lines.append("sensitivity | %s: internal %s external %.3f (%.3f-%.3f) ext CITL %s slope %s"
                     % (r["arm"], ("%.3f" % r["internal_auroc"]) if "internal_auroc" in r else "-",
                        r["external_auroc"], r["external_lo"], r["external_hi"],
                        ("%.2f" % r["external_cal_intercept"]) if "external_cal_intercept" in r else "-",
                        ("%.2f" % r["external_cal_slope"]) if "external_cal_slope" in r else "-"))
    D = pd.DataFrame(dca)
    for cohort in D.cohort.unique():
        d = D[D.cohort == cohort]
        for t in (round(thr_y, 4), round(thr_s, 4)):
            r = d[np.isclose(d.threshold, t)].iloc[0]
            lines.append("DCA %s t=%.4f: model NB %.5f vs treat-all %.5f" % (cohort, t, r.nb_model, r.nb_treat_all))
        for t in (0.02, 0.03, 0.05, 0.10):
            r = d[np.isclose(d.threshold, t)].iloc[0]
            lines.append("DCA %s t=%.2f: model NB %.5f vs treat-all %.5f" % (cohort, t, r.nb_model, r.nb_treat_all))
    lines.append("degenerate: MIMIC %s | eICU %s" % ([d["feature"] for d in degen["mimic"]], [d["feature"] for d in degen["eicu"]]))
    with open(os.path.join(a.outdir, "summary_rev10.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
