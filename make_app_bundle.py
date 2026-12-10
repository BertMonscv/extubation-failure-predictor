"""Export the revised MIMIC-IV model for the Streamlit application (aggregate metadata only).

Reads <resdir>/model/xgb_reint48_revision.pkl (written by rev_10) and aggregate outputs in <resdir>, and
writes to <outdir>:
  model.json        the XGBoost booster in its native JSON format (no pickle in the app)
  app_meta.json     predictor order, training medians, thresholds, validation summary (aggregate numbers only)
  requirements.txt  pinned to the xgboost / numpy / pandas / matplotlib versions of this environment
Before writing, it checks on 2,000 synthetic input rows (random values, 15% missing; no patient data) that
the exported booster with median imputation reproduces the fitted pipeline's probabilities and its TreeSHAP
values (pred_contribs, as in the paper).

  conda run -n extub python make_app_bundle.py --resdir rev_results_v8 --outdir app_v2
"""
import argparse
import hashlib
import json
import os
import pickle
import platform

import numpy as np
import pandas as pd


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise SystemExit("expected one row for %s, found %d" % (kw, m.sum()))
    return df[m].iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resdir", default="rev_results_v8")
    ap.add_argument("--outdir", default="app_v2")
    a = ap.parse_args()
    import xgboost as xgb
    import matplotlib

    pkl = os.path.join(a.resdir, "model", "xgb_reint48_revision.pkl")
    with open(pkl, "rb") as f:
        b = pickle.load(f)
    pipe, feats = b["model"], list(b["features"])
    imp, clf = pipe.named_steps["imputer"], pipe.named_steps["clf"]
    med = np.asarray(imp.statistics_, float)
    booster = clf.get_booster()

    # equivalence check on synthetic rows (no patient data)
    rng = np.random.default_rng(7)
    n = 2000
    X = med * rng.uniform(0.4, 1.8, size=(n, len(feats)))
    for j, f in enumerate(feats):
        if f in ("received_rrt", "cerebrovascular_disease", "congestive_heart_failure"):
            X[:, j] = rng.integers(0, 2, n)
    X[rng.uniform(size=X.shape) < 0.15] = np.nan
    Xdf = pd.DataFrame(X, columns=feats)
    p_pipe = pipe.predict_proba(Xdf)[:, 1]
    Xi = np.where(np.isnan(X), med, X)
    names = booster.feature_names
    dm = xgb.DMatrix(Xi, feature_names=names) if names else xgb.DMatrix(Xi)
    p_app = booster.predict(dm)
    contrib = booster.predict(dm, pred_contribs=True)
    s_pipe = booster.predict(xgb.DMatrix(np.asarray(imp.transform(Xdf), float), feature_names=names) if names
                             else xgb.DMatrix(np.asarray(imp.transform(Xdf), float)), pred_contribs=True)
    margin = contrib.sum(1)
    d_p = float(np.max(np.abs(p_pipe - p_app)))
    d_s = float(np.max(np.abs(contrib - s_pipe)))
    d_add = float(np.max(np.abs(1 / (1 + np.exp(-margin)) - p_app)))
    print("check on %d synthetic rows: max |p_pipeline - p_app| %.2e; max |SHAP difference| %.2e; "
          "max |sigmoid(base + sum SHAP) - p| %.2e" % (n, d_p, d_s, d_add))
    if max(d_p, d_add) > 1e-6 or d_s > 1e-5:
        raise SystemExit("exported model does not reproduce the pipeline - nothing written")

    # aggregate validation summary
    P = pd.read_csv(os.path.join(a.resdir, "performance_primary.csv"))
    T = pd.read_csv(os.path.join(a.resdir, "thresholds.csv"))
    L = pd.read_csv(os.path.join(a.resdir, "lr_external.csv"))
    I = pd.read_csv(os.path.join(a.resdir, "internal_models.csv"))
    F = json.load(open(os.path.join(a.resdir, "framework_results.json")))["primary"]
    im, ex = row(P, cohort="MIMIC internal (pooled OOF)"), row(P, cohort="eICU external")
    rc = row(P, cohort="eICU external, recalibrated (cross-fitted)")
    thr = dict(youden=float(b["thresholds"]["youden"]), sens80=float(b["thresholds"]["sens80"]))
    op = {}
    for key, rule in (("youden", "Youden"), ("sens80", "Sens80")):
        op[key] = {}
        for c, lab in (("MIMIC internal (pooled OOF)", "mimic"), ("eICU external", "eicu")):
            r = row(T, cohort=c, rule=rule)
            op[key][lab] = dict(sensitivity=float(r.sensitivity), specificity=float(r.specificity),
                                net_benefit=float(r.net_benefit), treat_all_nb=float(r.treat_all_nb))
        rr = row(T, cohort="eICU external, recalibrated (cross-fitted)", rule=rule)
        op[key]["eicu_recalibrated"] = dict(net_benefit=float(rr.net_benefit), treat_all_nb=float(rr.treat_all_nb))
    lr_int = row(I, model="LR")
    c2 = F["point"]["all28"]["C2"]["spearman"]
    bc = F["boot"]["all28"]["C2"]["spearman"]["bc"]
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in bc):
        bc = F["boot"]["all28"]["C2"]["spearman"]["pct"]
    anchors = F["anchors"]["all28"]
    meta = dict(
        title="Reintubation after extubation following cardiac surgery (research model)",
        outcome="reintubation within 48 hours of the first extubation",
        scope="adults extubated in the ICU after CABG, valve surgery, thoracic aortic surgery or heart transplantation",
        features=feats, medians=dict(zip(feats, med.tolist())), thresholds=thr,
        training=dict(database="MIMIC-IV v3.1", n=int(b["n_train"]), events=int(b["events_train"]),
                      configuration=b.get("hp_name", ""), hp={k: v for k, v in b["hp"].items()}),
        validation=dict(
            internal=dict(n=int(im.n), events=int(im.events), auroc=float(im.auroc), lo=float(im.auroc_lo),
                          hi=float(im.auroc_hi), cal_intercept=float(im.cal_intercept), cal_slope=float(im.cal_slope)),
            external=dict(database="eICU-CRD v2.0", n=int(ex.n), events=int(ex.events), auroc=float(ex.auroc),
                          lo=float(ex.auroc_lo), hi=float(ex.auroc_hi), cal_intercept=float(ex.cal_intercept),
                          cal_slope=float(ex.cal_slope), mean_pred=float(ex.mean_pred),
                          recalibrated_auroc=float(rc.auroc)),
            logistic_regression=dict(internal_auroc=float(lr_int.auroc), external_auroc=float(row(L, cohort="eICU external").auroc)),
            operating_points=op),
        explanation_transfer=dict(c2_spearman=float(c2), c2_ci=[float(bc[0]), float(bc[1])],
                                  floor_p99=float(anchors["floor"]["spearman"]["p99"]),
                                  ceiling=float(anchors["ceilings"]["spearman"]["bootstrap_pair"]["geometric"])),
        provenance=dict(source_bundle=os.path.basename(pkl), source_md5=md5(pkl), resdir=a.resdir,
                        xgboost=xgb.__version__, python=platform.python_version()))
    os.makedirs(a.outdir, exist_ok=True)
    booster.save_model(os.path.join(a.outdir, "model.json"))
    with open(os.path.join(a.outdir, "app_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(a.outdir, "requirements.txt"), "w") as f:
        f.write("streamlit>=1.50\nxgboost==%s\nnumpy==%s\npandas==%s\nmatplotlib==%s\n"
                % (xgb.__version__, np.__version__, pd.__version__, matplotlib.__version__))
    # reload check: the JSON model alone gives the same output
    bj = xgb.Booster(); bj.load_model(os.path.join(a.outdir, "model.json"))
    d_j = float(np.max(np.abs(bj.predict(dm) - p_app)))
    print("reloaded model.json: max |difference| %.2e" % d_j)
    if d_j > 1e-6:
        raise SystemExit("model.json does not reload identically")
    print("written: %s/model.json, app_meta.json, requirements.txt (python %s, xgboost %s); source %s md5 %s"
          % (a.outdir, platform.python_version(), xgb.__version__, pkl, meta["provenance"]["source_md5"]))
    print("validation summary in app: internal AUROC %.3f, external %.3f (n %d, events %d), external CITL %.2f, "
          "slope %.2f; thresholds Youden %.4f, Sens80 %.4f"
          % (im.auroc, ex.auroc, ex.n, ex.events, ex.cal_intercept, ex.cal_slope, thr["youden"], thr["sens80"]))


if __name__ == "__main__":
    main()
