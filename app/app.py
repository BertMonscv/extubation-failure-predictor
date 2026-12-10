"""Streamlit application: reintubation within 48 hours after extubation following cardiac surgery.

Runs the revised research model exported by make_app_bundle.py: the XGBoost booster (model.json) with
training-median imputation, and per-patient TreeSHAP from xgboost's pred_contribs, as in the paper.
All numbers shown about the model's performance come from app_meta.json (aggregate results only).
For research and educational use only; not for clinical decision-making.

  streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

HERE = Path(__file__).resolve().parent
UP, DOWN, INK, INK2 = "#ec4647", "#257de0", "#191919", "#666666"
LAB_WIN = "lowest or highest value from 6 hours before ICU admission to extubation"
VIT_WIN = "from ICU admission to extubation, summarised over hourly means"

# feature: (label, unit, section, min, max, step, decimals, help)
SPEC = {
    "mv_duration_hours": ("Invasive ventilation, ICU admission to extubation", "h", "Ventilation", 0.0, 500.0, 0.5, 1,
                          "Time from ICU admission to the first extubation"),
    "last_fio2": ("Last ventilator FiO2 before extubation", "%", "Ventilation", 21.0, 100.0, 1.0, 0,
                  "Last FiO2 set on the ventilator during the first invasive episode"),
    "po2_min": ("PaO2, minimum", "mmHg", "Arterial blood gas", 15.0, 700.0, 1.0, 0, LAB_WIN),
    "po2_max": ("PaO2, maximum", "mmHg", "Arterial blood gas", 15.0, 800.0, 1.0, 0, LAB_WIN),
    "pco2_max": ("PaCO2, maximum", "mmHg", "Arterial blood gas", 10.0, 150.0, 0.5, 1, LAB_WIN),
    "ph_min": ("pH, minimum", "", "Arterial blood gas", 6.50, 7.80, 0.01, 2, LAB_WIN),
    "lactate_max": ("Lactate, maximum (any specimen)", "mmol/L", "Arterial blood gas", 0.1, 30.0, 0.1, 1, LAB_WIN),
    "hemoglobin_min": ("Haemoglobin, minimum", "g/dL", "Haematology and coagulation", 2.0, 22.0, 0.1, 1, LAB_WIN),
    "platelets_max": ("Platelets, maximum", "x10^9/L", "Haematology and coagulation", 1.0, 1500.0, 1.0, 0, LAB_WIN),
    "ptt_min": ("aPTT, minimum", "s", "Haematology and coagulation", 10.0, 250.0, 0.5, 1, LAB_WIN),
    "ptt_max": ("aPTT, maximum", "s", "Haematology and coagulation", 10.0, 250.0, 0.5, 1, LAB_WIN),
    "pt_max": ("Prothrombin time, maximum", "s", "Haematology and coagulation", 5.0, 150.0, 0.1, 1, LAB_WIN),
    "inr_max": ("INR, maximum", "", "Haematology and coagulation", 0.5, 20.0, 0.05, 2, LAB_WIN),
    "fibrinogen_min": ("Fibrinogen, minimum", "mg/dL", "Haematology and coagulation", 20.0, 1500.0, 1.0, 0, LAB_WIN),
    "sodium_max": ("Sodium, maximum", "mmol/L", "Chemistry", 100.0, 190.0, 1.0, 0, LAB_WIN),
    "potassium_min": ("Potassium, minimum", "mmol/L", "Chemistry", 1.0, 9.0, 0.1, 1, LAB_WIN),
    "bicarbonate_min": ("Bicarbonate, minimum", "mmol/L", "Chemistry", 1.0, 60.0, 0.5, 0, LAB_WIN),
    "aniongap_min": ("Anion gap, minimum", "mmol/L", "Chemistry", -10.0, 60.0, 0.5, 0, LAB_WIN),
    "aniongap_max": ("Anion gap, maximum", "mmol/L", "Chemistry", -10.0, 70.0, 0.5, 0, LAB_WIN),
    "bun_max": ("Blood urea nitrogen, maximum", "mg/dL", "Chemistry", 1.0, 300.0, 1.0, 0, LAB_WIN),
    "creatinine_min": ("Creatinine, minimum", "mg/dL", "Chemistry", 0.1, 25.0, 0.05, 2, LAB_WIN),
    "sbp_mean": ("Systolic blood pressure, mean", "mmHg", "Vital signs", 40.0, 250.0, 1.0, 0, VIT_WIN),
    "sbp_max": ("Systolic blood pressure, maximum", "mmHg", "Vital signs", 40.0, 300.0, 1.0, 0, VIT_WIN),
    "spo2_mean": ("SpO2, mean", "%", "Vital signs", 50.0, 100.0, 0.1, 1, VIT_WIN),
    "resp_rate_mean": ("Respiratory rate, mean", "/min", "Vital signs", 2.0, 60.0, 0.1, 1, VIT_WIN),
    "congestive_heart_failure": ("Congestive heart failure", "", "Comorbidity and renal support", 0, 1, 1, 0,
                                 "Charlson comorbidity, from diagnosis codes"),
    "cerebrovascular_disease": ("Cerebrovascular disease", "", "Comorbidity and renal support", 0, 1, 1, 0,
                                "Charlson comorbidity, from diagnosis codes"),
    "received_rrt": ("Renal replacement therapy", "", "Comorbidity and renal support", 0, 1, 1, 0,
                     "Started before extubation, or chronic dialysis"),
}
BINARY = ("congestive_heart_failure", "cerebrovascular_disease", "received_rrt")
SECTIONS = ["Ventilation", "Arterial blood gas", "Haematology and coagulation", "Chemistry", "Vital signs",
            "Comorbidity and renal support"]

st.set_page_config(page_title="Reintubation after cardiac surgery (research model)", layout="wide")


@st.cache_resource
def load():
    meta = json.loads((HERE / "app_meta.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(HERE / "model.json"))
    missing = [f for f in meta["features"] if f not in SPEC]
    if missing:
        raise RuntimeError("app_meta.json lists predictors without an input definition: %s" % missing)
    return meta, booster


def label(f):
    lab, unit = SPEC[f][0], SPEC[f][1]
    return "%s (%s)" % (lab, unit) if unit else lab


def pct(x, d=1):
    return ("%." + str(d) + "f%%") % (100 * x)


def predict(booster, x):
    names = booster.feature_names
    dm = xgb.DMatrix(x.reshape(1, -1), feature_names=names) if names else xgb.DMatrix(x.reshape(1, -1))
    p = float(booster.predict(dm)[0])
    contrib = booster.predict(dm, pred_contribs=True)[0]
    return p, np.asarray(contrib[:-1], float), float(contrib[-1])


def sidebar(meta):
    v, t = meta["validation"], meta["training"]
    i, e, lr = v["internal"], v["external"], v["logistic_regression"]
    with st.sidebar:
        st.markdown("### Research and educational use only")
        st.warning("This model is not a clinical tool. Do not use it to make decisions about individual patients.")
        st.markdown("**Predicts** the probability of %s, at the moment of extubation, in %s. Predictors use only "
                    "information recorded up to extubation." % (meta["outcome"], meta["scope"]))
        st.markdown("**Model.** XGBoost (%d trees, depth %d) trained on %s: %d stays, %d reintubations. Missing "
                    "values are replaced by the training median." % (t["hp"]["n_estimators"], t["hp"]["max_depth"],
                                                                     t["database"], t["n"], t["events"]))
        st.markdown("**Validation**")
        st.markdown(
            "- Internal (5-fold, out of fold): AUROC %.3f (95%% CI %.3f-%.3f); calibration intercept %.2f, slope %.2f\n"
            "- External, %s (%d stays, %d reintubations): AUROC %.3f (%.3f-%.3f); calibration intercept %.2f, "
            "slope %.2f; mean predicted risk %s against an observed %s\n"
            "- Logistic regression on the same predictors: AUROC %.3f internal, %.3f external"
            % (i["auroc"], i["lo"], i["hi"], i["cal_intercept"], i["cal_slope"], e["database"], e["n"], e["events"],
               e["auroc"], e["lo"], e["hi"], e["cal_intercept"], e["cal_slope"], pct(e["mean_pred"]),
               pct(e["events"] / e["n"]), lr["internal_auroc"], lr["external_auroc"]))
        x = meta["explanation_transfer"]
        st.markdown("**Does the explanation transfer?** A model trained independently on %s ranked the predictors' "
                    "importance with a Spearman correlation of %.2f (95%% CI %.2f to %.2f) to this model's ranking; "
                    "the chance floor (99th percentile) is %.2f and the ceiling set by sampling noise %.2f. "
                    "The per-patient explanation describes this fitted model, not how reintubation risk arises in "
                    "other hospitals." % (e["database"], x["c2_spearman"], x["c2_ci"][0], x["c2_ci"][1],
                                          x["floor_p99"], x["ceiling"]))
        pv = meta["provenance"]
        st.caption("Model file exported from %s (md5 %s), xgboost %s." % (pv["source_bundle"], pv["source_md5"][:8],
                                                                         pv["xgboost"]))


def inputs(meta):
    med = meta["medians"]
    cont = [f for f in meta["features"] if f not in BINARY]
    not_measured = st.multiselect(
        "Predictors not measured (the model then uses the training median, as it did for missing values in the study)",
        options=cont, format_func=label, key="not_measured")
    values = {}
    with st.form("patient"):
        for sec in SECTIONS:
            feats = [f for f in meta["features"] if SPEC[f][2] == sec]
            with st.expander(sec, expanded=sec in ("Ventilation", "Comorbidity and renal support")):
                cols = st.columns(2)
                for k, f in enumerate(feats):
                    lab, unit, _, lo, hi, step, dec, hlp = SPEC[f]
                    with cols[k % 2]:
                        if f in BINARY:
                            values[f] = float(st.radio(lab, [0, 1], index=int(round(med[f])), horizontal=True,
                                                       format_func=lambda z: "Yes" if z else "No", help=hlp,
                                                       key="in_" + f))
                        else:
                            m = float(med[f])
                            values[f] = st.number_input(label(f), min_value=float(min(lo, m)), max_value=float(max(hi, m)),
                                                        value=m, step=float(step), format="%%.%df" % dec, help=hlp,
                                                        disabled=f in not_measured, key="in_" + f)
        go = st.form_submit_button("Estimate risk and explain", type="primary")
    for f in not_measured:
        values[f] = np.nan
    return go, values


def results(meta, booster, values):
    feats, med = meta["features"], meta["medians"]
    x = np.array([values[f] for f in feats], float)
    imputed = np.isnan(x)
    xi = np.where(imputed, [med[f] for f in feats], x)
    p, sv, base = predict(booster, xi)
    v, thr = meta["validation"], meta["thresholds"]
    st.subheader("Estimated risk")
    c1, c2 = st.columns([1, 2])
    c1.metric("Probability of reintubation within 48 hours", pct(p))
    obs_m = v["internal"]["events"] / v["internal"]["n"]
    obs_e = v["external"]["events"] / v["external"]["n"]
    note = "Observed rate: %s in the %s development cohort, %s in %s." % (
        pct(obs_m), meta["training"]["database"], pct(obs_e), v["external"]["database"])
    if v["external"]["mean_pred"] < obs_e:
        note += " In %s the model's predictions were too low on average (mean predicted %s)." % (
            v["external"]["database"], pct(v["external"]["mean_pred"]))
    c2.markdown(note)
    op = v["operating_points"]
    rows = []
    for key, name in (("youden", "Youden"), ("sens80", "80% sensitivity")):
        o = op[key]
        rows.append({"Study threshold": "%s: %s" % (name, pct(thr[key], 2)),
                     "This estimate": "above" if p >= thr[key] else "below",
                     "Sensitivity / specificity, MIMIC-IV": "%.2f / %.2f" % (o["mimic"]["sensitivity"], o["mimic"]["specificity"]),
                     "Sensitivity / specificity, eICU-CRD": "%.2f / %.2f" % (o["eicu"]["sensitivity"], o["eicu"]["specificity"]),
                     "Net benefit in eICU-CRD: model vs treat all": "%.4f vs %.4f" % (o["eicu"]["net_benefit"], o["eicu"]["treat_all_nb"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Thresholds were derived from out-of-fold predictions in MIMIC-IV. They are reported for orientation "
               "only and are not recommendations.")

    st.subheader("How this model arrived at the estimate")
    order = np.argsort(-np.abs(sv))
    top = list(order[:12])
    rest = float(sv[order[12:]].sum())
    def shown(j):
        f = feats[j]
        if f in BINARY:
            return "yes" if xi[j] >= 0.5 else "no"
        return (("%%.%df" % SPEC[f][6]) % xi[j]) + (" " + SPEC[f][1] if SPEC[f][1] else "")
    names = ["%s = %s%s" % (SPEC[feats[j]][0], shown(j), " (median)" if imputed[j] else "") for j in top]
    vals = [float(sv[j]) for j in top]
    names.append("%d other predictors" % (len(feats) - 12)); vals.append(rest)
    fig, ax = plt.subplots(figsize=(8.6, 0.36 * len(vals) + 1.1))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.62, color=[UP if s > 0 else DOWN for s in vals])
    lim = max(0.05, max(abs(s) for s in vals)) * 1.35
    for yy, s in zip(y, vals):
        ax.text(s + (0.012 * lim if s >= 0 else -0.012 * lim), yy, "%+.2f" % s, va="center",
                ha="left" if s >= 0 else "right", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8, color=INK); ax.set_xlim(-lim, lim)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Contribution to the log-odds (SHAP value): right raises, left lowers the estimate", fontsize=8,
                  color=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=8, colors=INK2); ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    margin = base + float(sv.sum())
    st.caption("Baseline log-odds %.2f + sum of contributions %+.2f = %.2f, i.e. a probability of %s. SHAP values "
               "describe this fitted model; they are not causal effects." % (base, float(sv.sum()), margin,
                                                                           pct(1 / (1 + np.exp(-margin)))))
    with st.expander("All predictors"):
        st.dataframe(pd.DataFrame({
            "Predictor": [label(f) for f in feats],
            "Value used": [("%%.%df" % SPEC[f][6]) % xi[k] if f not in BINARY else ("yes" if xi[k] >= 0.5 else "no")
                           for k, f in enumerate(feats)],
            "Training median used": ["yes" if imputed[k] else "" for k in range(len(feats))],
            "SHAP (log-odds)": np.round(sv, 3)}).iloc[np.argsort(-np.abs(sv))],
            hide_index=True, width="stretch")


def main():
    meta, booster = load()
    sidebar(meta)
    st.title(meta["title"])
    st.caption("Revised research model; the article and code are listed in the repository README. Defaults are "
               "the training medians; enter the values recorded before extubation.")
    go, values = inputs(meta)
    if go:
        st.session_state["values"] = values
    if "values" in st.session_state:
        results(meta, booster, st.session_state["values"])
    else:
        st.info("Enter the patient's values, then choose \"Estimate risk and explain\".")


main()
