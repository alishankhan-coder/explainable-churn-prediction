"""Streamlit dashboard: Explainable Machine Learning for Customer Churn Prediction (MSc project).

Presentation layer only. It reads saved, frozen project outputs through ``dashboard.data`` and never trains,
scores, explains or generates anything. Run from the project root:

    streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as D

st.set_page_config(page_title="Churn XAI Dashboard", page_icon="📊", layout="wide")

CAUSAL_NOTE = ("These explanations describe how the trained model produced its prediction. "
               "They do not establish that a feature causes customer churn.")
WEAK_R2, MODERATE_R2 = 0.3, 0.5          # display heuristics for LIME local fit (not a project result)
SECTIONS = ["1 · Project overview", "2 · Customer explorer", "3 · Explainability", "4 · Counterfactual analysis"]
CONFIG_LABEL = {"telco": {"C1": "C1: Contract may change", "C2": "C2: Contract fixed",
                          "S1": "S1: as C1, ChargesDeviation recomputed (sensitivity)"},
                "kkbox": {"C1": "C1: renewal set-up (auto-renew, payment channel)",
                          "C2": "C2: C1 + observed discount"}}
ACTION_LABEL = {"enable_auto_renew": "Prompt user to enable auto-renew (+ channel switch if needed)",
                "switch_payment_only": "Switch payment channel only",
                "discount_only": "Discount only (observed price point)",
                "auto_renew_plus_discount": "Enable auto-renew + discount"}


# --------------------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def c_metrics(ds, subset="all"):
    return D.metrics(ds, subset)


@st.cache_data(show_spinner="Loading saved test-cohort predictions…")
def c_predictions(ds):
    return D.predictions(ds)


@st.cache_data(show_spinner="Loading test-cohort feature values…")
def c_features(ds):
    return D.feature_values(ds)


@st.cache_data(show_spinner=False)
def c_global(ds, model):
    return D.global_shap(ds, model)


@st.cache_data(show_spinner=False)
def c_local_rows(ds):
    return D.local_rows(ds)


@st.cache_data(show_spinner=False)
def c_local(ds, model, row):
    return D.local_explanation(ds, model, row)


@st.cache_data(show_spinner=False)
def c_cf_customers(ds):
    return D.cf_customers(ds)


@st.cache_data(show_spinner=False)
def c_cf_summary(ds, model, config, row):
    return D.cf_summary(ds, model, config, row)


@st.cache_data(show_spinner="Loading saved counterfactuals…")
def c_cf_scenarios(ds, model, config, row):
    return D.cf_scenarios(ds, model, config, row)


def safe(fn, *args, what="this view"):
    """Call a loader; show a clear message instead of failing if a saved artefact is missing."""
    try:
        return fn(*args)
    except D.ArtefactMissing as e:
        st.warning(f"{what.capitalize()} is unavailable: {e}")
    except Exception as e:  # unexpected schema problems: report, do not crash the page
        st.error(f"Could not load {what}: {type(e).__name__}: {e}")
    return None


def mlabel(m):
    return D.MODEL_LABEL.get(m, m)


def prob_chart(p, threshold, title="Predicted churn probability"):
    fig = go.Figure(go.Bar(x=[p], y=["risk"], orientation="h", marker_color="#d9534f" if p >= threshold else "#2b7bba",
                           text=[f"{p:.1%}"], textposition="inside" if p > 0.85 else "outside",
                           hovertemplate="p = %{x:.4f}<extra></extra>"))
    fig.add_vline(x=threshold, line_dash="dash", line_color="#444",
                  annotation_text=f"frozen threshold {threshold:.3f}", annotation_position="top")
    fig.update_layout(title=title, xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(visible=False),
                      height=170, margin=dict(l=10, r=10, t=50, b=30), showlegend=False)
    return fig


def hbar(df, x, y, title, signed=False, xfmt=".3f"):
    df = df.iloc[::-1]
    colors = (np.where(df[x] >= 0, "#d9534f", "#2b7bba") if signed else "#2b7bba")
    fig = go.Figure(go.Bar(x=df[x], y=df[y], orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:" + xfmt + "}<extra></extra>"))
    fig.update_layout(title=title, height=max(260, 32 * len(df) + 90), margin=dict(l=10, r=10, t=50, b=30))
    if signed:
        fig.add_vline(x=0, line_color="#999")
    return fig


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("Churn XAI dashboard")
section = st.sidebar.radio("Section", SECTIONS)
ds = st.sidebar.radio("Dataset", D.DATASETS, format_func=lambda d: D.DATASET_LABEL[d])
st.sidebar.caption("Presentation of saved, frozen results only. Nothing is retrained, rescored or regenerated.")
st.sidebar.markdown(
    "**Test cohorts**\n- Telco: 1,409 held-out customers\n- KKBox: 85,663 users, February 2017")


# --------------------------------------------------------------------------- 1. overview
def overview():
    st.title("Explainable Machine Learning for Customer Churn Prediction")
    st.markdown(
        "MSc project (University of the West of Scotland). Six model families were trained on two subscription "
        "datasets: **IBM Telco** (a customer snapshot) and **KKBox** (monthly music-streaming cohorts). The models "
        "were frozen before a single test evaluation. Their explanations (SHAP, LIME) were then tested for "
        "stability, agreement and faithfulness, and DiCE counterfactuals were evaluated for feasibility and realism. "
        "This dashboard presents those saved results.")
    m = safe(c_metrics, ds, what="the saved test metrics")
    if m is None:
        return
    model = st.selectbox("Model", list(m.model), index=list(m.model).index("catboost") if "catboost" in set(m.model)
                         else 0, format_func=mlabel)
    r = m[m.model == model].iloc[0]
    cols = st.columns(4)
    cols[0].metric("PR-AUC", f"{r.pr_auc:.3f}")
    cols[1].metric("ROC-AUC", f"{r.roc_auc:.3f}")
    cols[2].metric("F1 (frozen threshold)", f"{r.f1:.3f}")
    cols[3].metric("Brier score", f"{r.brier:.4f}")
    st.caption(f"{D.DATASET_LABEL[ds]} test set · churn prevalence {r.prevalence:.1%} · frozen threshold "
               f"{r.threshold:.3f} · CatBoost is the pre-specified reference model in both datasets.")

    st.subheader("Model comparison (final test, saved results)")
    show = m.drop(columns=[c for c in ["prevalence", "mean_pred"] if c in m.columns])
    show.insert(0, "Model", show.pop("model").map(mlabel))
    rename = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1", "brier": "Brier", "ece": "ECE",
              "recall_top10": "Recall@top10%", "precision_top10": "Precision@top10%", "threshold": "Threshold",
              "mean_pred": "Mean predicted p", "prevalence": "Prevalence", "pr_auc_lo": "PR-AUC 95% CI low",
              "pr_auc_hi": "PR-AUC 95% CI high"}
    st.dataframe(show.rename(columns=rename).style.format(precision=4), hide_index=True, width="stretch")
    st.info(
        "**PR-AUC is not comparable across datasets.** Its no-skill baseline equals the churn prevalence: about "
        "26.5% for Telco and 3.5% for KKBox (February 2017). The churn definitions also differ: Telco's churn flag "
        "is supplied with the data, whereas KKBox churn means no renewal within 30 days of expiry. Compare models "
        "within a dataset, not levels across datasets.")
    if ds == "kkbox":
        with st.expander("KKBox: seen vs unseen users (saved subgroup metrics)"):
            for sub, label in [("seen", "Seen in Aug–Dec 2016 development data"), ("unseen", "New in February 2017")]:
                s = safe(c_metrics, ds, sub, what=f"the {sub}-user metrics")
                if s is not None:
                    st.markdown(f"**{label}** (prevalence {s.prevalence.iloc[0]:.1%})")
                    st.dataframe(s[["model", "pr_auc", "roc_auc", "f1", "brier"]].assign(model=s.model.map(mlabel))
                                 .style.format(precision=4), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- 2. customer explorer
def explorer():
    st.title("Customer explorer")
    st.caption("Saved predictions of the frozen models on the test cohort. Nothing is rescored.")
    pred = safe(c_predictions, ds, what="the saved test predictions")
    m = safe(c_metrics, ds, what="the saved thresholds")
    if pred is None or m is None:
        return
    thr = dict(zip(m.model, m.threshold))
    model = st.selectbox("Model", [x for x in D.MODELS if f"p__{x}" in pred.columns], format_func=mlabel)
    pcol = f"p__{model}"
    c1, c2 = st.columns([1, 2])
    flt = c1.radio("Show customers", ["Highest predicted risk", "Flagged by this model", "Actual churners",
                                      "Not flagged", "All (search by ID)"])
    query = c2.text_input("Search by customer ID or row number (optional)").strip()
    sub = pred
    if flt == "Flagged by this model":
        sub = pred[pred[pcol] >= thr[model]]
    elif flt == "Actual churners":
        sub = pred[pred.y == 1]
    elif flt == "Not flagged":
        sub = pred[pred[pcol] < thr[model]]
    if query:
        sub = sub[sub.customer.str.contains(query, regex=False) | (sub.row.astype(str) == query)]
    sub = sub.sort_values(pcol, ascending=False).head(500)
    if sub.empty:
        st.info("No saved prediction records match this filter.")
        return
    c2.caption(f"Showing up to 500 of the matching records, sorted by predicted risk ({len(pred):,} in the cohort).")
    row = st.selectbox("Customer", list(sub.row), format_func=lambda r: (
        f"row {r} · {D.short_id(ds, pred.at[r, 'customer'])} · p = {pred.at[r, pcol]:.3f}"))
    rec = pred.loc[row]
    p, t = float(rec[pcol]), float(thr[model])
    a, b, c, d = st.columns(4)
    a.metric("Customer", D.short_id(ds, rec.customer))
    b.metric("Predicted churn probability", f"{p:.1%}")
    c.metric("Risk category", "Flagged" if p >= t else "Not flagged", help=D.risk_band(p, t))
    d.metric("Actual outcome (test label)", "Churned" if int(rec.y) == 1 else "Stayed")
    st.caption(f"Dataset: {D.DATASET_LABEL[ds]} · model: {mlabel(model)} · row {row}"
               + (f" · {rec.segment} user" if ds == "kkbox" else "")
               + ". The actual outcome was not available at prediction time.")
    st.plotly_chart(prob_chart(p, t), width="stretch")
    with st.expander("Predicted probability under all six frozen models"):
        allp = pd.DataFrame({"Model": [mlabel(x) for x in D.MODELS],
                             "p": [float(rec[f"p__{x}"]) for x in D.MODELS],
                             "Threshold": [float(thr[x]) for x in D.MODELS]})
        allp["Flagged"] = allp.p >= allp.Threshold
        st.dataframe(allp.style.format({"p": "{:.4f}", "Threshold": "{:.4f}"}), hide_index=True)
    with st.expander("Feature values for this customer"):
        fv = safe(c_features, ds, what="the feature values")
        if fv is not None:
            st.dataframe(fv.loc[[row]].T.rename(columns={row: "value"}).astype(str), width="stretch")
            if ds == "telco":
                st.caption("ChargesDeviation = TotalCharges − tenure × MonthlyCharges (project definition).")


# --------------------------------------------------------------------------- 3. explainability
def explainability():
    st.title("Explainability")
    st.warning(CAUSAL_NOTE)
    model = st.selectbox("Model", D.MODELS, format_func=mlabel)
    view = st.radio("View", ["Global explanations", "Local explanations"], horizontal=True)
    if view == "Global explanations":
        g = safe(c_global, ds, model, what="the saved global SHAP importance")
        if g is not None and not g.empty:
            st.plotly_chart(hbar(g, "mean_abs_shap", "feature",
                                 f"Top 10 features by mean |SHAP| · {mlabel(model)} · {D.DATASET_LABEL[ds]}"),
                            width="stretch")
            st.caption("Saved global SHAP importance on the churn-probability scale "
                       + ("(all 1,409 Telco test customers)." if ds == "telco" else
                          "(KKBox: population-weighted over 600 seen + 600 unseen February users)."))
            if ds == "kkbox" and model == "logistic_regression":
                st.info("Logistic regression splits credit between collinear transaction features (large, opposite "
                        "attributions that largely cancel). Read its ranking at the level of feature groups.")
        elif g is not None:
            st.info("No saved global importance for this model.")
    else:
        rows = safe(c_local_rows, ds, what="the list of customers with local explanations")
        pred = safe(c_predictions, ds, what="the saved predictions")
        if not rows or pred is None:
            st.info("No customers with saved local explanations are available.")
            return
        st.caption(f"Local SHAP and LIME were saved for a fixed common set of {len(rows)} test customers.")
        row = st.selectbox("Customer (common explanation set)", rows, format_func=lambda r: (
            f"row {r} · {D.short_id(ds, pred.at[r, 'customer'])} · actual: "
            f"{'churned' if pred.at[r, 'y'] == 1 else 'stayed'}"))
        e = safe(c_local, ds, model, row, what="the saved local explanation")
        if e is None:
            return
        fv = safe(c_features, ds, what="the feature values")
        shap = e["shap"].copy()
        shap["label"] = [f"{f} = {fv.at[row, f]}" if fv is not None else f for f in shap.feature]
        top = shap.reindex(shap.shap.abs().sort_values(ascending=False).index).head(10)
        lime = e["lime"].reindex(e["lime"].lime_weight.abs().sort_values(ascending=False).index).head(10)
        st.markdown(f"Predicted probability {e['pred']:.3f} = base value {e['base']:.3f} + sum of SHAP values. "
                    "Red raises predicted risk, blue lowers it.")
        a, b = st.columns(2)
        a.plotly_chart(hbar(top, "shap", "label", "SHAP (top 10, saved)", signed=True, xfmt="+.4f"),
                       width="stretch")
        b.plotly_chart(hbar(lime, "lime_weight", "condition", "LIME run 0 (top 10, saved)", signed=True,
                            xfmt="+.4f"), width="stretch")
        r2 = e["lime_r2"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LIME local R²", f"{r2:.2f}")
        ag = e["agreement"]
        if ag:
            c2.metric("SHAP–LIME top-5 overlap", f"{ag['top5_overlap']:.2f}")
            c3.metric("SHAP–LIME Kendall τ", f"{ag['kendall_tau']:.2f}")
            c4.metric("Direction agreement (top 5)", f"{ag['sign_agree_top5']:.0%}")
        if r2 < WEAK_R2:
            st.error(f"Weak LIME local fit (R² = {r2:.2f}). LIME's surrogate explains little of the model's local "
                     "behaviour, so its ranking should not be relied on for this customer. Prefer SHAP.")
        elif r2 < MODERATE_R2:
            st.warning(f"Moderate LIME local fit (R² = {r2:.2f}). Read the LIME ranking with caution.")
        if ds == "kkbox":
            st.caption("On KKBox, LIME tends to rank rare high-risk states (e.g. `last_txn_is_cancel`) highly even "
                       "for users who do not have them, because its weight measures the effect of leaving the "
                       "user's bin. SHAP measures the contribution at the user's actual value.")
        st.markdown("**Stability of this customer's explanation** (saved repeat runs)")
        stab = e["stability"]
        if stab is None or stab.empty:
            st.info("No saved stability runs for this customer and model.")
        else:
            st.dataframe(stab.rename(columns={"source": "Source of variation", "top5_overlap": "Top-5 overlap",
                                              "kendall_tau": "Kendall τ", "sign_stability_top5": "Sign stability"})
                         .style.format(precision=3), hide_index=True, width="stretch")
        st.caption(CAUSAL_NOTE)


# --------------------------------------------------------------------------- 4. counterfactuals
def counterfactuals():
    st.title("Counterfactual analysis")
    st.markdown(
        "Each scenario below is a **saved, model-generated feasible scenario**: a change permitted by the project's "
        "feasibility rules after which the frozen model's predicted risk falls below its threshold.\n\n"
        "- **What it is:** a description of the model's behaviour.\n"
        "- **Possible business action:** some changes could be offered or prompted by a business (shown per row).\n"
        "- **What it is not:** evidence that the action would reduce churn. The data contain no offers or responses, "
        "so no retention effect has been shown.")
    if ds == "telco":
        st.warning("**Telco:** contract upgrades are the main commitment-related lever in these scenarios. For "
                   "short-tenure customers, contract-upgrade scenarios rely on profiles with very few or no comparable "
                   "real customers (low strict support), so their real-world support is weak.")
    else:
        st.warning("**KKBox:** enabling auto-renew is the most common suggested change. KKBox churn is defined as no "
                   "renewal within 30 days of expiry, and auto-renew produces renewals automatically, so this lever "
                   "is partly built into the churn label. Its success here is **not** proof of retention "
                   "effectiveness. Payment method 41 is never offered as an action. Payment-method codes are "
                   "anonymous in the data.")
    cust = safe(c_cf_customers, ds, what="the counterfactual sample")
    pred = safe(c_predictions, ds, what="the saved predictions")
    m = safe(c_metrics, ds, what="the saved thresholds")
    if cust is None or pred is None or m is None:
        return
    thr = dict(zip(m.model, m.threshold))
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", D.PRIMARY_MODELS, format_func=mlabel)
    configs = list(CONFIG_LABEL[ds])
    config = c2.selectbox("Configuration", configs, format_func=lambda c: CONFIG_LABEL[ds][c])
    row = c3.selectbox("Customer (saved counterfactual sample)", list(cust.row), format_func=lambda r: (
        f"row {r} · {D.short_id(ds, pred.at[r, 'customer'])} · {cust.set_index('row').at[r, 'group']}"))
    p0, t = float(pred.at[row, f"p__{model}"]), float(thr[model])
    summ = safe(c_cf_summary, ds, model, config, row, what="the enumeration summary")
    a, b, c = st.columns(3)
    a.metric("Original predicted risk", f"{p0:.3f}", help=f"Frozen threshold {t:.3f}")
    if summ:
        b.metric("Valid scenario exists (exact enumeration)", "Yes" if summ.get("solution_exists") else "No")
        if summ.get("solution_exists"):
            c.metric("Lowest achievable risk (enumeration)", f"{summ['best_p']:.3f}")
    st.plotly_chart(prob_chart(p0, t, "Original predicted risk"), width="stretch")

    if summ and not summ.get("solution_exists"):
        reason = (D.kkbox_no_solution_reason(summ) if ds == "kkbox" else
                  "No valid counterfactual exists within the approved action space for this model and configuration.")
        st.info(f"**No feasible scenario.** {reason} No constraint was relaxed to create one.")
        return
    sc = safe(c_cf_scenarios, ds, model, config, row, what="the saved counterfactuals")
    if sc is None:
        return
    if sc.empty:
        st.info("No saved DiCE counterfactual exists for this customer, model and configuration.")
        return
    st.subheader(f"Saved alternative scenarios ({len(sc)} distinct)")
    if ds == "telco":
        view = pd.DataFrame({
            "Features that would change": sc.change,
            "Model risk after change": sc.p_cf,
            "Strict support": sc.strict_support,
            "Support (Contract, tenure ±3)": sc.support_contract_tenure,
            "Valid under all 3 models": sc.valid_all_three,
            "Minimal": sc.minimal,
            "Margin below threshold": sc.margin,
            "kNN distance ratio": sc.knn_ratio,
            "Δ monthly charge ($)": sc.d_monthly_charges,
            "Possible business action": np.where(sc.contract_changed, "Offer contract upgrade",
                                                 "Offer add-on / payment change"),
            "Found by": sc.search})
        st.dataframe(view.style.format(precision=3), hide_index=True, width="stretch")
        tenure = sc.tenure.dropna()
        if len(tenure) and float(tenure.iloc[0]) <= 6 and sc.contract_changed.any():
            st.error(f"This customer has tenure {int(tenure.iloc[0])} months. Contract-upgrade scenarios for "
                     "short-tenure customers have fewer than 10 comparable real customers (strict support), so the "
                     "model is extrapolating.")
        st.caption("Support counts are training + validation customers (n = 5,634). Strict support matches Contract, "
                   "InternetService and PaymentMethod with tenure ±6 months; < 10 means weak data support. The kNN "
                   "ratio compares the scenario's distance to its 5 nearest real customers with the original's "
                   "(> 1 = less typical).")
    else:
        view = pd.DataFrame({
            "Features that would change": sc.change,
            "Model risk after change": sc.p_cf,
            "Set-up support (users)": sc.support_setup,
            "Valid under all 3 models": sc.valid_all_three,
            "Robust (all checks)": sc.robust_all,
            "Minimal": sc.minimal,
            "Margin below threshold": sc.margin,
            "kNN distance ratio": sc.knn_ratio,
            "Possible business action": sc.actionability.map(ACTION_LABEL).fillna(sc.actionability),
            "Found by": sc.search})
        st.dataframe(view.style.format(precision=3), hide_index=True, width="stretch")
        st.caption("Ordered by observed set-up frequency (support among 414,095 development rows), so the "
                   "best-supported options come first. Support ≥ 20 is required for feasibility. Robust = valid "
                   "under all three models, alternative n_payment_methods values, a ±3-day timing shift, and a "
                   "margin ≥ 0.05.")
    st.caption("All scenarios passed the project's feasibility rules and are counterfactuals saved by the completed "
               "experiment; none is generated here.")


PAGES = dict(zip(SECTIONS, [overview, explorer, explainability, counterfactuals]))
PAGES[section]()
