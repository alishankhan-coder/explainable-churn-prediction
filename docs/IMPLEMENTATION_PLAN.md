# Implementation plan mapped to the specification

## Phase 1 — Data and reproducibility
1. Acquire the public IBM Telco CSV and KKBox challenge files.
2. Record exact filenames, source URLs, date, row counts, target prevalence and license/terms.
3. Telco: clean `TotalCharges`, encode target, stratified train/test split.
4. KKBox: define an observation cutoff and label churn as failure to renew within 30 days after subscription expiry; engineer only features available before cutoff; use time-based split.
5. Freeze split IDs and document leakage checks.

## Phase 2 — Models and metrics
Train Logistic Regression, Decision Tree, XGBoost, LightGBM, CatBoost and EBM. Tune using training-only cross-validation. Report ROC-AUC, PR-AUC, F1 with threshold-selection rationale, recall among the top 10% risk-ranked customers, Brier score and calibration plots. Compare class weighting, SMOTE (inside training folds only) and threshold tuning.

## Phase 3 — Explanations
Produce global and local SHAP/LIME explanations, permutation importance and EBM shape functions. Explain differences in output scales and feature representation; do not compare raw attribution values blindly across incompatible models.

## Phase 4 — Explanation quality
- Stability: retrain using multiple random seeds and bootstrap samples; compare top-k overlap and Kendall rank correlation.
- Agreement: compare ranked features from SHAP, LIME and EBM on the same cases and define how rankings are aggregated.
- Faithfulness: compare top-feature masking/deletion with equally sized random-feature masking. Prefer realistic conditional replacement or training-distribution baselines over arbitrary zeros for mixed categorical data.

## Phase 5 — Counterfactuals and value
Use DiCE with immutable fields fixed (e.g. tenure/demographics), validate feature ranges and categorical combinations, measure validity/proximity/sparsity/plausibility, and test robustness across models. Profit is scenario analysis only: vary customer value, offer cost and success rate; no causal retention effect can be inferred from these datasets.

## Phase 6 — Dashboard and dissertation
Dashboard: dataset/model selector, metrics, risk distribution, customer-level prediction, local explanation, stability/faithfulness results, counterfactual candidates and assumptions. Dissertation should report actual results, limitations, fairness analysis for relevant Telco groups, and reproducibility instructions.
