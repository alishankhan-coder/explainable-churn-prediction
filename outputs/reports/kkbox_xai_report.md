# KKBox Explainability: SHAP, LIME, Permutation Importance and Explanation Quality

**Date:** 2026-11-18 (computation 2026-11-17 19:27 to 2026-11-18 15:55, with one interruption; §9)
**Approval:** "APPROVAL: KKBOX EXPLANATION PHASE".
**Status:** The KKBox explanation phase is complete. **KKBox counterfactual work has not started.**
**Inputs:** the six frozen KKBox final models (`outputs/models/kkbox/final/`, fit on Aug–Dec 2016) and, for the separate December diagnostic only, the frozen December-stage CatBoost (`outputs/models/kkbox/validation/catboost.joblib`, fit on Aug–Oct 2016). Models were only loaded and scored. Nothing was refit, re-tuned, re-thresholded or re-selected, and the EBM was not refit.
**Code:** `src/xai_kkbox/`. **Tables:** `outputs/xai/kkbox/tables/`. **Figures:** `outputs/figures/xai_kkbox/`.

---

## 1. Summary

- **All methods and models identify the same core churn signals.** These are the user's **renewal state**:
  - `last_is_auto_renew` (ranked first by SHAP in 5 of 6 models and by permutation importance in all 6);
  - `days_since_last_txn` and `days_to_expiry`;
  - `last_payment_method`;
  - `last_txn_is_cancel`: decisive for the few users who cancelled (0.4% of the development data).

  Listening activity matters, but as a **group**: its 16 correlated features together remove 0.08–0.18 PR-AUC, while each feature alone looks minor.
- **Unseen users are explained differently from seen users.** These are February users absent from Aug–Dec 2016; they churn at 14.4% against 2.5% for seen users. For CatBoost (reference model):
  - attributions for unseen users are larger on 14 of the top 15 features (up to 13 times larger; the two timing features are about equal);
  - `last_txn_is_cancel` moves from rank 21 for seen users to rank 5 for unseen users;
  - `last_payment_method` moves to rank 2.
- **The three primary models agree less with each other than in Telco.**
  - The tree ensembles agree closely. Global SHAP Kendall τ: CatBoost–XGBoost 0.76, CatBoost–LightGBM 0.71, XGBoost–LightGBM 0.80.
  - LR is the outlier (τ 0.28–0.38 with every other model).
  - LR's individual-feature attributions are dominated by **large, opposing contributions from collinear transaction features** (e.g. `subscription_days_total` against `total_amount_paid`, association 0.85). Within that 7-feature group, the individual |SHAP| sum to 0.199 on average but net to 0.023; for CatBoost the figures are 0.022 and 0.019 (§3.4). For LR only the **grouped** reading is reliable.
- **SHAP and LIME agree only moderately on individual users** (120 users):
  - top-5 overlap 0.42–0.52;
  - Kendall τ 0.15–0.36;
  - **direction agreement 99.6–100%** where both rank a feature in the top five.

  The main reason is systematic and specific to KKBox. **LIME ranks `last_txn_is_cancel` first for almost every user (120/120 for CatBoost), including the 113 who did not cancel.** LIME's weight on that binary feature measures how much the prediction would jump *if* the user cancelled. It is not that feature's contribution at the user's actual value (§5.3). LIME's local surrogate also fits poorly: median R² 0.28–0.58.
- **Stability:**
  - SHAP barely moves with its seed (top-5 overlap 0.89–0.95).
  - It moves more with the background sample (0.81–0.87).
  - LIME varies more across seeds (Kendall τ 0.37–0.60), except that its top five are stable for LR (0.96).
  - Global rankings are stable for every method (bootstrap τ ≥ 0.96 for SHAP).
- **Faithfulness:**
  - Replacing the top-k features with values from real Aug–Dec users changes predictions far more than replacing random features for SHAP, permutation and global rankings at every k ∈ {1, 3, 5}, and for LIME at k = 3 and 5 (local Wilcoxon p < 1e-4; 1.2–20 times the random change).
  - The global PR-AUC drop beats the 95th percentile of 50 random sets in 35 of 36 comparisons at k = 3 and k = 5. The exception is LR's SHAP top three.
  - **Two exceptions,** both explained by the findings above:
    - LIME's local top-1 feature beats the random-set mean for only 15–19% of users (the `last_txn_is_cancel` effect).
    - For LR, jointly removing the top SHAP group changes predictions no more than a random group of the same size (the collinearity effect).
- **The December 2016 anomaly does not distort the February explanations** (§8, kept separate):
  - December's method-41 auto-renew churners were explained like loyal users: cosine similarity 0.99 with users who stayed, −0.70 with ordinary churners.
  - The final model, refit with December included, still treats method 41 as *lowering* February risk (mean SHAP −0.0096). That is the same as the December-stage model (−0.0094).
- **Explanations describe what the frozen models do, not why users leave.** No result here is causal. Several top features are contractual timing variables (`days_to_expiry`, `days_since_last_txn`) that a company cannot sensibly "change".

## 2. Design (fixed before any explanation was computed)

The settings are in `src/xai_kkbox/config.py`. Data roles are in `outputs/xai/kkbox/design.json`, written by `core.design()` before the first explanation. Nothing was tuned on explanation results. The design reuses the Telco phase's method (`telco_xai_report.md` §2), adapted to KKBox's size, its missing values and its 24-level categorical.

| Element | Choice | Reason |
|---|---|---|
| Models | All six frozen final models. **CatBoost is the reference**; CatBoost, EBM and LR are **primary**. | Approval items 1–2. |
| Explanation population | **February 2017 cohort** (85,663 users, 3.50% churn) | Approval item 3. December is analysed separately (§8). |
| Feature space | The **49 model features** in one matrix: the categorical `last_payment_method` stored as its integer code, missing values as NaN. Each model's own preprocessing (`Prep`) is applied inside the wrapper. | All models are explained over the same features. One-hot and missing-indicator columns are never explained separately. A test asserts that the wrapper reproduces each frozen `predict_proba` exactly (difference 0). The categorical is restored as `Int64` with `<NA>`, so codes are never turned into new strings. |
| Global sample | **600 seen + 600 unseen February users** (seed 42), with population weights 130.55 (seen) and 12.22 (unseen) | Full SHAP for 85,663 users would take about 30 CPU-hours per model for CatBoost and about 90 for LightGBM. Stratification ensures unseen users (8.6% of February) are well represented; the weights recover population averages. A test checks that the weights sum to 85,663. |
| Common set | **120 users**: 30 per seen/unseen × churn/stay cell; a subset of the explained rows | LIME, repeated runs and local faithfulness on identical users for every model. |
| Explained rows | 1,315 (global sample ∪ common set) | |
| Showcase users | Chosen from CatBoost's frozen score and threshold only: highest-risk churner (also the highest-risk unseen churner), highest-risk non-churner, lowest-risk seen churner, closest to the threshold | Avoids cherry-picking. |
| SHAP | Model-agnostic interventional permutation SHAP (shap 0.54). Background = **100 random Aug–Dec 2016 development rows** (no February rows or labels). 16 antithetic permutation pairs (max_evals 1,584). Probability and log-odds scales from one scoring call. | One estimator for all six models makes attributions comparable (as in Telco). |
| LIME | 5,000 samples; 10 seeds; KKBox adapter (`lime_kk.py`, below) | Standard LIME cannot handle NaN or the 24-level categorical. |
| Permutation importance | **All February users**, PR-AUC drop, 10 repeats. Single features plus 9 correlated groups permuted jointly (58 units). | Telco used 30 repeats; KKBox is 60 times larger, so each repeat is far more precise (§6.2). |
| Native explainers (cross-checks) | CatBoost `ShapValues`; XGBoost `pred_contribs`; LightGBM `pred_contrib`; `shap.TreeExplainer` for the tree. Exact interventional Shapley values for EBM (49 main + 10 pairwise terms) and LR (coef × (t(x) − mean background t)). One-hot and missing-indicator columns are summed back to their 49 features. | Independent checks of the SHAP estimates. |
| Correlated groups | Average-linkage clustering of \|Spearman\| / correlation-ratio associations on development rows, cut at 0.5 | Gives **9 multi-feature groups** (below). |
| Stability | 10 SHAP explainer seeds; 10 background resamples (100 development rows each, rng 1000 + r); 10 LIME seeds; 200 stratified bootstraps of the global sample. **No model is retrained** (approval item 7). | |
| Faithfulness | Replace the top-k features with values from **real development donor rows**. Locally: 30 donors per user from a 20,000-row development sample. Globally: all February users, 5 donor draws from all 414,095 development rows. Compare with 50 random feature sets of the same size. Donor values keep NaN where the donor had NaN and keep the categorical as a real level. | Realistic replacement, never zero or mean imputation (approval requirement). |

**LIME adapter (`src/xai_kkbox/lime_kk.py`).** Each feature is binned on a 20,000-row development sample:
- numerics into quartile bins, or one bin per value if there are at most 6 unique values;
- an explicit **missing** bin;
- `last_payment_method` gets one level per observed code, plus "other" and "missing".

LIME runs on this all-categorical representation, with its samples drawn from the development bin frequencies. Each perturbed sample is decoded for the model as follows:
- where the instance's bin is kept, the instance's own value is used;
- otherwise, a **real development value from the sampled bin** is used.

Every sample the model scores is therefore built from realistic values, and missingness is a valid state of its own. Tests check that the instance decodes back to itself, that missing values fall in their own bin, that decoded values come from the right bin's pool, and that results reproduce under a fixed seed.

**Correlated feature groups** (association ≥ 0.5; the other 20 features are singletons):
- `grp_last_payment_method`: last_payment_method, last_is_auto_renew, auto_renew_share, last_plan_days, share_free_txn.
- `grp_txn_count_365`: txn_count_365/180/90, renewal_count_365, days_since_first_txn_365, total_amount_paid, subscription_days_total.
- `grp_active_days_30`: 16 listening features (active days, seconds, unique songs and song counts over 30/90/180 days; secs_per_active_day_30; days_since_last_listen; active_months_180; has_logs_180).
- `grp_last_list_price`: last_list_price, last_amount_paid, mean_list_price, mean_amount_paid, paid_per_plan_day.
- `grp_days_since_last_txn`: days_since_last_txn, days_to_expiry.
- `grp_cancel_count_365`: cancel_count_365, cancel_count_180.
- `grp_std_amount_paid`: std_amount_paid, n_distinct_plans.
- `grp_prior_lapses`: prior_lapses, mean_renewal_gap.
- `grp_completion_ratio_90`: completion_ratio_90, skip_ratio_90.

### 2.1 Correctness checks (`correctness_checks.csv`)

- **Additivity.** For every model and all 1,315 explained users, the SHAP values plus the base value equal the prediction on both scales:
  - largest error 1.6e-9 on the probability scale;
  - on log-odds, ≤ 2e-14 for the tree models, 1.6e-9 for LR and 4.4e-7 for EBM (2 users).

  The EBM residual is far below anything reported. It is probably the same shap-masker `np.isclose` behaviour documented in the Telco report (§8.2), but that was not confirmed separately.
- **Agreement with exact attributions (EBM, LR).**
  - For most users, the permutation estimates equal the exact interventional Shapley values (median difference 2e-16).
  - On some users (EBM 50 of 1,315, LR 200), they differ by up to 0.0013 (EBM) and 0.021 (LR) log-odds. **Cause:** the logit scale is computed as logit(clip(p, 1e-6, 1 − 1e-6)). SHAP's background coalitions can produce logits beyond ±13.8, where the clip applies; the exact attributions are unclipped.
  - Verified directly: with SHAP run on each model's unclipped decision function, the difference to the exact values is 1.7e-15 (EBM) and 1.1e-15 (LR). Tests cover both.
  - The probability scale used for the main results is unaffected.
- **Agreement with path-dependent native TreeSHAP** (CatBoost, XGBoost, LightGBM, tree) is close but not exact, as expected: these estimate a different quantity (conditional on the tree paths, not interventional).
  - Global Kendall τ 0.86–0.94; top-5 overlap 0.8.
  - Mean per-user τ 0.61–0.75.
- **Native sums.** CatBoost native SHAP sums to its log-odds to 1e-14, LightGBM to 1e-14 and XGBoost to 7.6e-6 (float32).
- **Reproducibility.** SHAP with a fixed seed and LIME with a fixed seed are bit-identical across runs (tests).
- **Tests:** `tests/test_xai_kkbox.py` has 18 tests: 10 unit tests and 8 on saved outputs. All pass (§11).

## 3. Global importance

Global SHAP is the population-weighted mean |SHAP| on churn probability over the 1,200-user global sample (`global_importance.csv`, `global_shap.png`). Top 5 per model:

| Rank | CatBoost | EBM | LR | XGBoost | LightGBM | Tree |
|---|---|---|---|---|---|---|
| 1 | last_is_auto_renew (0.023) | last_is_auto_renew (0.022) | subscription_days_total (0.041) | last_is_auto_renew (0.025) | last_is_auto_renew (0.024) | days_since_last_txn (0.040) |
| 2 | days_since_last_txn (0.018) | days_since_last_txn (0.014) | total_amount_paid (0.036) | days_since_last_txn (0.013) | days_since_last_txn (0.010) | days_to_expiry (0.038) |
| 3 | days_to_expiry (0.017) | days_to_expiry (0.011) | last_is_auto_renew (0.033) | days_to_expiry (0.013) | days_to_expiry (0.009) | last_is_auto_renew (0.033) |
| 4 | last_payment_method (0.012) | last_payment_method (0.010) | share_free_txn (0.016) | days_since_last_listen (0.007) | last_payment_method (0.007) | last_amount_paid (0.014) |
| 5 | active_days_30 (0.004) | last_list_price (0.009) | last_payment_method (0.015) | last_payment_method (0.007) | days_since_last_listen (0.007) | num_unq_90 (0.007) |

- In every model except LR, four features carry most of the attribution: auto-renew status, the two timing features and payment method. After them, attributions drop by a factor of 3 or more.
- **Directions** (`feature_effect_directions.csv`, CatBoost; `shap_beeswarm_catboost.png`): Spearman correlation between a feature's value and its SHAP value, as a description of the model, not as an effect.
  - `last_is_auto_renew` = 1 lowers risk (ρ −0.67).
  - More recent activity lowers risk: `active_days_30` ρ −0.88; `txn_count_90` ρ −0.85.
  - A longer time since last listening raises it (ρ +0.82).
  - `last_txn_is_cancel` = 1 raises risk sharply (up to +0.68 probability).
  - Missing listening values (no logs) have near-zero mean SHAP (−0.001): the model does not treat "no logs" as a strong signal in either direction.
- **EBM's own term importances** (`ebm_term_importance.csv`, `ebm_shape_functions.png`) match its SHAP ranking (τ 0.91 on log-odds). Three of its ten pairwise terms rank in its top 10: days_to_expiry × last_list_price, days_since_last_txn × last_list_price and last_payment_method × days_to_expiry. The shape functions show clear thresholds:
  - `days_to_expiry` ≤ 5 adds about +1.6 log-odds;
  - `days_since_last_txn` ≈ 25 adds about +0.9, then falls to about −1.1 just after;
  - a list price ≥ 100 adds about +0.2.

### 3.1 Seen vs unseen users (`shap_seen_vs_unseen_catboost.png`)

For CatBoost, mean |SHAP| is larger for unseen users on 14 of the top 15 features (ratio 1.0–13.3; `days_since_last_txn` 0.88). For example, `last_is_auto_renew` is 0.051 for unseen against 0.020 for seen users. The ranking also changes:

| Feature | Rank (seen) | Rank (unseen) |
|---|---|---|
| last_txn_is_cancel | 21 | 5 |
| last_payment_method | 4 | 2 |
| txn_count_90 | 8 | 6 |
| days_since_last_txn | 2 | 4 |

Unseen users have short histories, so the model relies on their most recent transaction. This matches the modelling result that unseen users are much easier to rank (PR-AUC 0.682 against 0.301; `kkbox_modelling_report.md`).

### 3.2 Permutation importance (all February users, PR-AUC drop, mean of 10 repeats)

| Feature | CatBoost | EBM | LR | XGBoost | LightGBM | Tree |
|---|---|---|---|---|---|---|
| last_is_auto_renew | 0.170 | 0.186 | 0.246 | 0.205 | 0.181 | 0.272 |
| last_txn_is_cancel | 0.099 | 0.076 | 0.085 | 0.077 | 0.064 | 0.116 |
| last_payment_method | 0.089 | 0.052 | 0.026 | 0.036 | 0.035 | 0.016 |
| days_since_last_txn | 0.073 | 0.101 | 0.035 | 0.041 | 0.030 | 0.160 |
| days_to_expiry | 0.064 | 0.060 | 0.041 | 0.027 | 0.018 | 0.154 |

`last_txn_is_cancel` ranks 2nd–4th by permutation but only about 11th by global SHAP. That is consistent: it matters enormously for the 0.4% of users who cancelled and not at all for everyone else, and PR-AUC is dominated by those few churners.

**Groups permuted jointly** (`group_permutation_importance.csv`):

| Group (size) | CatBoost | EBM | LR | XGBoost | LightGBM | Tree |
|---|---|---|---|---|---|---|
| last_payment_method group (5) | 0.310 | 0.249 | 0.298 | 0.316 | 0.305 | 0.271 |
| listening activity group (16) | 0.154 | 0.080 | 0.138 | 0.166 | 0.165 | 0.183 |
| txn_count group (7) | 0.071 | 0.061 | 0.072 | 0.027 | 0.032 | 0.033 |
| days_since_last_txn group (2) | 0.034 | 0.029 | 0.008 | 0.027 | 0.029 | 0.034 |

- **Listening activity matters substantially as a block.** Removing all 16 listening features costs 0.08–0.18 PR-AUC, although no single listening feature exceeds 0.02. The signal is spread across redundant features, so any one of them can stand in for another.
- The days_since_last_txn group drops less than either feature alone for CatBoost (0.034 against 0.073 and 0.064). A plausible reason: permuting the two together keeps their joint relationship (days_since_last_txn + days_to_expiry ≈ plan length) internally consistent, whereas permuting one alone creates impossible combinations. Single-feature permutation importance for these two may therefore be inflated.

### 3.3 Agreement between methods within each model (`agreement_global_methods.csv`)

| Model | SHAP–Permutation τ (top-5) | SHAP–LIME τ (top-5) | SHAP (logit)–Native τ (top-5) | LIME–Permutation τ |
|---|---|---|---|---|
| CatBoost | 0.73 (0.8) | 0.36 (0.6) | 0.82 (1.0) | 0.28 |
| EBM | 0.61 (0.8) | 0.47 (0.6) | 1.00 (1.0) | 0.43 |
| LR | 0.56 (0.4) | 0.47 (0.6) | 1.00 (1.0) | 0.57 |
| XGBoost | 0.75 (0.8) | 0.48 (0.6) | 0.78 (0.8) | 0.46 |
| LightGBM | 0.68 (0.8) | 0.52 (0.4) | 0.87 (1.0) | 0.42 |
| Tree | 0.75 (0.8) | 0.35 (0.4) | 0.74 (0.8) | 0.37 |

- SHAP, permutation and the native explainers agree well.
- LIME is the outlier, mainly because it ranks `last_txn_is_cancel`, `last_discount`, `last_plan_days` and `mean_plan_days` highly. These are features with rare bins, which LIME's binary representation inflates (§5.3; `disagreement_features.csv` lists 15 CatBoost features with a rank difference ≥ 10).

### 3.4 Agreement between models (`agreement_cross_model.csv`, `agreement_cross_model.png`)

| Pair | SHAP τ | Permutation τ |
|---|---|---|
| CatBoost–XGBoost | 0.76 | 0.76 |
| CatBoost–LightGBM | 0.71 | 0.81 |
| XGBoost–LightGBM | 0.80 | 0.79 |
| CatBoost–EBM | 0.57 | 0.45 |
| CatBoost–Tree | 0.57 | 0.60 |
| LR with any other model | 0.28–0.38 | 0.22–0.31 |

- Mean over all 15 pairs: SHAP 0.52, permutation 0.48, LIME 0.49. This is well below Telco's 0.82, partly because KKBox has 49 features against 19, so there are many more pairs of near-zero features whose order can swap.
- **The LR outlier is a collinearity effect.** In the 7-feature transaction group:
  - LR gives large, opposite-signed attributions. Mean SHAP is −0.049 for `subscription_days_total`, +0.039 for `total_amount_paid` and +0.012 for `txn_count_365`.
  - Per user, the absolute values sum to 0.199, but the group's net attribution is only 0.023.
  - CatBoost spreads less across the group (0.022 against 0.019).

  LR's individual-feature rankings therefore mostly show how its coefficients split credit between near-duplicate features, not separate signals. Read at the group level, LR agrees with the other models.

## 4. Output scale (`output_scale_comparison.csv`)

- Rankings on the probability and log-odds scales agree (global τ 0.69–0.88; local mean τ 0.69–0.85).
- They agree less than in Telco (0.92–0.99), because KKBox risks are mostly very small (median p ≈ 0.01). Near zero, log-odds stretches small probability differences, so features that separate "very safe" from "safe" users gain weight on the logit scale.
- **The probability scale is the primary scale** throughout, as in Telco.
- No KKBox model is calibrated (all calibrators are identity; `kkbox_modelling_report.md`), so calibration cannot change explanations.

## 5. Local explanations and SHAP–LIME agreement

### 5.1 Showcase users (`showcase_local_explanations.csv`, `local_showcase_catboost.png`)

- **Highest-risk churner** (row 174; unseen; CatBoost p 0.964, base 0.049):
  - SHAP: `last_txn_is_cancel` = 1 (+0.64), payment method 39 (+0.15), zero listening in the last 30 days (+0.03).
  - All six models put `last_txn_is_cancel` first, and LIME agrees.
- **Highest-risk non-churner** (row 20953; unseen; p 0.597):
  - SHAP: not on auto-renew (+0.21), payment method 38 (+0.12), a 307-day mean gap between renewals (+0.05), a single transaction in 90 days (+0.05).
  - This is a plausible-looking risk profile for someone who in fact stayed. The explanation shows why the model was wrong; it does not say the model's reasoning was faulty.
- **Lowest-risk churner** (row 37948; seen; p 0.004):
  - Everything points to staying: auto-renew on, 13 days to expiry, payment method 41.
  - The model had no signal for this departure.
- **Borderline user** (row 73026; unseen; p 0.281, threshold 0.275):
  - SHAP: not on auto-renew (+0.13), payment method 36 (+0.06), one transaction in 90 days (+0.03).

### 5.2 Agreement (120 common users; mean with 95% bootstrap CI; `agreement_local_shap_lime_summary.csv`)

| Model | Top-5 overlap (LIME run 0) | Kendall τ (run 0) | Top-5 overlap (mean of 10 LIME runs) | Kendall τ (mean of 10) | Top-5 direction agreement |
|---|---|---|---|---|---|
| CatBoost | 0.48 [0.46, 0.51] | 0.15 [0.13, 0.16] | 0.50 | 0.24 | 0.996 |
| EBM | 0.50 [0.47, 0.53] | 0.28 [0.26, 0.29] | 0.54 | 0.37 | 1.000 |
| LR | 0.43 [0.41, 0.45] | 0.36 [0.34, 0.37] | 0.41 | 0.46 | 1.000 |
| XGBoost | 0.52 [0.49, 0.54] | 0.21 [0.20, 0.23] | 0.55 | 0.33 | 1.000 |
| LightGBM | 0.49 [0.46, 0.51] | 0.26 [0.25, 0.28] | 0.51 | 0.36 | 1.000 |
| Tree | 0.42 [0.39, 0.45] | 0.18 [0.17, 0.20] | 0.46 | 0.31 | 1.000 |

- Agreement is much lower than in Telco (top-5 overlap 0.71–0.85).
- Averaging 10 LIME runs helps a little, which shows that part of the disagreement is LIME's own sampling noise.
- Where both methods put a feature in their top five, they almost always agree on its direction.
- Per cell, agreement is lowest for seen churners (CatBoost τ 0.09). This is the group the model ranks worst.

### 5.3 Where and why disagreement occurs (exploratory, not pre-specified)

- **`last_txn_is_cancel`.** LIME ranks it first for 120 of 120 CatBoost users and 119 of 120 LR users, while SHAP does so for only 7 (the users who actually cancelled). LIME's coefficient on a binary bin is the prediction change from leaving the user's bin. For a rare state (0.4% cancelled), the few perturbed samples that switch to "cancelled" have a huge effect on the prediction, so the coefficient is large, even though the feature contributes nothing for the 113 users who did not cancel.

  SHAP instead measures the feature's contribution at the user's actual value relative to the background, which is near zero for non-cancellers. The same mechanism lifts `last_discount`, `last_plan_days` and `mean_plan_days` in LIME's rankings: all have rare, high-risk bins.
- **Neither ranking is wrong; they answer different questions.** LIME's is closer to "what single change would matter most", SHAP's to "what drives this prediction now". For explaining a current prediction, the faithfulness results (§7.1) favour SHAP.
- **LIME's local fit is weak** (`lime_local_fit.csv`, `lime_local_fit_r2.png`): median R² is 0.28 (tree), 0.34 (EBM), 0.38 (LR), 0.39 (CatBoost), 0.50 (XGBoost) and 0.58 (LightGBM).
  - For the tree, 10.6% of explanations have R² < 0.2.
  - The 3 lowest-agreement users per model (`disagreement_cases.csv`) all have R² 0.26–0.35 and the `last_txn_is_cancel` pattern.

## 6. Stability (no model retrained)

### 6.1 Local stability (120 users, 10 runs; `stability_local_summary.csv`, `stability_local.png`)

| Model | SHAP seed: top-5 / τ | SHAP background: top-5 / τ | LIME seed: top-5 / τ |
|---|---|---|---|
| CatBoost | 0.95 / 0.88 | 0.86 / 0.74 | 0.83 / 0.43 |
| EBM | 0.94 / 0.94 | 0.87 / 0.77 | 0.80 / 0.56 |
| LR | 0.90 / 0.94 | 0.82 / 0.82 | 0.96 / 0.60 |
| XGBoost | 0.94 / 0.93 | 0.86 / 0.78 | 0.82 / 0.48 |
| LightGBM | 0.95 / 0.91 | 0.86 / 0.77 | 0.82 / 0.54 |
| Tree | 0.89 / 0.89 | 0.81 / 0.79 | 0.82 / 0.37 |

- **SHAP with a fixed background is stable.** All 95% CIs are within ±0.015 of these means.
- **The choice of background (100 rows from 414,095) causes most of SHAP's variation.** Top-5 overlap falls by about 0.08. A larger background would reduce this, at a proportional cost in computation.
- **LIME's top five are about as stable as SHAP's across backgrounds, but the order within them is not** (τ 0.37–0.60). LR is the exception: its top five are very stable (0.96), but it has low overlap with SHAP.
- **Direction is stable for every method** (sign stability ≥ 0.99; tree under background resampling 0.987).
- **Correlated features** (`stability_exchange_summary.csv`): order swaps between runs happen at similar rates within and between correlated groups (SHAP seed 5–12%, background 10–19%, LIME 7–22%). This is unlike Telco, where swaps concentrated inside groups.

### 6.2 Global stability (`stability_global_summary.csv`, `stability_global_rank_intervals_catboost.png`)

- **SHAP global ranking:**
  - under 200 stratified bootstraps of the global sample: τ 0.96–0.98; top-5 overlap 0.95–1.0;
  - across explainer seeds: τ ≥ 0.98;
  - across background resamples: τ 0.90–0.94.
- **LIME global ranking across seeds:** τ 0.84–0.95.
- **Permutation importance, single repeats:** τ 0.83–0.94. This is better than Telco's 0.57–0.72 (the test set is 60 times larger), so 10 repeats suffice.
- **CatBoost rank intervals:** the top four features are fixed in every bootstrap. `last_txn_is_cancel` has the widest interval (rank 5–27), as expected for a feature that matters only to the few users who cancelled.

## 7. Faithfulness (realistic replacement only)

### 7.1 Local (120 users × 30 development donors; `faithfulness_local_summary.csv`, `faithfulness_local.png`)

Mean |Δp| when the top-k features are replaced by donor values, minus the mean for 50 random size-matched sets:

| Model | SHAP k=1 | SHAP k=3 | SHAP k=5 | LIME k=1 | LIME k=3 | LIME k=5 | Top SHAP group |
|---|---|---|---|---|---|---|---|
| CatBoost | +0.112 | +0.123 | +0.110 | +0.022 | +0.100 | +0.100 | +0.085 |
| EBM | +0.105 | +0.107 | +0.104 | +0.012 (CI includes 0) | +0.079 | +0.085 | +0.054 |
| LR | +0.165 | +0.076 | +0.071 | +0.005 (CI includes 0) | +0.081 | +0.073 | −0.006 (CI includes 0) |
| XGBoost | +0.112 | +0.113 | +0.107 | +0.023 | +0.098 | +0.093 | +0.085 |
| LightGBM | +0.106 | +0.110 | +0.110 | +0.020 | +0.092 | +0.097 | +0.087 |
| Tree | +0.153 | +0.121 | +0.112 | +0.028 | +0.116 | +0.112 | +0.073 |

- **SHAP's local top features are the most faithful.**
  - Its top-1 feature beats the random mean for 82–100% of users. Random single features change p by only about 0.01.
  - Global SHAP and permutation rankings applied to each user are also clearly better than random (+0.05 to +0.14).
- **LIME's top-1 is barely better than random.** Only 15–19% of users exceed the random mean, and the CI includes 0 for EBM and LR. This is the `last_txn_is_cancel` effect (§5.3): for a non-canceller, replacing the value with a donor's almost always gives 0 again (99.6%), so the prediction barely moves. At k = 3 and 5, LIME's sets include auto-renew and timing features and become as faithful as SHAP's.
- **LR's top SHAP group is no better than a random group.** Replacing all seven collinear transaction features *together* largely cancels the opposing contributions that make them look important one at a time (§3.4).
- Wilcoxon signed-rank tests against the random mean give p < 1e-4 everywhere. That includes LIME k = 1, where a minority of large changes dominates the mean.

### 7.2 Global (all 85,663 February users, PR-AUC drop, 5 donor draws; `faithfulness_global_summary.csv`, `faithfulness_global.png`)

Replacing the globally top-ranked features by development donor values:

| Model | SHAP k=1 | SHAP k=3 | SHAP k=5 | Permutation k=3 | LIME k=3 | Random k=3: mean / 95th pct |
|---|---|---|---|---|---|---|
| CatBoost | 0.183 | 0.288 | 0.341 | 0.362 | 0.357 | 0.040 / 0.157 |
| EBM | 0.197 | 0.269 | 0.328 | 0.312 | 0.260 | 0.052 / 0.172 |
| LR | 0.082 | 0.228 | 0.337 | 0.359 | 0.315 | 0.084 / 0.278 |
| XGBoost | 0.216 | 0.274 | 0.309 | 0.342 | 0.341 | 0.031 / 0.163 |
| LightGBM | 0.191 | 0.246 | 0.292 | 0.321 | 0.304 | 0.028 / 0.143 |
| Tree | 0.161 | 0.281 | 0.313 | 0.281 | 0.335 | 0.069 / 0.223 |

- In 35 of 36 model × method × k ∈ {3, 5} comparisons, the top-k set removes more PR-AUC than the 95th percentile of random sets. The exception is LR's SHAP top three (below). CatBoost's February PR-AUC is 0.448.
- **Permutation and LIME top-3 sets beat SHAP's top-3** for the tree ensembles, because both include `last_txn_is_cancel`.
- For the decision tree, SHAP's top feature (`days_since_last_txn`) removes less than the permutation top feature (`last_is_auto_renew`), 0.161 against 0.280.
- **For LR, SHAP's top feature (`subscription_days_total`) removes only 0.082**, below the 95th percentile of random single features (0.092), and its top-3 set (0.228) is below the 95th percentile of random triples (0.278). This is the collinearity effect at the population level. The top-5 set (0.337) does exceed random.
- Global faithfulness rewards features that matter for the few churners. SHAP's mean |SHAP| ranking rewards features that matter for everyone. Both views are reported, without combining them into one score.

## 8. December 2016 anomaly (separate diagnostic)

**This section is separate from the February results.** None of its rows, models or numbers feed into §1–7 (`src/xai_kkbox/december.py`; outputs in `outputs/xai/kkbox/december/`; `december_diagnostic_cells.png`).

**Background** (`kkbox_modelling_report.md` §6). In December 2016 only, churn among active auto-renew subscribers paying with method 41 rose to 3.6%, from 0.6–1.0% in other months (1.0% in February). The December-stage models, fit on Aug–Oct, gave these churners near-zero risk, and this explains most of December's drop in ROC-AUC.

**Q1. What did the December-stage CatBoost "see" for the spike churners?** SHAP (same estimator; background = 100 Aug–Oct rows, that model's own fit data) for 60 users per cell:

| December cell | Users in December | Mean p (December-stage) | Median p | Sum of mean SHAP |
|---|---|---|---|---|
| A: auto-renew, method 41, **churned** | 1,942 | 0.005 | 0.002 | −0.028 |
| B: auto-renew, method 41, stayed | 51,433 | 0.008 | 0.006 | −0.026 |
| C: other churners | 4,131 | 0.682 | 0.901 | +0.649 |

- Cosine similarity of the mean SHAP profiles: A–B **0.99**, A–C −0.70, B–C −0.70.
- The spike churners were explained as loyal users: auto-renew, payment method and no cancellation all pushed risk down. Nothing in their features pointed to leaving.
- This supports the modelling report's reading that the spike came from outside the features: an external event in December, such as a payment-provider or billing issue, possibly. The data cannot confirm what the event was. It is not a pattern the model missed.

**Q2. Did December's labels give the final model a misleading method-41 effect?** The final models were refit on Aug–Dec, December included. February active auto-renew users in the global sample:

| Group | n | Mean SHAP of payment method (final) | (December-stage) | Mean p (final) | (December-stage) | Payment-method rank (final / Dec-stage) |
|---|---|---|---|---|---|---|
| Method 41 | 679 | −0.0096 | −0.0094 | 0.0089 | 0.0070 | 4 / 3 |
| Other methods | 284 | +0.0036 | +0.0066 | 0.0416 | 0.0390 | 3 / 1 |

- Including December did not turn method 41 into a churn signal. In February, the final model still treats method 41 as protective, to the same degree as the model that never saw December.
- Method-41 users' average risk rose slightly (0.0070 → 0.0089), which is consistent with December's higher churn being absorbed as a small level shift.

**Interpretation rule for this project:**
- The payment-method-41 spike is a **December-specific anomaly**. It must not be presented as a general churn driver.
- In February, `last_payment_method`'s large global importance comes mostly from **other** methods: those associated with manual renewals, which raise risk.

## 9. Incidents, errors and corrections

1. **Computation interrupted** (2026-11-17, about 22:24).
   - The log stops with no error and no process remained. The laptop most likely slept or shut down, despite the keep-awake call.
   - Completed by then: all CatBoost stages; EBM and XGBoost except stability; LightGBM SHAP and LIME.
   - Resumed 2026-11-18 10:13 with the same command. Stages skip existing outputs, so finished work was kept, not recomputed. The resumed run completed at 15:52 (`run_logs/xai_kkbox_compute.log`).
   - `compute_wall_time.json` records only the resumed run (5.6 h). The first run had taken about 3.0 h.
2. **EBM/LR logit-scale differences from exact values** (§2.1).
   - Diagnosed as the ±13.8 logit clip on SHAP coalitions and verified on the unclipped decision functions.
   - The saved-output test was changed to median < 1e-9 plus a bound on the maximum. A separate exactness test was added on unclipped outputs, for the EBM users with the largest clipped difference.
   - The earlier LR unclipped-exactness test was extended to EBM.
3. **EBM shape-function figure:** the binary `last_is_auto_renew` was drawn as a flat line over a meaningless range. Features with few values are now drawn as bars, and "missing" is labelled only for features that have missing values.
4. **Figure layout:** subtitles overlapped titles, and legends covered data points in the stability and faithfulness figures. The header is now a fixed height and legends sit above the panels. All 14 figures were inspected after the final run.
5. **Trial runs.** While LightGBM was still running, the analysis and figures were trial-run on five models to catch errors early. The final run over all six models overwrote every trial output.

## 10. Limitations

- **Explanations are conditional on the frozen models.** They describe how each model maps features to risk, not why users leave. Feature attributions and importances are **not causal**. Several top features (`days_to_expiry`, `days_since_last_txn`) are timing artefacts of the subscription cycle that cannot be "changed" by an intervention.
- **Correlated features share credit unpredictably.** This is most acute for LR (§3.4) and for the 16 listening features. Grouped importances (§3.2) are the safer reading.
- **Interventional SHAP and donor replacement evaluate the models on feature combinations that may be rare or impossible.** For example, `days_since_last_txn` and `days_to_expiry` are mechanically linked. Real donor values reduce this problem but do not remove it.
- **LIME's surrogate fits poorly** (median R² 0.28–0.58). Its binary representation inflates rare states, so LIME rankings should not be used on their own for KKBox.
- **Sampling.** SHAP covers 1,315 of 85,663 February users, and LIME, stability and local faithfulness cover 120 (30 per cell). Population-level SHAP figures are weighted estimates, and the bootstrap CIs reflect the sample sizes.
- **Reduced repeats relative to Telco:** permutation importance 10 repeats (Telco 30); global faithfulness 5 donor draws (Telco 10). Justified by the 60-times-larger evaluation set (single-repeat permutation τ 0.83–0.94).
- **Background size.** 100 rows from 414,095 is the largest single source of SHAP variation (§6.1).
- **Logit-scale clipping** at |13.8| slightly alters log-odds SHAP for a minority of users (§2.1). Probability-scale results are unaffected.
- **Threads.** For memory and parallelism, XGBoost and LightGBM were run with `n_jobs = 3`, set in memory only. The frozen model files were not modified (hashes verified), and prediction results do not depend on the thread count.
- **February only.** One test month is explained. December is a diagnostic, not a second explanation population.

## 11. Preservation and tests

- **Hashes re-verified after all computation** (2026-11-18 15:55, `outputs/xai/kkbox/verify_after.json`, plus a separate check):

  | Item | Files OK |
  |---|---|
  | KKBox pre-run manifest (13 frozen models and metadata, 7 inputs, December-stage CatBoost, February and December predictions) | 23 / 23 |
  | KKBox frozen artefacts (`verify_frozen`) | 13 / 13 |
  | KKBox inputs (`verify_inputs`) | 7 / 7 |
  | February test outputs (`kkbox_test_outputs_sha256.txt`) | 13 / 13 |
  | Telco explanation pre-run (`xai_telco_pre_run_sha256.txt`) | 17 / 17 |
  | Telco Phase 5 (`cf_telco_primary_sha256.txt`) | 28 / 28 |
  | Telco frozen configuration and calibrators (`verify_freeze`) | OK |

- The modelling report's numbers, the KKBox labels and feature tables, the February test results and all Telco artefacts are unchanged. There are no git commits.
- **Full test suite:** **216 / 216 pass** (198 existing + 18 new; 2026-11-18, `run_logs/xai_kkbox_full_tests.log`).

## 12. Files

| Path | Content |
|---|---|
| `src/xai_kkbox/config.py`, `core.py`, `lime_kk.py`, `compute.py`, `december.py`, `analysis.py`, `figures.py`, `run.py` | Code (design → compute → december → analyse → figures → verify) |
| `outputs/xai/kkbox/design.json`, `feature_association_matrix.csv` | Data roles, samples, weights, showcase users, correlated groups |
| `outputs/xai/kkbox/<model>/` | `shap_main.npz`, `shap_stability.npz`, `lime_common.npz`, `permutation_importance.csv`, `native.npz`, `native_info.json`, `faithfulness_local.csv`, `faithfulness_global.csv`, `timing.json` |
| `outputs/xai/kkbox/december/` | `december_cells_shap.npz`, `december_cells_mean_shap.csv`, `december_cells_summary.csv`, `february_method41_final_vs_december_stage.csv`, `december_diagnostic.json` |
| `outputs/xai/kkbox/tables/` | 23 analysis tables cited above |
| `outputs/xai/kkbox/compute_wall_time.json`, `verify_after.json` | Run time (resumed run) and post-run verification |
| `outputs/figures/xai_kkbox/` | 14 figures |
| `outputs/reports/run_logs/xai_kkbox_compute.log`, `xai_kkbox_pre_run_sha256.txt` | Run log; pre-run hashes |
| `tests/test_xai_kkbox.py` | Tests |

**Runtime** (`runtime.csv`; 3 processes in parallel, 3 threads each for XGBoost and LightGBM):

| Model | Compute time | Of which full SHAP | Of which stability |
|---|---|---|---|
| LightGBM | 8.0 h | 2.2 h | 2.7 h |
| XGBoost | 4.4 h | | |
| EBM | 2.0 h | | |
| CatBoost | 1.7 h | | |
| LR | 1.2 h | | |
| Tree | 1.0 h | | |

About 8.6 h wall time in total, over two sessions.

## 13. Proposed next step (awaiting approval)

**KKBox counterfactuals with DiCE**, mirroring Telco Phase 5, on the frozen final models and February high-risk users.

The findings here constrain that design:
- The timing features (`days_to_expiry`, `days_since_last_txn`) and history counts must be **immutable**. Only offer-type features (auto-renew, plan and price, payment method) should be allowed to change.
- Payment-method counterfactuals must not use method 41 as a "fix" on the strength of December (§8).
- Collinear features (§3.4) must be changed consistently.

As in Telco, counterfactuals will be described as model behaviour, not retention effects.
