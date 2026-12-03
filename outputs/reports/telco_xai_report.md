# Telco Explainability: SHAP, LIME, Permutation Importance and Explanation Quality (Phase 4)

**Date:** 2026-11-15 (computation 2026-11-12 to 2026-11-13)
**Status:** Phase 4 for Telco is complete. **Counterfactual (DiCE) work has not started.**
**Inputs:** the six frozen Telco models and the frozen calibrators from Step 5 (`telco_corrected_test_report.md`). The models were only loaded and scored. Nothing was refit, re-tuned, re-thresholded or re-selected.
**Code:** `src/xai_telco/`. **Tables:** `outputs/xai/telco/tables/`. **Figures:** `outputs/figures/xai_telco/`.

---

## 1. Summary

- **All four explanation methods tell the same high-level story.** SHAP, LIME, permutation importance and the native explainers agree that churn risk is driven by **Contract** and **tenure**, then **InternetService**. OnlineSecurity, TechSupport, MonthlyCharges and PaymentMethod follow. **Partner and gender contribute almost nothing** in every model.
- **All three primary models (CatBoost, EBM and LR) share the same top five global SHAP features**, differing only in order. Mean Kendall τ between their rankings is 0.84; over all six models it is 0.82.
- **SHAP and LIME largely agree on individual customers, but not perfectly.**
  - Top-5 overlap is 0.71–0.85 and Kendall τ 0.56–0.75. Agreement is highest for CatBoost and lowest for the decision tree.
  - Where both put a feature in the top five, its **direction agrees 99–100% of the time**. The disagreement is about order, not about whether a feature raises or lowers risk.
  - Disagreement is concentrated in customers where LIME's local linear fit is poor (exploratory; §5.3).
- **Stability:**
  - SHAP hardly changes when only its random seed changes (top-5 overlap ≥ 0.98; decision tree 0.94).
  - The choice of background sample matters more (0.91–0.95).
  - LIME varies more across seeds, especially for the decision tree (0.83).
  - Global rankings from SHAP and LIME are very stable (τ ≥ 0.95). Single repeats of permutation importance are not (τ 0.57–0.72), so its 30-repeat mean should be used.
- **Faithfulness:**
  - For every model, method and k ∈ {1, 3, 5}, removing the explained top-k features changes predictions far more than removing k random features (Wilcoxon p < 0.001, about 3–5× the random change).
  - One caution at the global level: SHAP's single top feature (Contract, for four models) removes less PR-AUC than permutation importance's (tenure). The two are correlated and grouped together; §7.2.
- **Output scale does not change the conclusions.** Rankings on the probability and log-odds scales agree (global τ 0.92–0.99). CatBoost's Platt calibration changes explanations negligibly (τ 0.99).
- **Explanations describe the models, not causes.** None of these results says that changing a customer's contract would change their churn. This matters for Phase 5.

## 2. Design (fixed before any explanation was computed)

The settings are in `src/xai_telco/config.py` and the data roles in `outputs/xai/telco/design.json` (created 2026-11-12, before the first explanation). Nothing was tuned on explanation results.

| Element | Choice | Reason |
|---|---|---|
| Models | All six frozen models; CatBoost, EBM and LR designated **primary** | One tree ensemble (the pre-specified reference), one glass-box additive model and one linear model. XGBoost, LightGBM and the tree are reported for completeness. |
| Feature space | The **19 original features**, via each pipeline's shared category encoder; one-hot columns never explained separately | Every model is explained over the same features. A test asserts that scoring through this space reproduces `pipe.predict_proba` exactly. |
| Explained rows | SHAP: all **1,409** test customers. LIME, stability and local faithfulness: **100 common test customers** (stratified, seed 42; 27 churners) | LIME and the repeated runs are too costly for all rows. A common set makes per-customer comparisons possible. |
| Showcase customers | Chosen from CatBoost's calibrated output and frozen threshold, **not** from any explanation: highest-risk churner, highest-risk non-churner, lowest-risk churner, closest to threshold | Avoids cherry-picking. |
| SHAP | Model-agnostic interventional permutation SHAP; background = 100 random train+val rows; 16 antithetic permutation pairs per row; three output scales from one scoring call | The same estimator for all six models, so their attributions are comparable. |
| LIME | 5,000 samples, quartile discretiser, all 19 features, sampling from the train+val distribution, 10 seeds | Library defaults except for keeping all features. |
| Permutation importance | Test set, PR-AUC drop, 30 repeats; single features and correlated groups (columns permuted together) | PR-AUC is the project's primary metric. |
| Native explainers (cross-checks) | EBM term contributions, exact LR coefficient × (x − background mean), CatBoost `ShapValues`, `shap.TreeExplainer` for XGBoost, LightGBM and the tree | Independent checks of the main SHAP estimates. |
| Correlated groups | Average-linkage clustering of an association matrix (Cramér's V, correlation ratio, \|Spearman\|) on train+val, cut at 0.5 | Gives three multi-feature groups (below). |
| Faithfulness | Replace the top-k features with values from real train+val donor rows (30 donors per customer locally; 10 repeats globally); compare with 50 random size-matched feature sets | Uses realistic replacement values rather than zeros or means, as the specification requires. |

**Correlated feature groups** (association ≥ 0.5):
- `grp_contract_tenure`: Contract, tenure.
- `grp_phone`: PhoneService, MultipleLines.
- `grp_internet_services_charges`: InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, MonthlyCharges.
- The other 9 features are singletons.

### 2.1 Correctness checks

- **Additivity.** For every model and test customer, the SHAP values plus the base value equal the prediction on all three scales. The largest error is 1.3e-14, with one exception: EBM test customer 500 (5.2e-6 logit; §8, item 2).
- **Agreement with exact attributions.** For the two additive models, the permutation estimates equal the closed-form interventional SHAP: EBM term contributions centred on the background, and LR coefficient × (x − mean). The maximum difference is 0 to machine precision, again except EBM customer 500.
- **Reproducibility.** SHAP with a fixed seed is bit-identical across runs, and so is LIME with a fixed seed (tests).
- **Tests:** `tests/test_xai_telco.py`; 130/130 pass across the whole project.

## 3. Global importance

Figures: `shap_global_all_models.png`, `shap_beeswarm_<model>.png`, `lime_global_all_models.png`, `permutation_all_models.png`. Table: `global_importance.csv`.

### 3.1 Global SHAP rank (mean |SHAP| on churn probability, 1,409 test customers; 1 = most important)

| Feature | CatBoost | EBM | LR | XGBoost | LightGBM | Tree |
|---|---|---|---|---|---|---|
| Contract | **1** | 2 | 2 | **1** | **1** | **1** |
| tenure | 2 | **1** | **1** | 2 | 2 | 2 |
| InternetService | 3 | 3 | 3 | 3 | 3 | 3 |
| OnlineSecurity | 4 | 5 | 5 | 4 | 4 | 8 |
| MonthlyCharges | 5 | 4 | 4 | 5 | 6 | 4 |
| TechSupport | 7 | 7 | 7 | 6 | 5 | 7 |
| PaymentMethod | 6 | 8 | 6 | 7 | 7 | 6 |
| ChargesDeviation | 12 | 9 | 17 | 10 | 12 | 9 |
| gender | 18 | 18 | 18 | 17 | 17 | 17.5 |
| Partner | 19 | 19 | 19 | 18 | 18.5 | 12 |

The decision tree is the outlier, as expected from a single tree. It does not use several features at all (rank ties at 17.5). It uses Partner, which no other model relies on.

### 3.2 Permutation importance (PR-AUC drop on test, mean of 30 repeats)

| Feature | CatBoost | EBM | LR | XGBoost | LightGBM | Tree |
|---|---|---|---|---|---|---|
| tenure | 0.158 | 0.157 | 0.143 | 0.143 | 0.135 | 0.143 |
| Contract | 0.079 | 0.066 | 0.034 | 0.098 | 0.124 | 0.147 |
| InternetService | 0.022 | 0.021 | 0.020 | 0.025 | 0.029 | 0.081 |

Permutation importance ranks **tenure first in five of six models**, while SHAP ranks Contract first in four. The two measure different things:
- SHAP measures how much a feature moves each customer's prediction.
- Permutation importance measures how much ranking quality is lost when the feature's link to the outcome is broken.

Breaking tenure alone hurts more partly because Contract cannot stand in for it. Contract has only three levels, while tenure carries finer information. These values describe the models and are not causal effects.

### 3.3 Agreement between methods within each model (`agreement_global_methods.csv`)

Kendall τ between global rankings:

| Model | SHAP–LIME | SHAP–Permutation | SHAP–Native | LIME–Permutation |
|---|---|---|---|---|
| CatBoost | 0.88 | 0.78 | 0.93 | 0.79 |
| EBM | 0.72 | 0.69 | 0.99 | 0.62 |
| LR | 0.80 | 0.68 | 0.95 | 0.72 |
| XGBoost | 0.84 | 0.77 | 0.99 | 0.69 |
| LightGBM | 0.93 | 0.82 | 0.95 | 0.77 |
| Tree | 0.71 | 0.74 | 0.94 | 0.62 |

- **Native vs SHAP:** high everywhere. For EBM and LR the attributions are identical (§2.1). For the tree models, the native TreeSHAP estimates a different quantity (path-dependent, on the model margin), so values differ by up to 0.17–0.30 logit while rankings still agree. This is expected and is not a discrepancy.
- **Permutation importance agrees least with the others**, partly because single repeats are noisy (§6.2) and partly because it measures something else (§3.2).
- **EBM's own term importance** agrees with SHAP at τ = 0.98.

### 3.4 Features where SHAP and LIME disagree globally (rank difference ≥ 5; `disagreement_features.csv`)

| Model | Feature | SHAP rank | LIME rank |
|---|---|---|---|
| EBM | PhoneService | 15 | 7 |
| EBM | ChargesDeviation | 9 | 15 |
| Tree | PhoneService | 17.5 | 12 |
| Tree | ChargesDeviation | 9 | 18 |

LIME gives PhoneService more weight and ChargesDeviation less. A plausible explanation, **not tested here**:
- LIME samples each feature independently, which produces unrealistic combinations such as PhoneService = No with MultipleLines = Yes. Its weight for PhoneService then reflects model behaviour in regions with no real customers.
- LIME's quartile bins blur ChargesDeviation, a continuous feature whose effect sits in narrow ranges.

## 4. Output scale and calibration (`output_scale_comparison.csv`)

| Model | Global τ, probability vs log-odds | Mean local τ, probability vs log-odds |
|---|---|---|
| CatBoost | 0.98 | 0.92 |
| EBM | 0.99 | 0.89 |
| LR | 0.95 | 0.91 |
| XGBoost | 0.99 | 0.93 |
| LightGBM | 0.98 | 0.95 |
| Tree | 0.92 | 0.90 |

- **The probability scale is primary** in this report, because it is what the business reads.
- **Log-odds** is the native additive scale of LR, EBM and the boosted models. On that scale the attributions of a high-risk customer are not compressed by the sigmoid, so local rankings can differ slightly.
- **CatBoost, raw vs Platt-calibrated probability:** SHAP global τ 0.99, local τ 0.997, and total |SHAP| ratio 1.014. LIME local τ 0.997, top-5 overlap 0.998. Calibration is close to the identity here (slope 1.028), so it can be ignored for explanation.
- **Raw attribution sizes are not compared across models** (as the specification requires). Cross-model comparisons use ranks and overlaps only.

## 5. Local explanations and SHAP–LIME agreement

Figures: `local_shap_lime_<case>.png` (four showcase customers, three primary models), `agreement_local_shap_lime.png`. Tables: `agreement_local_shap_lime_summary.csv`, `disagreement_cases.csv`.

### 5.1 Showcase customers

| Case | Customer | Note |
|---|---|---|
| Highest-risk churner (TP) | 1069-XAIEM | |
| Highest-risk non-churner (FP) | 4927-WWOOZ | |
| Lowest-risk churner (FN) | 6598-RFFVI | |
| Closest to threshold | 7426-WEIJX | CatBoost p = 0.329, did not churn |

Example (borderline customer 7426-WEIJX):
- In all three primary models, SHAP's largest attribution is tenure = 60 (lowers risk).
- Next come a month-to-month contract and fibre-optic internet (raise risk) and OnlineSecurity = Yes (lowers risk).
- LIME puts Contract first for CatBoost and EBM, but the directions are the same.

### 5.2 Agreement (100 common customers; LIME run 0; mean with 95% bootstrap CI)

| Model | Top-5 overlap | Kendall τ (19 features) | Sign agreement, shared top-5 |
|---|---|---|---|
| CatBoost | 0.85 [0.82, 0.87] | 0.75 | 1.000 |
| LightGBM | 0.81 | 0.73 | 1.000 |
| XGBoost | 0.78 | 0.70 | 1.000 |
| LR | 0.74 | 0.67 | 0.988 |
| EBM | 0.74 | 0.61 | 1.000 |
| Tree | 0.71 | 0.56 | 0.998 |

Averaging LIME over 10 seeds increases τ by 0.01–0.10, most for the decision tree. It barely changes top-5 overlap, so LIME's own sampling noise explains only part of the disagreement.

### 5.3 Where disagreement occurs (exploratory, not pre-specified)

LIME's local fit (R²) is moderate: mean 0.47–0.51, and 0.35 for the decision tree (`lime_local_fit_r2.csv`). Per customer, a poorer LIME fit goes with lower SHAP–LIME agreement:

| Model | Spearman ρ (LIME R², SHAP–LIME τ) | p |
|---|---|---|
| EBM | 0.68 | 1e-14 |
| CatBoost | 0.54 | 7e-9 |
| XGBoost | 0.53 | 1e-8 |
| LightGBM | 0.53 | 2e-8 |
| LR | 0.49 | 2e-7 |
| Tree | 0.18 | 0.07 |

- Test customer 739 is among the three lowest-agreement customers for five models, with LIME R² between 0.13 and 0.18.
- For LR on this customer, SHAP gives tenure −0.020, while LIME gives "tenure in this quartile" +0.068.
- The two answer different questions. SHAP compares the exact value with the background. LIME compares being inside versus outside the quartile bin under its own sampling distribution.
- **Practical reading:** a LIME explanation with low R² should not be shown to a user without a warning. The dashboard should display R².

## 6. Stability

### 6.1 Local stability (100 common customers, 10 runs; `stability_local_summary.csv`, `stability_local.png`)

| Model | SHAP seed: top-5 / τ | SHAP background bootstrap: top-5 / τ | LIME seed: top-5 / τ |
|---|---|---|---|
| CatBoost | 0.99 / 0.98 | 0.95 / 0.93 | 0.97 / 0.84 |
| EBM | 0.99 / 0.98 | 0.93 / 0.90 | 0.92 / 0.87 |
| LR | 0.99 / 0.99 | 0.91 / 0.91 | 0.89 / 0.86 |
| XGBoost | 0.98 / 0.99 | 0.94 / 0.93 | 0.94 / 0.85 |
| LightGBM | 0.99 / 0.99 | 0.93 / 0.95 | 0.94 / 0.78 |
| Tree | 0.94 / 0.92 | 0.91 / 0.86 | 0.83 / 0.63 |

- **Sign stability of the top-5 features is ≥ 0.9998** for every model and source; repeated runs never flip a top feature's direction.
- **The background sample matters more for SHAP than the explainer seed.** A 100-row background is adequate, but this source of variation should be reported whenever SHAP is used.
- **LIME is least stable on the decision tree.** Its piecewise-constant output gives LIME's linear fit little gradient to follow.

### 6.2 Global stability (`stability_global_summary.csv`, `stability_global_rank_intervals.png`)

| Source | τ range across models | Top-5 overlap range |
|---|---|---|
| SHAP, 200 bootstrap resamples of test customers, vs full ranking | 0.988–0.999 | 1.00 (tree 0.92) |
| SHAP, 10 background bootstraps, pairwise | 0.97–0.99 | 0.91–1.00 |
| LIME, 10 seeds, pairwise | 0.95–0.99 | 1.00 |
| Permutation importance, **single** repeats, pairwise | 0.57–0.72 | 0.74–0.88 |

The global SHAP and LIME rankings can be trusted to within a rank or two. A single permutation-importance run cannot, which is why the 30-repeat mean is used throughout.

### 6.3 Correlated features (`stability_exchange_summary.csv`)

The specification asks whether correlated features "exchange" credit between runs. For pairs of features in a customer's top 8, the analysis compared how often their order flipped between runs, for pairs within a correlated group versus pairs from different groups:
- **Within-group pairs flip slightly more often than between-group pairs** in 18 of 19 model × source combinations (the exception is XGBoost with LIME seeds). For example, under SHAP background bootstrap: LR 0.134 vs 0.073, LightGBM 0.078 vs 0.052.
- **Their attributions move together across runs rather than trading off.** The across-run correlation of |attribution| is positive within groups (0.31–0.38 for the background bootstrap), not negative.
- The effect is therefore modest: correlated features are less clearly ordered relative to each other, but there is no evidence of one taking credit from the other.

## 7. Faithfulness

### 7.1 Local (100 customers; `faithfulness_local_summary.csv`, `faithfulness_local.png`)

Values are the mean |change in p| when the top-k features are replaced by donor values, minus the same for random k-feature sets:

| Model | k=1 SHAP | k=1 LIME | k=1 Perm (global) | k=3 SHAP | k=5 SHAP |
|---|---|---|---|---|---|
| CatBoost | +0.087 | +0.063 | +0.069 | +0.119 | +0.120 |
| EBM | +0.081 | +0.081 | +0.067 | +0.113 | +0.109 |
| LR | +0.082 | +0.081 | +0.079 | +0.103 | +0.103 |
| XGBoost | +0.087 | +0.071 | +0.064 | +0.115 | +0.116 |
| LightGBM | +0.094 | +0.085 | +0.058 | +0.117 | +0.114 |
| Tree | +0.133 | +0.104 | +0.113 | +0.158 | +0.130 |

- **Every difference is positive**, with bootstrap CIs excluding 0 and Wilcoxon p < 0.001 for every model, method and k.
- At k = 1, **local SHAP is the most faithful method for every model** (tied with LIME for EBM), and local explanations beat the global ranking applied to everyone.
- The top-k sets fall at roughly the 81st–91st percentile (k = 3 and 5) of the 50 random sets for each customer.
- **Group masking:** replacing a customer's highest-SHAP correlated group together beats random sets of the same size (+0.067 to +0.136).

### 7.2 Global (all 1,409 test customers, PR-AUC drop; `faithfulness_global_summary.csv`, `faithfulness_global.png`)

| Model | k=1 SHAP | k=1 Perm | k=3 (all methods) | k=5 SHAP | Random k=5 (mean / 95th pct) |
|---|---|---|---|---|---|
| CatBoost | 0.075 (Contract) | 0.147 (tenure) | 0.278 | 0.323 | 0.103 / 0.265 |
| EBM | 0.147 (tenure) | 0.147 | 0.271 | 0.300 | 0.101 / 0.263 |
| LR | 0.136 (tenure) | 0.136 | 0.233 | 0.271 | 0.082 / 0.220 |
| XGBoost | 0.093 (Contract) | 0.133 (tenure) | 0.275 | 0.314 | 0.103 / 0.260 |
| LightGBM | 0.120 (Contract) | 0.126 (tenure) | 0.282 | 0.346 | 0.107 / 0.263 |
| Tree | 0.138 (Contract) | 0.138 | 0.314 | 0.320 | 0.114 / 0.273 |

- **At k = 3 and k = 5, every method's top features beat all 50 random sets**, for every model.
- **At k = 1, SHAP's choice of Contract (CatBoost, XGBoost, LightGBM) is beaten by tenure**: 88% of the random single features fall below it, and those above it are tenure draws. For the tree, 94% fall below. Permutation importance, which optimises this exact quantity, picks tenure and does better.
- This is not unfaithfulness. Contract and tenure carry overlapping information, so removing one leaves the other to compensate, and SHAP shares credit between them.
- Removing the **Contract + tenure group** together costs 0.21–0.27 PR-AUC, more than 98% of random pairs.
- The large **internet/services group** (8 features) is no more damaging than random 8-feature sets (42–62% below). This is because random 8-feature sets usually include Contract or tenure.
- The phone group is negligible.

## 8. Incidents, errors and corrections

1. **Computation interrupted** (2026-11-12, about 21:24).
   - No process remained, and the cause is not logged; sleep or the end of the session is most likely.
   - Resumed 2026-11-13 18:29. Stages skip existing outputs, so finished work was kept, not recomputed.
   - Two resume errors of mine:
     - The first relaunch failed in the launcher before doing any work: `runpy` made the worker unpicklable under Windows' process spawning.
     - Only four models were relaunched at first. The decision tree and LR stability and faithfulness stages were then run separately from 19:57.
   - All of this is recorded in `run_logs/xai_telco_compute.log`.
2. **EBM customer 500 (shap library behaviour).**
   - shap 0.54's tabular masker uses `np.isclose` to skip re-scoring rows it considers unchanged.
   - This customer's ChargesDeviation (−9.150000000000091) counts as "equal" to background row 71 (−9.149999999999636). EBM has a bin edge between the two values (Δlogit 0.0028).
   - Result: an additivity error of 5.2e-6 logit, and up to 2.8e-5 against the exact attributions, on this one customer only. This is negligible for every result.
   - The tests require exactness everywhere except the 26 test customers identified in advance by this pattern, which get a tolerance of 1e-4. A separate test checks that this exception stays small.
3. **Analysis bug fixed before reporting.**
   - The local faithfulness summary looped over every `k` in the data, including group sizes 2 and 8, which produced 48 empty rows.
   - It now loops over the configured k = 1, 3, 5. The other rows were unaffected.
4. **Figure layout:** the subtitle overlapped the title in the three all-model global figures. Fixed and regenerated; all figures were inspected.

## 9. Limitations

- **Explanations are of the models, not of customers' behaviour.** Correlated features (Contract and tenure; the internet group) mean that attributions to any one of them are shared.
- **Interventional SHAP and donor replacement evaluate the model on combinations of features that may be rare.** This is reduced but not removed by using real donor rows.
- **The common set of 100 customers (27 churners) limits precision** for local metrics. The CIs above reflect this.
- **LIME results depend on its settings** (quartile discretiser, 5,000 samples, independent sampling); other settings could change agreement.
- **Telco is a single snapshot.** No temporal or out-of-population stability is tested here; KKBox will provide that.
- **Fairness by group** (e.g., SeniorCitizen, gender) is not part of this phase and is still to be done for the dissertation.

## 10. Files

| Path | Content |
|---|---|
| `src/xai_telco/config.py`, `core.py`, `compute.py`, `analysis.py`, `figures.py`, `run.py` | Code (stages: design → compute → analyse → figures) |
| `outputs/xai/telco/design.json`, `feature_association_matrix.csv` | Data roles, showcase customers, correlated groups |
| `outputs/xai/telco/<model>/` | `shap_test.npz`, `shap_stability.npz`, `lime_common.npz`, `permutation_importance.csv`, `native.npz`, `faithfulness_local.csv`, `faithfulness_global.csv`, `timing.json` |
| `outputs/xai/telco/tables/` | 17 analysis tables cited above |
| `outputs/figures/xai_telco/` | 27 figures |
| `outputs/reports/run_logs/xai_telco_compute.log`, `xai_telco_pre_run_sha256.txt` | Run log; pre-run hashes of the frozen artefacts |
| `tests/test_xai_telco.py` | Tests |

**Runtime** (single-threaded per model, 4–6 models in parallel, peak about 270 MB per process): CatBoost was the slowest. Its full SHAP on 1,409 customers took 42 min and the stability runs 36 min. In total, about 1.5 h wall time for four models plus 9 min for the tree and LR stages (`runtime.csv`).

## 11. Preservation

- The SHA-256 hashes of all frozen models, calibrators, the frozen configuration and the test predictions were re-checked after the interruption and still match `xai_telco_pre_run_sha256.txt`.
- The legacy models, KKBox outputs and earlier reports are unchanged. There are no git commits.

## 12. Proposed next step (awaiting approval)

**Phase 5: counterfactuals with DiCE** on the frozen Telco models. Proposal:
- Explain the three primary models.
- Keep immutable features fixed: tenure, SeniorCitizen, gender, Partner, Dependents.
- Allow only changes a company could plausibly offer: Contract, services, PaymentMethod, PaperlessBilling, with MonthlyCharges consistent with the services.
- Measure validity, proximity, sparsity and plausibility, and test robustness of counterfactuals across models.

Value analysis stays scenario-only, with no causal claims. The global faithfulness result in §7.2, that Contract and tenure overlap, suggests counterfactuals that change Contract will look strong but must not be read as retention effects.
