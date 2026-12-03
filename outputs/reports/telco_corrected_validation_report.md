# Corrected Telco modelling (Step 5): validation-stage report

- **Dates:** 2026-11-11 to 2026-11-12.
- **Status:** ✅ training, tuning, validation and calibration are complete. Work has stopped here, as instructed.
  - **The final test set has not been scored.** No SHAP, LIME or DiCE work has started.
  - Every number in this report is from the **training split** (cross-validation and out-of-fold predictions) or the **validation split**.
- **Code:** `src/telco_corrected/`.
  - The legacy scripts (`src/prepare_telco.py`, `src/train_models.py`, …) and their outputs are unchanged.

## 1. Changes to the implementation

| File | Status | Purpose |
|---|---|---|
| `src/telco_corrected/config.py` | new | seeds, budgets, paths, profit assumptions, and **decision rules written before any result** |
| `src/telco_corrected/data.py` | new | reproduces the legacy split *with* `customerID` and asserts that it equals the saved CSVs; stratified validation split; variants A and B |
| `src/telco_corrected/pipelines.py` | new | leakage-safe pipelines (encode → [SMOTENC at fit time only] → model adapter → weighted model) and Optuna search spaces |
| `src/telco_corrected/metrics.py` | new | metrics, calibrators fitted on out-of-fold predictions, and the **corrected expected-value calculation** |
| `src/telco_corrected/run_validation.py` | new | resumable stages: `tune1`, `eval1`, `variant`, `tune2`, `eval2`, `final`, `timing`. **It contains no code path that scores the test set** (a unit test checks this) |
| `src/telco_corrected/figures.py` | new | 4 validation figures |
| `tests/test_telco_corrected.py` | new | 31 tests (§8) |
| `outputs/models/telco_corrected/` | new | 24 fitted pipelines, each saved with its calibrators, out-of-fold predictions and parameters (7.3 MB, git-ignored). All were fitted on the training split only |
| `outputs/metrics/telco_corrected/` | new | split manifest and summary; 24 tuning studies; 24 evaluations with validation predictions; decision records; comparison tables; profit sensitivity; quiet timings |
| `outputs/figures/telco_corrected/` | new | variant, imbalance, calibration and expected-value figures |
| `outputs/reports/run_logs/telco_*.log` | new | every run log |
| `kkbox_feature_report.md` §11, `phase_1_implementation_plan.md` §C | updated | Step-4 review decisions D4.1–D4.9 recorded (Section 1 of the instructions). **No KKBox table was rebuilt** |

**Not modified:**
- the six legacy models;
- `data/processed/telco_*.csv`;
- `outputs/telco_model_metrics.csv` (MD5 checksums OK);
- all KKBox outputs, including the 79 log part files.

**Git:** no commits; the staged set is untouched.

## 2. Split (seed 42)

| Split | Rows | Churners | Prevalence | Share |
|---|---|---|---|---|
| Train | 4,507 | 1,196 | 26.54% | 64.0% |
| Validation | 1,127 | 299 | 26.53% | 16.0% |
| **Test (untouched)** | 1,409 | 374 | 26.54% | 20.0% |

How the split was built:
- **Test:** the legacy test file. It is reproduced from the raw data with `customerID` and asserted equal to `data/processed/telco_test.csv`.
- **Validation:** a stratified 20% of the legacy training file.
- **Manifest:** `outputs/metrics/telco_corrected/telco_split_manifest.csv` (customerID → split).

## 3. Method

**Preprocessing.** Every statistic is learned inside `fit`, on training folds only:
- category vocabulary → integer codes;
- then a model-specific representation:
  - LR: one-hot encoding plus standardised numerics;
  - DT, XGB and LGBM: one-hot encoding plus raw numerics;
  - CatBoost: native categorical features;
  - EBM: nominal features.
- `SeniorCitizen` is treated as categorical, so SMOTENC never interpolates it.

**Imbalance strategies.** Each was tuned separately for every model:
- `none`;
- `balanced`: sklearn "balanced" sample weights, computed inside `fit` and applied in **the same way for all six models**;
- `smotenc`: SMOTENC as an imblearn pipeline step, so it runs on training folds at fit time only and never on validation or test data.
- **Why SMOTENC is included:** the specification requires SMOTE to be compared. SMOTENC is used rather than SMOTE because 16 of the 19 features are categorical.

**Tuning.**
- Optuna TPE (seed 42), **30 trials for every model, variant and strategy** (24 studies, 720 trials).
- Objective: mean PR-AUC over 5 stratified folds of the **training split**.
- Fixed settings:
  - EBM `outer_bags = 8` (default 14): benchmark CV PR-AUC 0.6694 vs 0.6697 at half the cost;
  - CatBoost keeps its native categorical handling; one-hot encoding was faster but cost 0.011 PR-AUC in the benchmark.

**Calibration and threshold.**
- For each configuration: 5-fold out-of-fold predictions on the training split, followed by Platt (sigmoid) or isotonic calibrators fitted on those predictions (equivalent to `CalibratedClassifierCV(ensemble=False)`).
- The F1 threshold is chosen on the calibrated out-of-fold training predictions.
- Validation is only scored.

**Pre-registered decision rules** (`config.DECISION_RULES`, written before any result):
- **Variant:** paired bootstrap of the mean PR-AUC difference across the six baseline models. If its CI includes 0, choose B provided its Brier score is ≤ +0.002 worse.
- **Imbalance:** best validation PR-AUC; differences < 0.005 are ties, resolved toward the simpler strategy.
- **Calibration:** lowest validation Brier; differences < 0.001 are ties, resolved toward the simpler method.
- **Best model:** highest validation PR-AUC, with bootstrap CIs.

## 4. Validation results

### 4.1 TotalCharges variant: **B (ChargesDeviation) selected, on the tie-break only**

Mean difference B − A over the six baseline models (1,000 paired bootstrap resamples of validation customers):

| Metric | Estimate | 95% CI |
|---|---|---|
| PR-AUC | −0.0031 | [−0.0074, +0.0013] |
| ROC-AUC | −0.0017 | [−0.0041, +0.0006] |
| Brier | +0.0008 | [−0.0001, +0.0016] |

- **Performance doesn't distinguish the variants.** A's point estimates are slightly better, but every CI includes 0.
- B was chosen under the pre-registered rule for its **lower collinearity**: TotalCharges vs tenure × MonthlyCharges has r = 0.9996, which matters for the explanation-stability experiments. Its Brier cost (+0.0008) is within the 0.002 tolerance.
- **This is an explanation-quality choice, not a performance gain.**
- Per-model table: `validation_variant_table.csv`; figure: `telco_val_variant_comparison.png`.

| Model | PR-AUC A | PR-AUC B | Brier A | Brier B |
|---|---|---|---|---|
| Logistic regression | 0.6661 | 0.6663 | 0.1332 | 0.1336 |
| Decision tree | 0.6478 | 0.6364 | 0.1372 | 0.1408 |
| XGBoost | 0.6730 | 0.6721 | 0.1327 | 0.1324 |
| LightGBM | 0.6694 | 0.6658 | 0.1331 | 0.1337 |
| CatBoost | 0.6776 | 0.6746 | 0.1320 | 0.1323 |
| EBM | 0.6707 | 0.6709 | 0.1326 | 0.1329 |

### 4.2 Imbalance handling: **no adjustment for all six models**

Validation PR-AUC (uncalibrated, variant B) and mean predicted probability:

| Model | none | balanced | smotenc | Mean p̂: none / balanced / smotenc |
|---|---|---|---|---|
| Logistic regression | **0.6663** | 0.6655 | 0.6614 | 0.259 / 0.413 / 0.388 |
| Decision tree | 0.6364 | **0.6407** (tie) | 0.6055 | 0.258 / 0.406 / 0.366 |
| XGBoost | **0.6721** | 0.6692 | 0.6651 | 0.259 / 0.404 / 0.369 |
| LightGBM | 0.6658 | **0.6684** (tie) | 0.6578 | 0.259 / 0.403 / 0.364 |
| CatBoost | **0.6746** | 0.6733 | 0.6603 | 0.260 / 0.404 / 0.363 |
| EBM | **0.6709** | 0.6688 | 0.6390 | 0.257 / 0.401 / 0.356 |

The observed churn rate is 0.265.

- **Class weighting never improved ranking by more than 0.005 PR-AUC.** For DT (+0.0043) and LightGBM (+0.0026) it was marginally higher, which the rule treats as a tie resolved to "none".
- **SMOTENC was worst for every model** (−0.004 to −0.032).
- Both adjustments **inflate predicted probabilities** to 0.36–0.41, against a true rate of 0.265. This reproduces the audit's finding about the legacy weighted models.
- The unweighted models are already close to the base rate (0.257–0.260).
- Decision: **no imbalance adjustment.** The 26.5% churn rate is handled by **threshold tuning** (an F1-optimal threshold chosen on out-of-fold training predictions) and by top-k targeting.
- Figure: `telco_val_imbalance_comparison.png`.

### 4.3 Calibration

Validation Brier score by calibration method (strategy "none"):

| Model | none | Platt | isotonic | **Selected** |
|---|---|---|---|---|
| Logistic regression | 0.13362 | 0.13323 | 0.13456 | none (tie) |
| Decision tree | 0.14083 | 0.14041 | 0.13994 | none (tie) |
| XGBoost | 0.13237 | 0.13215 | 0.13253 | none (tie) |
| LightGBM | 0.13370 | 0.13274 | 0.13308 | none (tie, Δ 0.00096) |
| CatBoost | 0.13230 | 0.13218 | **0.13122** | **Platt** (isotonic best; Platt within 0.001; "none" 0.00108 worse) |
| EBM | 0.13287 | 0.13291 | 0.13420 | none |

- The unweighted models are already well calibrated:
  - ECE is 0.024–0.039;
  - the mean predicted probability is within 0.008 of prevalence.
- Post-hoc calibration changes Brier by at most 0.001 (CatBoost: 0.0011).
- **The overestimation found in the audit came from class weighting, and removing the weighting resolves it.**
- The isotonic curves are noisy at high probabilities, where the bins hold few validation customers.
- Figure: `telco_val_calibration_curves.png`.

### 4.4 Final configurations on validation (variant B, no imbalance adjustment)

| Model | Calibration | ROC-AUC | PR-AUC [95% CI] | F1 (thr) | Recall top 10% | Prec. top 10% | Brier | ECE | Mean p̂ |
|---|---|---|---|---|---|---|---|---|---|
| **CatBoost** | Platt | 0.851 | **0.675** [0.618, 0.730] | 0.642 (0.325) | 0.288 | 0.761 | **0.1322** | 0.033 | 0.261 |
| XGBoost | none | **0.852** | 0.672 [0.615, 0.729] | **0.645** (0.308) | 0.281 | 0.743 | 0.1324 | 0.032 | 0.259 |
| EBM | none | 0.850 | 0.671 [0.612, 0.728] | 0.642 (0.295) | **0.291** | **0.770** | 0.1329 | 0.032 | 0.258 |
| Logistic regression | none | 0.848 | 0.666 [0.609, 0.723] | 0.641 (0.334) | 0.284 | 0.752 | 0.1336 | **0.024** | 0.259 |
| LightGBM | none | 0.850 | 0.666 [0.611, 0.725] | 0.630 (0.285) | 0.284 | 0.752 | 0.1337 | 0.039 | 0.260 |
| Decision tree | none | 0.830 | 0.636 [0.581, 0.693] | 0.624 (0.355) | 0.281 | 0.743 | 0.1408 | 0.032 | 0.266 |

The observed prevalence is 0.265.

- **Recall in the top 10% has a ceiling of 0.378** here: 113 customers are targeted and there are 299 churners. The observed 0.28–0.29 corresponds to 74–77% precision.
- **Best validation model:** CatBoost with Platt calibration (PR-AUC 0.6746).
- Paired bootstrap of best − model (`validation_paired_vs_best.csv`):

| vs CatBoost | ΔPR-AUC | 95% CI | Distinguishable? |
|---|---|---|---|
| XGBoost | 0.0025 | [−0.006, 0.011] | no |
| EBM | 0.0037 | [−0.006, 0.014] | no |
| Logistic regression | 0.0083 | [−0.014, 0.032] | no |
| LightGBM | 0.0088 | [−0.002, 0.017] | no |
| Decision tree | 0.0382 | [0.010, 0.068] | **yes, worse** |

**Five of the six models can't be separated on validation.** Only the decision tree is reliably worse. All six final configurations go forward to the explanation experiments, as the research design requires.

### 4.5 Hypothetical retention value (not causal)

Validation set, k = 113 (top 10%). Assumptions:
- offer cost c = 20;
- success rate s = 0.15;
- customer value V = MonthlyCharges × 12.

These are the legacy c and s, kept as fixed a-priori values; **no assumption was chosen using labels**.

| Model | Model-based EV, top 10% | Random 10% (expected) | Label-based value, top 10% | Label-based, random (expected) |
|---|---|---|---|---|
| Logistic regression | 10,077 | 1,739 | **10,820** | 1,878 |
| Decision tree | **10,653** | 1,884 | 10,207 | 1,878 |
| XGBoost | 10,008 | 1,734 | 10,267 | 1,878 |
| LightGBM | 9,293 | 1,694 | 10,227 | 1,878 |
| CatBoost | 10,166 | 1,784 | 10,493 | 1,878 |
| EBM | 10,228 | 1,722 | 10,673 | 1,878 |

- **The legacy bug is fixed.** The value now depends on each model's predictions; the legacy calculation gave a constant 3,525 for every model.
- **Model-based EV is not a measure of model quality.**
  - It uses each model's own probabilities, so a model that is more confident in its top 10% scores higher. The decision tree has the *highest* model-based EV but a *below-average* label-based value.
  - The two quantities are therefore always reported together, and EV is never used to choose a model.
- **Sensitivity:** 108 assumption combinations (c ∈ {10, 20, 50}, s ∈ {0.05, 0.10, 0.15, 0.30}, H ∈ {6, 12, 24} months, q ∈ {5, 10, 20}%), validation only, in `validation_profit_sensitivity.csv`.
  - Targeting by risk beats random targeting in **all 108 combinations**.
  - The targeted campaign itself has **negative** EV in 13 of them (s = 0.05–0.10 with c = 50, or H = 6 months).
- **Status:** a hypothetical scenario. The data contain no offers or responses, and s is assumed independent of risk. Only an A/B test or uplift model could establish real retention impact.

### 4.6 Hyperparameters (selected; all with seed 42)

| Model | Parameters |
|---|---|
| Logistic regression | C = 0.0253 (L2, lbfgs) |
| Decision tree | max_depth = 11, min_samples_leaf = 49, gini, ccp_alpha = 1.31e-4 |
| XGBoost | n_estimators = 517, max_depth = 3, learning_rate = 0.0101, subsample = 0.695, colsample_bytree = 0.599, min_child_weight = 2.04, reg_lambda = 1.64 |
| LightGBM | n_estimators = 130, num_leaves = 6, learning_rate = 0.0266, min_child_samples = 17, subsample = 0.783, colsample_bytree = 0.787, reg_lambda = 3.81 |
| CatBoost | iterations = 781, depth = 4, learning_rate = 0.0110, l2_leaf_reg = 5.01; Platt calibration |
| EBM | learning_rate = 0.0833, interactions = 0, max_leaves = 2, min_samples_leaf = 7, max_bins = 256, outer_bags = 8 |

The full trial histories are in `outputs/metrics/telco_corrected/studies/`.

- The **selected EBM has no interaction terms** (interactions = 0): a purely additive model. This simplifies its shape-function explanations.
- **Seeds:** 42 for the split, CV folds, Optuna sampler, models, SMOTENC and bootstraps.
- Reproducibility is unit-tested: identical predictions on refit for all 18 model × strategy combinations.

### 4.7 Training and prediction time

Single-threaded, median of 3 runs, measured on a quiet machine (`validation_timing_quiet.csv`):

| Model | Fit (4,507 rows) | Predict per 1,000 rows |
|---|---|---|
| Logistic regression | 0.15 s | 29 ms |
| Decision tree | 0.13 s | 26 ms |
| LightGBM | 0.25 s | 40 ms |
| XGBoost | 1.78 s | 41 ms |
| EBM | 3.82 s | 36 ms |
| CatBoost | 41.0 s | 50 ms |

The `fit_seconds` column in the per-configuration tables was measured while other jobs were running, so it shouldn't be used for comparison.

## 5. Decisions (for review)

| Decision | Choice | Evidence |
|---|---|---|
| TotalCharges variant | **B: ChargesDeviation** | performance equivalent (CI includes 0); chosen for lower collinearity under the pre-registered tie rule |
| Imbalance handling | **None for all six models**; threshold tuning on out-of-fold training predictions | weighting and SMOTENC never improve PR-AUC beyond the tie margin and inflate p̂ to 0.36–0.41 |
| Calibration | none for 5 models; **Platt for CatBoost** | the unweighted models are already calibrated; calibration changes Brier by ≤ 0.0011 |
| Best validation model | **CatBoost (Platt)**; statistically tied with XGBoost, EBM, LR and LightGBM | paired bootstrap |
| Final test protocol (proposed; **not executed**) | refit each final configuration on train + validation (5,634 rows) with the same hyperparameters; refit the CatBoost calibrator on 5-fold out-of-fold predictions; recompute the F1 thresholds on out-of-fold predictions; then score the test set **once** for all six models, with bootstrap CIs and the same metrics and value scenario | — |

## 6. Tests

**107/107 tests pass**, including 31 new tests in `tests/test_telco_corrected.py`:

| Area | Tests |
|---|---|
| Split integrity | sizes 4,507 / 1,127 / 1,409; stratification within 0.002; train ∪ validation equals the legacy train file; test identical to the legacy file |
| No train/test leakage | IDs disjoint across all three splits; runner source and signatures checked so the test set can't be scored |
| Preprocessing fitted on training data only | encoder vocabulary equals the training categories; scaler mean equals the training mean; unseen validation categories handled; validation never changes the fitted state |
| Feature variants | A has TotalCharges and not ChargesDeviation; B the reverse; the formula; tenure = 0 gives 0; an invalid variant is rejected |
| Imbalance handling | balanced weights equalise class totals; "none" passes no weights; SMOTENC balances the training data but validation keeps its size; no sampler in non-SMOTE pipelines |
| Calibration | Platt and isotonic improve Brier on distorted probabilities, stay within [0, 1] and are monotone; "none" is the identity |
| Profit | hand calculation of EV and of the label-based value; random-targeting expectation; regression test for the legacy bug (same k, different p → different EV) |
| Metrics | recall and precision at top k; F1-optimal threshold vs brute force; ECE by hand |
| Reproducibility | 18 model × strategy pipelines refit to identical predictions |

Before the real runs, an **end-to-end smoke run** (2 trials, 2 models) was executed in the scratchpad. It informed no decision.

## 7. Deviations, incidents and limitations

1. **Runtime and interruptions.**
   - Tuning used about 22 h of wall-clock time instead of the estimated 2 h, for two reasons:
     - CatBoost's search reached deep trees: one study took 82 min of uninterrupted time;
     - **the laptop slept twice** (20:33–11:51 and 12:40–14:47).
   - The suspended jobs resumed correctly, and all 24 studies have 30/30 valid trials.
   - The `seconds` field in some study files includes the suspension, so it isn't comparable across studies.
   - From 14:47 a temporary keep-awake request (`SetThreadExecutionState`, per process) was used. No power setting was changed.
2. **Fixed settings chosen by benchmark on training-split CV** (not on validation): EBM `outer_bags = 8`, and CatBoost's native categorical handling kept.
3. **Variant comparison** was done under the "none" strategy only; the imbalance strategies were then tuned for the chosen variant. This is consistent with the pre-registered two-stage design, and it saved about 12 tuning studies.
4. **Mild optimism in thresholds and calibrators:** they use out-of-fold predictions from configurations tuned on the same folds (no nested CV). Validation scores are unaffected, because validation was never used.
5. **The validation set is small** (1,127 rows, 299 churners), so PR-AUC CIs are about ±0.055 wide. Model rankings within 0.01 aren't meaningful.
6. **Legacy test-set exposure.** The provisional legacy models were scored on this test set once, on 2026-11-08 (recorded in the plan). None of those scores informed any decision here, but the test set isn't strictly "never seen" in the project's history.
7. **The profit scenario is hypothetical:** constant s, value = MonthlyCharges × horizon, no offers or responses in the data. It isn't causal evidence.
8. **The 13 identical feature profiles across train and test** (audit §3) remain; they are different customers and are documented.

## 8. Next step (awaiting approval)

Approve the decisions in §5 and the final test protocol. Then:
1. run the one-time test evaluation;
2. stop again for review before the SHAP and LIME experiments.
