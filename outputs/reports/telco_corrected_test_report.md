# Corrected Telco Models: Final Test Evaluation (Step 5)

**Date:** 2026-11-12
**Status:** one-time final test evaluation complete. **SHAP, LIME and counterfactual work has not started.**
**Approval basis:** "Approval: Step 5 Final Test Evaluation" (2026-11-12). It approved the validation decisions and the protocol carried out below.
**Companion report:** `telco_corrected_validation_report.md` (tuning, variant, imbalance and calibration decisions).

---

## 1. Summary

- Six frozen configurations were refit on training + validation (5,634 customers) and scored **once** on the untouched test set (1,409 customers, 374 churners, 26.5%).
- **Four gradient-boosting/EBM models are statistically indistinguishable on test.** These are CatBoost, EBM, XGBoost and LightGBM: PR-AUC 0.658–0.668, ROC-AUC 0.845–0.847, Brier 0.135–0.136.
- **Logistic regression and the decision tree are significantly worse than CatBoost on test.**
  - PR-AUC: −0.036 [−0.057, −0.018] for LR and −0.045 [−0.070, −0.021] for the tree.
  - Brier: also significantly worse for both.
  - On validation, LR was tied with CatBoost (§5.2).
- **Calibration holds on test.** Mean predicted probability is 0.262–0.268 against an observed rate of 0.265, and ECE is 0.020–0.045.
- **Hypothetical retention scenario:** targeting the top 10% by predicted risk beats random targeting for every model. This holds under the default assumptions and in all 648 model × assumption combinations, on both the model-based and the label-based value. The values are scenario calculations, not causal estimates.
- **Not used for any decision.** The test results changed no configuration, threshold, calibrator or assumption. CatBoost remains the pre-specified reference model because it was best on validation. On test, EBM has a marginally higher PR-AUC point estimate (+0.0007, CI includes 0); this is not grounds to re-select.

## 2. Protocol actually followed

| Step | What was done | Evidence |
|---|---|---|
| 1. Freeze | Everything was recorded in `frozen_configuration.json` and the fitted calibrators in `frozen_calibrators.joblib` **before** the test set was loaded: variant, features, preprocessing, hyperparameters, calibration, thresholds, profit defaults and grid, seeds, bootstrap protocol, pre-specified reference model and metric list. SHA-256 hashes of both are in `frozen_configuration.sha256`. | Frozen 2026-11-12 19:37:18; scored 19:42:26 (`test/test_scoring_log.json`) |
| 2. Refit | Six configurations refit on train + val (5,634 rows), with the frozen hyperparameters and seed 42. Saved as new files in `outputs/models/telco_corrected/final/`. Each file stores the hash of the frozen configuration. | `refit` refuses to overwrite; legacy models untouched |
| 3. Thresholds and calibration | See §2.1. | Unit tests recompute both from the saved OOF predictions |
| 4. Test scoring | `run_test --stage test` checks the freeze hashes, loads the test split, scores once and writes `test_predictions.parquet`. It refuses to run if predictions already exist. All metrics are then computed from the saved predictions. | `test_scoring_log.json` |

### 2.1 Thresholds and calibration (the leakage-safe procedure used)

- **Source:** the out-of-fold predictions saved in the validation stage.
  - Produced by StratifiedKFold (5 folds, shuffled, seed 42) on the **4,507-row training split only**.
  - Each OOF prediction comes from a model that did not see that customer.
- **CatBoost Platt calibrator:**
  - fitted on CatBoost's training-only OOF probabilities and the training labels: logit coefficient 1.028, intercept 0.016;
  - frozen, then applied unchanged to the refit model's raw test probabilities;
  - never fitted on in-sample predictions.
- **Thresholds:** for every model, the threshold maximising F1 on the (calibrated) training-only OOF predictions.
  - These are exactly the thresholds used in the validation stage; the freeze step re-derives each one and asserts equality.
  - No validation or test label was used to choose a threshold.

| Model | Calibration | Frozen threshold | OOF PR-AUC (train) |
|---|---|---|---|
| Logistic regression | none | 0.3342 | 0.655 |
| Decision tree | none | 0.3548 | 0.618 |
| XGBoost | none | 0.3083 | 0.665 |
| LightGBM | none | 0.2852 | 0.661 |
| CatBoost | Platt | 0.3247 | 0.665 |
| EBM | none | 0.2951 | 0.672 |

**One consequence, documented rather than changed:**
- The calibrator and thresholds come from fold models trained on about 3,600 rows. They are applied to models refit on 5,634 rows.
- A larger training set can make a model somewhat more confident, so a small mismatch is possible.
- On test, mean predictions are within 0.003 of the observed churn rate for every model (§4), so there is no sign the mismatch matters here.
- The alternative was to recompute OOF predictions on train + val. That would have used validation labels for thresholds, which the approval excluded.

## 3. Final test results (all six models)

Test n = 1,409 (374 churners). Brackets show 95% percentile bootstrap CIs from 1,000 resamples of test customers (all 1,000 usable). The same resampled rows are used for every model, so model comparisons are paired.

### 3.1 Ranking and probability quality

| Model | ROC-AUC | PR-AUC | Brier | ECE | Mean p̂ |
|---|---|---|---|---|---|
| Logistic regression | 0.839 [0.816, 0.860] | 0.631 [0.576, 0.681] | 0.1389 [0.128, 0.149] | 0.027 | 0.268 |
| Decision tree | 0.830 [0.808, 0.852] | 0.622 [0.570, 0.672] | 0.1421 [0.131, 0.153] | 0.045 | 0.262 |
| XGBoost | 0.847 [0.825, 0.868] | 0.664 [0.611, 0.713] | 0.1350 [0.124, 0.144] | 0.028 | 0.266 |
| LightGBM | 0.846 [0.824, 0.867] | 0.658 [0.605, 0.707] | 0.1357 [0.125, 0.145] | 0.027 | 0.267 |
| **CatBoost** (reference) | 0.845 [0.823, 0.867] | 0.667 [0.615, 0.715] | 0.1351 [0.124, 0.145] | 0.020 | 0.264 |
| EBM | 0.846 [0.824, 0.868] | 0.668 [0.615, 0.716] | 0.1351 [0.124, 0.145] | 0.020 | 0.268 |

Observed churn rate: 0.265. The PR-AUC of a no-skill model equals the churn rate, 0.265.

### 3.2 Classification at the frozen thresholds, and the top-10% risk group

| Model | F1 | Precision | Recall | TP / FP / FN / TN | Recall@top10% | Precision@top10% |
|---|---|---|---|---|---|---|
| Logistic regression | 0.611 [0.569, 0.647] | 0.536 | 0.709 | 265 / 229 / 109 / 806 | 0.278 [0.250, 0.314] | 0.738 |
| Decision tree | 0.629 [0.586, 0.664] | 0.567 | 0.706 | 264 / 202 / 110 / 833 | 0.275 [0.250, 0.305] | 0.730 |
| XGBoost | 0.630 [0.590, 0.664] | 0.537 | 0.762 | 285 / 246 / 89 / 789 | 0.283 [0.260, 0.317] | 0.752 |
| LightGBM | 0.627 [0.589, 0.661] | 0.523 | 0.783 | 293 / 267 / 81 / 768 | 0.281 [0.255, 0.314] | 0.745 |
| CatBoost | 0.638 [0.597, 0.673] | 0.557 | 0.746 | 279 / 222 / 95 / 813 | 0.286 [0.262, 0.322] | 0.759 |
| EBM | 0.628 [0.590, 0.662] | 0.528 | 0.775 | 290 / 259 / 84 / 776 | 0.297 [0.268, 0.327] | 0.787 |

- **Precision and recall CIs:** in `test/test_final_metrics.csv`. They are about ±0.04 for both.
- **Top 10%:** 141 customers.
- **Recall ceiling at top 10%:** 141 / 374 = 0.377, reached only if all 141 were churners.
- **The F1 thresholds favour recall.** Every model flags 466–560 customers (33–40%) as churners. That is expected when maximising F1 at 26.5% prevalence. It is not a recommended operating point for a campaign, which is what the top-10% metrics describe.

### 3.3 Paired differences against the pre-specified reference (CatBoost)

Values are model − CatBoost, with 95% CIs. **Bold** marks a CI that excludes 0. For Brier, positive means worse.

| Model | ΔPR-AUC | ΔROC-AUC | ΔBrier | ΔF1 | ΔRecall@top10% |
|---|---|---|---|---|---|
| Logistic regression | **−0.036 [−0.057, −0.018]** | **−0.006 [−0.012, −0.001]** | **+0.0038 [0.0014, 0.0062]** | **−0.027 [−0.044, −0.010]** | −0.008 [−0.024, 0.008] |
| Decision tree | **−0.045 [−0.070, −0.021]** | **−0.015 [−0.026, −0.004]** | **+0.0070 [0.0027, 0.0119]** | −0.009 [−0.035, 0.015] | −0.011 [−0.038, 0.011] |
| XGBoost | −0.003 [−0.011, 0.004] | +0.001 [−0.001, 0.004] | −0.0001 [−0.0012, 0.0010] | −0.008 [−0.019, 0.003] | −0.003 [−0.014, 0.008] |
| LightGBM | −0.009 [−0.019, 0.001] | +0.001 [−0.003, 0.004] | +0.0007 [−0.0006, 0.0020] | −0.010 [−0.026, 0.006] | −0.005 [−0.020, 0.008] |
| EBM | +0.001 [−0.007, 0.008] | +0.001 [−0.003, 0.004] | −0.0000 [−0.0013, 0.0015] | −0.009 [−0.023, 0.005] | +0.011 [−0.008, 0.022] |

- These are 25 comparisons against one pre-specified reference, with no multiplicity correction.
- The LR and decision-tree PR-AUC and Brier differences are large relative to their CIs. Borderline ones, such as LR ΔROC-AUC, should be read with that in mind.
- The CIs reflect test-set sampling variation only. They do not include variation from refitting with other seeds or splits.

### 3.4 Calibration curves and confusion matrices

- **Calibration curves:** `outputs/figures/telco_corrected/telco_test_calibration_curves.png`, with the table in `test/test_calibration_curves.csv`. Curves follow the diagonal for all models. The highest bins hold 3–38 customers, so their deviations are noise.
  - The decision tree's step shape gives the largest ECE (0.045).
- **Confusion matrices:** `telco_test_confusion_matrices.png`.

### 3.5 Training and prediction time

| Model | Refit on train + val (s, median of 3) | Predict (ms per 1,000 customers, median of 3) |
|---|---|---|
| Logistic regression | 1.02 | 49 |
| Decision tree | 0.61 | 44 |
| XGBoost | 4.04 | 150 |
| LightGBM | 0.55 | 54 |
| CatBoost | 74.9 | 56 |
| EBM | 4.01 | 70 |

- All models ran single-threaded.
- These times are **noisier** than the quiet-machine timing in the validation report, where LR took 0.15 s and CatBoost 41 s on 4,507 rows. Individual repeats varied by up to 2× (e.g. LR 0.50–1.07 s), so other processes were evidently active.
- Use the validation-report timings for relative cost. The ordering is the same: CatBoost is 1–2 orders of magnitude slower to train than the others.
- Prediction time includes the encoding pipeline and is negligible for all models.

## 4. Hypothetical retention scenario (not causal)

These are the frozen defaults, unchanged from validation:
- offer cost c = 20;
- success rate s = 0.15;
- value V = MonthlyCharges × 12;
- target the top 10% (k = 141).

Two quantities are reported:
- **Model-based EV** = Σ(p̂·s·V − c), which uses each model's own calibrated probabilities.
- **Label-based value** = s·Σ(y·V) − c·k, which uses observed churn.

Neither is evidence that an offer would retain anyone.

| Model | EV top 10% | EV random 10% (expectation) | Label value top 10% | Label value random (expectation) |
|---|---|---|---|---|
| Logistic regression | 12,512 [11,927, 13,075] | 2,229 | 12,856 [11,317, 14,555] | 2,082 |
| Decision tree | 13,843 [12,646, 14,664] | 2,101 | 12,108 [10,290, 13,694] | 2,082 |
| XGBoost | 12,357 [11,605, 12,968] | 2,155 | 12,356 [10,784, 14,039] | 2,082 |
| LightGBM | 11,687 [11,044, 12,220] | 2,104 | 12,302 [10,687, 13,854] | 2,082 |
| CatBoost | 12,593 [11,825, 13,235] | 2,146 | 12,541 [10,911, 14,225] | 2,082 |
| EBM | 12,545 [11,842, 13,136] | 2,193 | 13,095 [11,149, 14,499] | 2,082 |

- **Model choice barely matters for value.** Every model's label-based CI overlaps every other's.
- **The validation caveat repeats on test.** The decision tree has the highest *model-based* EV but the lowest *label-based* value. Model-based EV rewards confident probabilities and is not a measure of model quality.
- **Sensitivity grid** (`test/test_profit_sensitivity.csv`): 648 rows, 6 models × 108 assumption combinations, descriptive only. Nothing was selected from it.
  - Top-10% targeting beats random in all 648 rows, on both quantities.
  - The campaign itself has negative value in 76 rows (model-based) and 74 rows (label-based). These are combinations of low success rates (0.05) with high offer cost (50) or short horizons (6 months).

## 5. Additional analyses

### 5.1 Returning vs previously unseen customers: not applicable to Telco

The approval asked for results split into "returning customers previously present in training cohorts" and "the 7,333 previously unseen test customers, subject to confirming this count".

**This split does not exist for the Telco data:**
- **Telco is a single snapshot** with one row per customer and no cohorts or time dimension.
- **No test customer appears in training or validation.** The overlap of customerIDs between test and train + val is **0**, checked in code and in a unit test. All 1,409 test customers are "previously unseen", and the "returning" group is empty.
- **The 7,333 count is a KKBox figure.** It comes from `kkbox_feature_report.md` §8: test-cohort users absent from every Aug–Dec 2016 refit cohort. It therefore cannot be confirmed or applied here.
  - The returning vs new split stays planned for the KKBox final test evaluation, where users recur across monthly cohorts.
  - The 7,333 will be re-confirmed from the data at that point, not assumed.

No alternative Telco subgroup was substituted (for example, low vs high tenure). Choosing a subgroup after seeing test results would be a post-hoc analysis. If one is wanted, it should be specified first and reported as exploratory.

### 5.2 Validation vs test (descriptive shift check)

| Model | PR-AUC val → test | ROC-AUC val → test | Brier val → test |
|---|---|---|---|
| Logistic regression | 0.666 → 0.631 (−0.036) | 0.848 → 0.839 | 0.134 → 0.139 |
| Decision tree | 0.636 → 0.622 (−0.014) | 0.830 → 0.830 | 0.141 → 0.142 |
| XGBoost | 0.672 → 0.664 (−0.008) | 0.852 → 0.847 | 0.132 → 0.135 |
| LightGBM | 0.666 → 0.658 (−0.008) | 0.850 → 0.846 | 0.134 → 0.136 |
| CatBoost | 0.675 → 0.667 (−0.008) | 0.851 → 0.845 | 0.132 → 0.135 |
| EBM | 0.671 → 0.668 (−0.003) | 0.850 → 0.846 | 0.133 → 0.135 |

Note that the validation numbers come from models trained on 4,507 rows, and the test numbers from refits on 5,634.
- **Small, uniform drops** for the five non-LR models are as expected, because tuning and selection on validation make validation estimates slightly optimistic.
- **LR's drop is the largest (−0.036).** It turns a validation tie with CatBoost into a significant test deficit.
  - The validation CI for LR was [0.609, 0.723] (n = 1,127), wide enough to contain both values. The best reading is sampling variation on the validation set plus a genuine small gap between LR and the boosted/EBM models, rather than a pipeline fault.
  - The LR configuration (strong regularisation, C = 0.025) was tuned on CV PR-AUC on the training split. It was not modified after this result.

## 6. Previous test-set exposure (disclosure)

- **This is the second time this test set has been scored in the project.**
- **First time, 2026-11-08.** The **provisional legacy models** (`outputs/*_telco.joblib`, metrics in `outputs/telco_model_metrics.csv`) were scored on the same 1,409 customers. Those models were:
  - untuned;
  - inconsistently class-weighted;
  - evaluated at a 0.5 threshold;
  - reported with a profit figure (3,525 for every model) that came from a known bug.
- **The earlier scores informed nothing in Step 5.**
  - All Step-5 choices used only the training split (tuning, OOF calibration, thresholds) and the validation split (variant, imbalance, calibration and model selection, under rules written before any result).
  - The test split was loaded by Step-5 code only once, after the freeze.
- **Those provisional numbers remain superseded and should not be reported as results.** For transparency only, they relate to this evaluation as follows (same test customers; a different and flawed protocol, so this is not a pre-registered comparison):
  - **Brier improved** for the models the legacy run had class-weighted: LR 0.169 → 0.139, decision tree 0.169 → 0.142, LightGBM 0.161 → 0.136. This is consistent with the validation finding that weighting inflates predicted probabilities.
  - **PR-AUC is essentially unchanged.** The legacy range was 0.618–0.664; the corrected range is 0.622–0.668.
  - The corrected pipeline's contribution is valid probabilities, leakage-safe thresholds and a correct value calculation, not higher ranking accuracy.

## 7. Unexpected findings and limitations

1. **Logistic regression is significantly worse than CatBoost on test but was tied on validation** (§5.2). This matters for the explainability phases: the interpretable linear baseline is somewhat weaker than the boosted models on this test set. EBM, also glass-box, is not.
2. **The decision tree has the highest model-based EV but the lowest label-based value** (as on validation). Model-based EV must always be reported alongside the label-based value.
3. **The test set is small.** With 374 churners, PR-AUC CIs are about ±0.05. The four leading models cannot be ranked against each other.
4. **Calibrator and threshold transfer:** these were fitted on about 3,600-row fold models and applied to 5,634-row refits (§2.1). There was no observed miscalibration on test.
5. **CIs reflect test sampling only.** Seed and refit variability are not included; one seed (42) was used throughout, as pre-specified.
6. **Timing is approximate** (§3.5).
7. **Retention values are hypothetical.** No offers or responses are observed in the data. Values depend entirely on assumed s, c and V, and "retention" is not causal.
8. **The test set has prior exposure** (§6).
9. **The subgroup analysis is not applicable to Telco** (§5.1).

## 8. Files

**Code**
- `src/telco_corrected/run_test.py`: stages freeze, refit, test, report.
- `src/telco_corrected/figures_test.py`
- `tests/test_telco_final_test.py`: 7 tests.

**Frozen configuration** (in `outputs/metrics/telco_corrected/`)
- `frozen_configuration.json`
- `frozen_calibrators.joblib`
- `frozen_configuration.sha256`

**Results** (in `outputs/metrics/telco_corrected/test/`)
- `test_predictions.parquet`: raw and calibrated probabilities.
- `test_final_metrics.csv`: all metrics, CIs and confusion counts.
- `test_paired_vs_reference.csv`
- `validation_vs_test.csv`
- `test_profit_sensitivity.csv`
- `test_calibration_curves.csv`
- `refit_timing.csv`
- `test_predict_timing.csv`
- `test_scoring_log.json`

**Models:** `outputs/models/telco_corrected/final/*__trainval.joblib` (6 new files).

**Figures** (in `outputs/figures/telco_corrected/`)
- `telco_test_metrics.png`
- `telco_test_paired_vs_catboost.png`
- `telco_test_calibration_curves.png`
- `telco_test_confusion_matrices.png`
- `telco_test_expected_value.png`

**Commands**
```bash
python -m src.telco_corrected.run_test --stage freeze   # refuses if already frozen
python -m src.telco_corrected.run_test --stage refit    # refuses to overwrite
python -m src.telco_corrected.run_test --stage test     # one-time; refuses if predictions exist
python -m src.telco_corrected.run_test --stage report   # re-runnable, reads saved predictions
python -m src.telco_corrected.figures_test
```

## 9. Preservation and checks

- **Tests:** **114/114 pass** (107 existing + 7 new).
- **Protected files untouched:**
  - legacy models `outputs/*_telco.joblib` and `outputs/telco_model_metrics.csv` (last modified 2026-11-08);
  - `data/processed/telco_{train,test}.csv` (still equal to the reproduced split, asserted on every load);
  - the KKBox tables and samples;
  - the **79** part files in `kkbox_user_logs_parts/`.
- **No data file was modified** during this stage. The MD5 checks of the KKBox sample files pass.
- **Git:** the 82 staged files are unchanged and there are no commits. Everything is local.
- **No further modelling decisions** were made from test results.

## 10. Proposed next step (awaiting approval)

Phase 4 explainability on the frozen Telco models (SHAP, LIME, permutation importance, EBM shapes). The methods follow the approved plan:
- explanations computed on the test set;
- training-distribution background and masking data;
- random-feature controls;
- the stability, agreement and faithfulness metrics.

**One decision is needed first: which models to explain.** The suggestion is all six, to keep the comparison complete, with CatBoost (reference), EBM (glass-box, tied for best) and LR (linear baseline) as the primary three. **Not started; waiting for approval.**
