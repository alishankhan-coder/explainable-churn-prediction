# KKBox Churn Modelling: Tuning, Validation, Final Test and Sensitivity Analyses

**Date:** 2026-11-17
**Status:** modelling complete. February 2017 was scored **once**, with frozen pipelines. **No SHAP/LIME, explanation-quality or counterfactual work on KKBox has started.**
**Approval basis:** "EXECUTION TASK: COMPLETE KKBOX MODELLING END-TO-END" (approved labels and feature tables; fixed design).
**Companion reports:** `kkbox_target_report.md` (labels), `kkbox_feature_report.md` (49/53 features, leakage tests).

---

## 1. Summary

**Models and selection**
- Six model families were tuned by grouped 3-fold CV on Aug–Oct 2016: LR, decision tree, XGBoost, LightGBM, CatBoost and EBM. All **95/95 trials completed with no failures**.
- **CatBoost is the reference model.** It had the highest December 2016 validation PR-AUC, 0.616 [0.604, 0.627].
  - XGBoost and LightGBM are statistically tied with it on December (paired bootstrap CI of the difference includes 0).
  - LR, EBM and the decision tree are significantly lower.

**February 2017 test** (85,663 users, 3.50% churn; scored once, after freezing)
- **CatBoost:** PR-AUC **0.448 [0.430, 0.467]**, ROC-AUC 0.861, recall in the top 10% **0.693**, Brier 0.0247.
- **The three boosted models lead.** CatBoost is significantly ahead of every other model, but its margin over LightGBM and XGBoost is small (0.004–0.005 PR-AUC). LR, EBM and the tree trail by 0.035–0.056.
- **Unseen users:** the 7,333 users absent from Aug–Dec have a much higher churn rate (14.4%) and are easier to rank (PR-AUC 0.682).
- **Seen users:** the 78,330 users in the development data are harder to rank (PR-AUC 0.301 at 2.5% churn).

**Calibration and thresholds**
- **No Platt scaling was adopted.** Under the pre-registered rule, the OOF predictions were already well calibrated (ECE ≤ 0.002), and no model's Brier improved by ≥ 1%.
- **Thresholds:** F1-optimal thresholds from OOF, 0.27–0.30.
- **February:** calibration holds (mean prediction 3.1–3.5% vs 3.5% observed; slope 0.87–1.06).

**December was atypical**
- ROC-AUC fell from about 0.93 (CV) to 0.75–0.79 in December, and December was under-predicted (5.7% vs 7.6%).
- The diagnostic traced this to a **one-month churn spike among active auto-renew subscribers using payment method 41**: 0.6–1.0% in other months vs 3.6% in December, back to 1.0% in February (§6).
- These churners resemble loyal users on every feature, so the models score them as near-zero risk.

**Sensitivity analyses** (all supplementary; none changed the primary configuration)
- **A (53 features):** gains of at most 0.003 PR-AUC (§8.1).
- **B (log1p trend):** identical predictions for the tree models and EBM; negligible change for LR (§8.2).
- **C (original-only labels):** same model ranking and the same reference model on December (§8.3).
- **D (official labels):** the official February labels agree with the reconstructed ones for 98.8% of users. Official churn is higher (4.7%), and CatBoost's PR-AUC against official labels is 0.410.
- **E (imbalance):** **class weighting and SMOTE both hurt.** Results were worse or tied on PR-AUC and Brier in every case. SMOTE with LightGBM cost −0.061 February PR-AUC. Threshold tuning on OOF predictions remains the primary method.

**Hypothetical value** (assumption-driven, not causal)
- Targeting the top 10% by risk beats random targeting of the same size in every scenario.
- **Net value is positive only when offers are cheap and effective.** With an offer cost of 10% of median customer value and 10% success, the campaign loses money: −0.96 M NTD for CatBoost in February, though 0.33 M less than random targeting.

## 2. Design actually followed

| Element | Implementation |
|---|---|
| Data | 10% MD5 user sample, approved labels and features (input SHA-256 recorded in `run_logs/kkbox_model_input_sha256.txt`; 7/7 verified before the test) |
| Cohorts | **Tuning:** Aug, Sep, Oct 2016 (241,284 rows, 4.26% churn). **Refit only:** Nov 2016 (87,027, 8.71%). **Validation:** Dec 2016 (85,784, 7.60%). **Gap:** Jan 2017 (not used). **Test:** Feb 2017 (85,663, 3.50%) |
| Features | 49 primary features (§2 of `kkbox_feature_report.md`); 53 in sensitivity A. `listening_trend` raw (log1p in B) |
| CV | `StratifiedGroupKFold(3, shuffle, seed 42)` with groups = `msno` on Aug–Oct. A user's several cohort rows stay in one fold. **This is grouped CV, not rolling temporal validation**: folds mix months, so CV does not test for drift (December and February do) |
| Objective | Mean fold PR-AUC; Optuna TPE (seed 42), SQLite checkpointing; every trial's OOF vector saved |
| Budgets (all met) | LR 15, DT 15, XGB 20, LGBM 20, CatBoost 15, EBM 10 |
| Early stopping | **Boosted models:** grouped 10% inner hold-out of the training fold (max 2,000/2,000/1,500 rounds, patience 50, log-loss). Validation and final fits use the rounded mean best iteration of the 3 OOF folds. **EBM:** its own internal (row-level) early stopping, 8 outer bags |
| Imbalance (primary) | None. Threshold chosen on OOF predictions (§4); weighting and SMOTE compared in E |
| Calibration | Platt cross-fitted on OOF over the 3 folds; adopted only if OOF Brier improves ≥ 1% relative AND ECE improves |
| Threshold | F1-maximising on the (calibrated) OOF predictions |
| Reference model | Highest December PR-AUC; ties by paired bootstrap (1,000 shared user draws) |
| Final models | Refit on Aug–Dec 2016 (414,095 rows) with frozen hyperparameters, iteration counts, calibrators and thresholds; hashed (13 artefacts) before February was loaded |
| Not used | December and February were never used for thresholds, calibration or hyperparameters. February informed no decision |

**Preprocessing** (fitted on training rows only):
- **LR:** median imputation with missing indicators, one-hot encoding, scaling.
- **DT:** median imputation with missing indicators, one-hot encoding.
- **XGB/LGBM:** one-hot encoding, NaN kept.
- **CatBoost/EBM:** native categoricals.

## 3. Tuning results

| Model | Trials (failed) | Best trial | CV PR-AUC (best) | Folds | Median trial | Tuning time | Fixed iterations |
|---|---|---|---|---|---|---|---|
| LR | 15 (0) | 10 | 0.6084 | 0.615 / 0.602 / 0.608 | 0.6082 | 0.10 h | — |
| Decision tree | 15 (0) | 11 | 0.6034 | 0.618 / 0.597 / 0.596 | 0.5544 | 0.07 h | — |
| XGBoost | 20 (0) | 15 | 0.6415 | 0.650 / 0.632 / 0.642 | 0.6403 | 0.50 h | 756 |
| LightGBM | 20 (0) | 16 | **0.6426** | 0.651 / 0.634 / 0.643 | 0.6402 | 0.17 h | 625 |
| CatBoost | 15 (0) | 1 | 0.6425 | 0.650 / 0.634 / 0.644 | 0.6409 | 0.94 h | 612 |
| EBM | 10 (0) | 6 | 0.6346 | 0.642 / 0.629 / 0.632 | 0.6303 | 1.99 h | (internal) |

**Best hyperparameters** (`studies/<model>_best.json`):

| Model | Parameters |
|---|---|
| LR | C = 66.37 (effectively weak regularisation) |
| Decision tree | max_depth 8, min_samples_leaf 72, criterion entropy, ccp_alpha 1.4e-7 |
| XGBoost | max_depth 4, learning_rate 0.0171, subsample 0.871, colsample_bytree 0.532, min_child_weight 1.11, reg_lambda 0.485 |
| LightGBM | num_leaves 29, learning_rate 0.0117, min_child_samples 151, subsample 0.802, colsample_bytree 0.571, reg_lambda 0.161 |
| CatBoost | depth 6, learning_rate 0.0305, l2_leaf_reg 1.43 |
| EBM | learning_rate 0.00554, interactions 10, max_leaves 2, min_samples_leaf 24, max_bins 256 |

**Observations:**
- The search surface is flat for the boosted models: median trial within 0.002 of the best. Larger budgets are unlikely to change the ranking.
- The decision tree is the only model sensitive to its hyperparameters (worst trial 0.34).
- The tuning ran as one continuous process with no resume, so the TPE proposal sequence is as for an uninterrupted run.

## 4. Calibration and thresholds (OOF, Aug–Oct)

| Model | OOF Brier: none → Platt (cross-fitted) | Relative change | ECE: none → Platt | Decision | F1 threshold | OOF F1 | OOF PR-AUC (pooled) |
|---|---|---|---|---|---|---|---|
| LR | 0.02472 → 0.02472 | +0.02% | 0.0013 → 0.0014 | none | 0.303 | 0.570 | 0.608 |
| Decision tree | 0.02428 → 0.02426 | −0.07% | 0.0022 → 0.0021 | none | 0.266 | 0.571 | 0.612 |
| XGBoost | 0.02339 → 0.02339 | +0.01% | 0.0008 → 0.0007 | none | 0.282 | 0.586 | 0.641 |
| LightGBM | 0.02336 → 0.02336 | +0.01% | 0.0009 → 0.0007 | none | 0.294 | 0.587 | 0.642 |
| CatBoost | 0.02335 → 0.02335 | +0.01% | 0.0008 → 0.0007 | none | 0.275 | 0.586 | 0.642 |
| EBM | 0.02368 → 0.02368 | +0.01% | 0.0006 → 0.0009 | none | 0.297 | 0.580 | 0.634 |

- **No model met the ≥ 1% Brier criterion.** Every model is already calibrated in-sample on OOF: calibration-in-the-large ≈ 0, slopes 0.93–1.02. This is expected with no reweighting or resampling.
- **The thresholds are frozen** and were not re-optimised on December or February. They come from cohorts with 4.3% churn, so they are not F1-optimal under a different base rate (§5, §7).

## 5. December 2016 validation (models fitted on Aug–Oct)

85,784 users, 6,523 churners (7.60%). 95% CIs: 1,000 user-level bootstrap draws, shared across models.

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall top 10% | Brier | ECE | Mean pred. | ΔPR-AUC vs CatBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0.612 [0.600, 0.623] | **0.791** | 0.609 | 0.739 | 0.517 | 0.617 | 0.0415 | 0.021 | 0.057 | −0.003 (sig.) |
| Decision tree | 0.595 [0.583, 0.606] | 0.752 | 0.600 | 0.702 | 0.523 | 0.614 | 0.0419 | 0.022 | 0.056 | −0.021 (sig.) |
| XGBoost | 0.615 [0.603, 0.626] | 0.748 | 0.615 | 0.738 | 0.527 | 0.620 | 0.0407 | 0.021 | 0.057 | −0.001 (tied) |
| LightGBM | 0.614 [0.602, 0.626] | 0.748 | **0.616** | 0.751 | 0.521 | **0.621** | 0.0407 | 0.021 | 0.057 | −0.001 (tied) |
| **CatBoost** | **0.616 [0.604, 0.627]** | 0.751 | 0.615 | 0.739 | 0.527 | 0.620 | **0.0406** | 0.021 | 0.057 | reference |
| EBM | 0.612 [0.600, 0.623] | 0.763 | 0.612 | 0.747 | 0.519 | 0.620 | 0.0413 | 0.021 | 0.056 | −0.004 (sig.) |

**Confusion counts** (CatBoost at 0.275): TP 3,437 · FP 1,216 · FN 3,086 · TN 78,045. Other models: `metrics_december.csv`.

### 5.1 CV vs December

| Model | CV PR-AUC | December PR-AUC | CV ROC-AUC | December ROC-AUC | CV Brier | December Brier | PR-AUC lift over base rate: CV → December |
|---|---|---|---|---|---|---|---|
| LR | 0.608 | 0.612 | 0.921 | 0.791 | 0.0247 | 0.0415 | 14.3 → 8.1 |
| Decision tree | 0.603 | 0.595 | 0.921 | 0.752 | 0.0243 | 0.0419 | 14.4 → 7.8 |
| XGBoost | 0.642 | 0.615 | 0.931 | 0.748 | 0.0234 | 0.0407 | 15.1 → 8.1 |
| LightGBM | 0.643 | 0.614 | 0.931 | 0.748 | 0.0234 | 0.0407 | 15.1 → 8.1 |
| CatBoost | 0.643 | 0.615 | 0.930 | 0.751 | 0.0234 | 0.0406 | 15.1 → 8.1 |
| EBM | 0.635 | 0.612 | 0.928 | 0.763 | 0.0237 | 0.0413 | 14.9 → 8.0 |

**How to read this:**
- **PR-AUC is not comparable across these sets.** Its floor is the base rate: 4.3% in CV, 7.6% in December, 3.5% in February. December's PR-AUC looks similar to CV only because December has nearly twice the churn rate.
- **Ranking quality fell sharply in December.** Lift over the base rate halved (about 15 → 8), and ROC-AUC fell from about 0.93 to 0.75–0.79.
- **December was under-predicted.** Mean prediction was 5.6–5.7% against 7.6% observed, with calibration slopes of 0.49–0.65.
- §6 explains why. LR degrades least on ROC-AUC (0.791), probably because its smoother scores rank the anomalous auto-renew churners less extremely low. This is not tested further.

## 6. Why December differs: a payment-channel-specific churn spike (descriptive diagnostic)

`src/kkbox_model/diagnostics.py` → `outputs/metrics/kkbox/diagnostics/`. This is descriptive only. The February rows were added after the single test run and fed back into nothing.

**Segment definition:** "active auto-renew" means the last transaction was auto-renew and not a cancellation (about 87% of every cohort).

| Cohort | Active auto-renew churn | Payment method 41 (auto-renew) | Other auto-renew methods | All other users' churn | Share of churners from auto-renew |
|---|---|---|---|---|---|
| Aug 2016 | 1.29% | 0.98% | 2.07% | 21.2% | 31% |
| Sep 2016 | 1.13% | 0.80% | 1.97% | 36.1% | 17% |
| Oct 2016 | 1.08% | 0.73% | 1.95% | 20.0% | 30% |
| Nov 2016 | 1.05% | 0.63% | 2.10% | 48.2% | 10% |
| **Dec 2016** | **3.22%** | **3.64%** | 2.14% | 36.0% | **37%** |
| Feb 2017 | 1.35% | 1.00% | 2.22% | 22.7% | 35% |

(Method-41 and other-method rates pool users by channel: `auto_renew_churn_by_payment_method.csv`; figure `kkbox_december_shift.png`.)

- **The spike is confined to one channel.** In December, churn among auto-renew users of payment method 41 (the largest auto-renew channel) rose about fivefold. All other auto-renew channels were flat. It returned to its usual level in February.
- **These churners look like loyal users:** long tenure, about 10 renewals a year, 100% auto-renew, no discounts, no cancellations.
- **Consequence:**
  - The reference model's ROC-AUC within the auto-renew segment in December is **0.37**, below chance.
  - Among all other users it is 0.91, comparable to February.
  - About 2,060 of 6,523 December churners received a CatBoost score below 0.02.
- **Interpretation:** the features cannot anticipate this. Possible causes include a channel-level payment failure, a billing or partner change, or a data artefact in that channel's transactions. The data cannot distinguish them, and **no causal explanation is claimed**.
- **The models were deliberately not adapted to this.** December informed only the reference-model choice, which is decided among models that all share the problem. The final models include December's labels in their Aug–Dec refit.

## 7. February 2017 test (scored once)

**Process:**
- Final pipelines were refit on Aug–Dec 2016 and hashed before scoring (`final_artifacts_sha256.txt`, 13 artefacts: 6 models, 6 calibrators, frozen config).
- Inputs (7/7) and frozen artefacts (13/13) were verified immediately before scoring (`test/test_run.json`, scored 2026-11-16 21:51).
- `run test` refuses to run again once predictions exist. Nothing in the configuration was changed after scoring.

**Disclosure:** the February churn rate (3.50%) was reported descriptively in `kkbox_feature_report.md` (§3) before modelling. It informed no modelling, threshold, calibration or selection decision.

### 7.1 All users (85,663; 3,001 churners, 3.50%)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall top 10% | Brier | ECE | Mean pred. | Cal. slope |
|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0.407 [0.388, 0.427] | 0.857 | 0.438 | 0.528 | 0.374 | 0.684 | 0.0256 | 0.004 | 0.035 | 1.06 |
| Decision tree | 0.391 [0.374, 0.410] | 0.853 | 0.442 | 0.473 | 0.416 | 0.678 | 0.0260 | 0.006 | 0.032 | 0.87 |
| XGBoost | 0.443 [0.424, 0.461] | 0.858 | 0.462 | 0.514 | 0.419 | 0.689 | 0.0248 | 0.003 | 0.032 | 0.96 |
| LightGBM | 0.444 [0.426, 0.463] | 0.860 | 0.457 | 0.526 | 0.405 | 0.692 | 0.0248 | 0.003 | 0.032 | 0.96 |
| **CatBoost** | **0.448 [0.430, 0.467]** | **0.861** | **0.467** | 0.518 | **0.426** | **0.693** | **0.0247** | 0.004 | 0.031 | 0.96 |
| EBM | 0.413 [0.394, 0.432] | 0.859 | 0.443 | 0.513 | 0.390 | 0.666 | 0.0256 | 0.004 | 0.032 | 0.89 |

**Paired differences against CatBoost** (model − CatBoost, 95% CI):

| Model | ΔPR-AUC | ΔROC-AUC | ΔRecall top 10% | ΔBrier |
|---|---|---|---|---|
| LR | −0.041 [−0.050, −0.032] | −0.005 [−0.010, 0.001] (tied) | −0.011 [−0.017, −0.004] | +0.0008 [0.0007, 0.0010] |
| Decision tree | −0.056 [−0.063, −0.049] | −0.009 [−0.011, −0.007] | −0.018 [−0.026, −0.011] | +0.0012 |
| XGBoost | −0.005 [−0.008, −0.002] | −0.003 [−0.005, −0.001] | −0.005 [−0.011, −0.000] | +0.0001 |
| LightGBM | −0.004 [−0.007, −0.001] | −0.002 [−0.003, 0.000] (tied) | −0.002 [−0.007, 0.002] (tied) | +0.0001 |
| EBM | −0.035 [−0.042, −0.028] | −0.003 [−0.005, −0.000] | −0.028 [−0.036, −0.020] | +0.0008 |

**CatBoost confusion counts** at 0.275: TP 1,277 · FP 1,187 · FN 1,724 · TN 81,475. Its top 10% (8,567 users) contains 69% of all February churners, with precision 24%.

**On February, versus December:**
- **Ranking is better.** ROC-AUC is 0.85–0.86 and PR-AUC lift is 12.8× for CatBoost, against 8.1× in December.
- **Calibration is good.** This is consistent with the December anomaly being transient.
- **Recall at the threshold is lower** (0.37–0.43) because February's churn rate is less than half of December's.

### 7.2 Seen vs unseen users

"Seen" means present in any Aug–Dec 2016 development cohort.

| Model | Seen PR-AUC (78,330; 2.48%) | Seen ROC-AUC | Seen recall top 10% | Unseen PR-AUC (7,333; 14.39%) | Unseen ROC-AUC | Unseen F1 | Unseen recall |
|---|---|---|---|---|---|---|---|
| LR | 0.270 | 0.804 | 0.577 | 0.633 | 0.912 | 0.605 | 0.691 |
| Decision tree | 0.254 | 0.798 | 0.588 | 0.608 | 0.898 | 0.605 | 0.694 |
| XGBoost | 0.296 | 0.804 | 0.588 | 0.677 | 0.918 | 0.614 | 0.714 |
| LightGBM | 0.296 | 0.807 | 0.594 | 0.679 | 0.919 | 0.618 | 0.700 |
| **CatBoost** | **0.301** | 0.807 | 0.587 | **0.682** | **0.921** | **0.621** | **0.722** |
| EBM | 0.280 | **0.810** | 0.576 | 0.627 | 0.900 | 0.601 | 0.692 |

- **Seen users** are long-standing subscribers, mostly on auto-renew. They form the hard part of the problem (PR-AUC 0.25–0.30 at a 2.5% base rate).
- **Unseen users** churn far more (35% of February churners come from 9% of users) and are easier to rank. Many are new, trial or short-plan subscribers whose transaction features are strongly predictive.
- **The headline February metric is a mix of two very different groups.** Unseen recall uses the global threshold, which is well below the F1-optimal threshold for a 14% group.
- **CI overlap:**
  - Unseen: XGBoost and LightGBM tie with CatBoost; LR, the tree and EBM are significantly lower.
  - Seen: all others are significantly below CatBoost, but the margins over XGBoost and LightGBM are 0.004–0.005.

## 8. Sensitivity analyses (supplementary)

**Method, identical to the primary pipeline except for the varied element:**
- **Hyperparameters:** the primary tuned values are reused (no re-tuning).
- **OOF stage:** grouped-CV OOF on Aug–Oct, with early-stopping iterations re-derived; the same calibration rule and an OOF threshold.
- **December:** fit on Aug–Oct, score December.
- **February:** refit on Aug–Dec and score once more. These are separate supplementary pipelines; **the frozen primary February results are unchanged**.

Paired bootstrap differences (variant − primary) use the same users and labels: `sensitivity/<variant>/paired_vs_primary.csv`, `tables/sensitivity_summary.csv` and `figures/kkbox_model/kkbox_sensitivity.png`.

All variants ran to completion (`run_logs/kkbox_sensitivity.log`, exit 0). None failed.

### 8.1 A: 53 features (adds the four member features)

| Model | ΔPR-AUC December [95% CI] | ΔPR-AUC February [95% CI] | February PR-AUC (A) |
|---|---|---|---|
| LR | +0.0008 [−0.0001, +0.0017] | +0.0015 [−0.0013, +0.0041] | 0.408 |
| Decision tree | +0.0017 [−0.0005, +0.0043] | **+0.0032 [+0.0008, +0.0057]** | 0.394 |
| XGBoost | +0.0013 [−0.0002, +0.0028] | +0.0011 [−0.0004, +0.0025] | 0.444 |
| LightGBM | **+0.0014 [+0.0002, +0.0030]** | −0.0003 [−0.0017, +0.0011] | 0.443 |
| CatBoost | **+0.0025 [+0.0016, +0.0036]** | −0.0004 [−0.0021, +0.0013] | 0.447 |
| EBM | **+0.0010 [+0.0000, +0.0020]** | −0.0006 [−0.0031, +0.0019] | 0.412 |

- The member features (city, registration channel, registration tenure, has_member_record) add at most about 0.003 PR-AUC.
- Small gains in December do not carry over to February, except for the decision tree.
- **Brier differences are all |Δ| ≤ 0.0002.** The model ranking is unchanged. This supports keeping the smaller 49-feature set as primary.

### 8.2 B: log1p(listening_trend) instead of raw

- **No change for five of six models.** Decision tree, XGBoost, LightGBM and EBM produce **identical** predictions (Δ = 0 exactly), and CatBoost is effectively unchanged (≤ 0.0002). These models split on value order or quantile bins, and a monotone transform does not change the ordering.
- **Logistic regression is the only model affected:** December Δ −0.0001 (tied), February **+0.0014 [+0.0006, +0.0025]**. The gain is negligible.
- **The F1 threshold is fragile even when ranking is not.** For CatBoost, the threshold re-derived from an almost identical OOF vector moved from 0.275 to 0.315. The F1 surface is flat near its maximum, so the exact threshold is not robust.

### 8.3 C: original-only labels (Aug–Dec; December only)

**Design:**
- Labels were rebuilt from the original transactions table only (no v2 transactions), for all of Aug–Dec, and the full pipeline was rerun (OOF, calibration, threshold, Aug–Oct fit → December).
- Combined-source labels were never mixed with original-only ones.
- February cannot be evaluated: it is not eligible under the original-only (v1) source.

**Labels:** the December labels differ for 301 of 85,784 users. Churn is 7.95% under original-only labels vs 7.60% under the primary labels.

| Model | CV PR-AUC (C / primary) | December PR-AUC (C / primary) | December ROC-AUC (C / primary) | December Brier (C / primary) | Recall top 10% (C) |
|---|---|---|---|---|---|
| LR | 0.607 / 0.608 | 0.614 / 0.612 | 0.792 / 0.791 | 0.0436 / 0.0415 | 0.615 |
| Decision tree | 0.603 / 0.603 | 0.600 / 0.595 | 0.758 / 0.752 | 0.0437 / 0.0419 | 0.614 |
| XGBoost | 0.639 / 0.642 | 0.618 / 0.615 | 0.756 / 0.748 | 0.0428 / 0.0407 | 0.619 |
| LightGBM | 0.638 / 0.643 | 0.617 / 0.614 | 0.755 / 0.748 | 0.0429 / 0.0407 | 0.620 |
| **CatBoost** | 0.639 / 0.643 | **0.618** / 0.616 | 0.760 / 0.751 | **0.0428** / 0.0406 | 0.619 |
| EBM | 0.633 / 0.635 | 0.615 / 0.612 | 0.768 / 0.763 | 0.0434 / 0.0413 | 0.618 |

- **The metrics are not paired:** the labels differ, so these are separate evaluations rather than paired differences.
- The higher December PR-AUC partly reflects the higher base rate; lift is slightly *lower* (CatBoost 7.8× vs 8.1×).
- **The model ranking and the reference model (CatBoost) are unchanged**, as is every conclusion of §5–§6. The December anomaly is present under both label versions.

### 8.4 D: official `train.csv` labels (secondary benchmark for February)

- **Overlap and agreement:** 85,656 of the 85,663 February users (99.99%) appear in the official file. Labels agree for **98.77%** of them.
- **Disagreements:**
  - 1,038 users are official = churn but reconstructed = retained.
  - 14 are the reverse.
  - Official churn on the overlap is 4.70%, against 3.50% reconstructed.

**The frozen February predictions, scored against both label sets:**

| Model | PR-AUC (reconstructed / official) | ROC-AUC (reconstructed / official) | Recall top 10% (reconstructed / official) | Brier (reconstructed / official) |
|---|---|---|---|---|
| LR | 0.407 / 0.386 | 0.857 / 0.829 | 0.684 / 0.609 | 0.0256 / 0.0355 |
| Decision tree | 0.391 / 0.366 | 0.853 / 0.811 | 0.678 / 0.601 | 0.0260 / 0.0361 |
| XGBoost | 0.443 / 0.405 | 0.858 / 0.816 | 0.689 / 0.602 | 0.0248 / 0.0351 |
| LightGBM | 0.444 / 0.406 | 0.860 / 0.816 | 0.692 / 0.605 | 0.0248 / 0.0350 |
| **CatBoost** | **0.448 / 0.410** | **0.861 / 0.817** | **0.694 / 0.611** | **0.0247 / 0.0350** |
| EBM | 0.413 / 0.382 | 0.859 / 0.817 | 0.666 / 0.581 | 0.0256 / 0.0357 |

- **The official target is a different definition** (the competition's own rule, with more churners). The models were not trained on it, so lower scores are expected. They are reported for comparability with published KKBox work, not as the primary result.
- **The model ranking is the same under both label sets.**
- **On official labels,** the models under-predict (mean prediction about 3.1% vs 4.7%), which accounts for the higher Brier.

### 8.5 E: class imbalance (class weighting and SMOTE vs no adjustment)

The specification asks for class weighting, SMOTE and threshold tuning to be compared. Threshold tuning on OOF predictions is part of every pipeline (primary and variants).

**Scope:** LR (linear) and LightGBM (best boosted CV model); the other four were not run, given cost.

**Methods:**
- **Class weighting:** `sample_weight = compute_sample_weight("balanced", y)` on the training rows, for both models.
- **SMOTE:** SMOTENC (default k = 5, seed 42), applied **inside each training fit only**, never to validation, OOF or test rows.
  - SMOTE cannot interpolate NaN, so this variant uses median-imputed inputs with missing indicators for LightGBM as well (LightGBM is otherwise NaN-native).
- **Calibration under resampling:** the same OOF calibration rule then applies. It **adopted Platt scaling for all four weighted or resampled pipelines**, as expected, because both methods inflate predicted probabilities.

| Variant | Model | CV PR-AUC | ΔPR-AUC December [95% CI] | ΔPR-AUC February [95% CI] | ΔBrier February | Feb recall top 10% |
|---|---|---|---|---|---|---|
| Primary (none) | LR / LightGBM | 0.608 / 0.643 | — | — | — | 0.684 / 0.692 |
| Balanced weights | LR | 0.591 | **−0.0064 [−0.0075, −0.0052]** | **−0.0259 [−0.0318, −0.0199]** | +0.0013 (sig.) | 0.682 |
| Balanced weights | LightGBM | 0.634 | **−0.0025 [−0.0037, −0.0011]** | −0.0006 [−0.0032, +0.0019] | +0.0002 (sig.) | 0.691 |
| SMOTE(NC) | LR | 0.589 | **−0.0072 [−0.0084, −0.0058]** | **−0.0238 [−0.0313, −0.0165]** | +0.0013 (sig.) | 0.681 |
| SMOTE(NC) | LightGBM | 0.609 | **−0.0159 [−0.0183, −0.0133]** | **−0.0609 [−0.0687, −0.0530]** | +0.0018 (sig.) | 0.638 |

- **Neither adjustment improves PR-AUC or Brier in any case.** Of the eight PR-AUC comparisons, seven are significantly worse and one is tied (LightGBM with weights in February). Every Brier comparison is significantly worse, even after Platt recalibration.
- **SMOTE is the most harmful and by far the most expensive.** LightGBM with SMOTE was about 9.6 compute-hours, against minutes without. Synthetic minority points interpolated between heterogeneous churners blur the boundary between behavioural (auto-renew) and transactional churn.
- **Conclusion:** the primary choice is supported. Train on the natural class distribution and handle imbalance through the decision threshold, chosen on OOF predictions. This is consistent with van den Goorbergh et al. (2022, *JAMIA*, "The harm of class imbalance corrections for risk prediction models"): imbalance corrections mainly distort probability estimates without improving discrimination, and a moved threshold achieves the intended shift in operating point.
- **Limitation:** E uses the primary hyperparameters, which were tuned without weighting or resampling. A variant tuned jointly with its imbalance method might narrow the gap. The size of the SMOTE loss makes a reversal unlikely.

## 9. Hypothetical retention value (scenario analysis, not causal)

**Value per user:**
- V = last plan list price / last plan days × 365 × H/12 (NTD; 0 for a free last plan).
- Offer cost c = cost share × median V of the scored cohort.
- Targeting the top q% by predicted risk: **value = s · Σ V (true churners targeted) − c · k**, compared with random targeting of the same k users.

**Model-based expected value:** the same formula with predicted probabilities in place of labels, reported in `value_grid_*.csv`.

**Assumptions:** the specification gives no figures, so every parameter is a labelled hypothetical over a grid:
- H ∈ {6, 12, 24} months;
- s ∈ {5, 10, 20, 30}%;
- cost share ∈ {5, 10, 20}%;
- q ∈ {5, 10, 20}%;
- 108 scenarios per model and set.

**Reference scenario:** H = 12, s = 10%, cost share 10%, q = 10%. Median V = 1,569.5 NTD, so c = 157 NTD.

| Set | Model | Net value of top 10% (NTD) | vs random targeting |
|---|---|---|---|
| December | LR / DT / XGB / LGBM / CatBoost / EBM | −1.03 M (all models within ±0.01 M) | +0.24 to +0.25 M |
| February | CatBoost | −0.96 M | **+0.33 M** |
| February | LR / DT / XGB / LGBM / EBM | −0.96 to −0.97 M | +0.32 to +0.33 M |

**What the grid shows (CatBoost):**
- **Model-guided targeting beats random targeting in every scenario** for every model and set.
- **Net value is positive in only 15 of 108 February scenarios (9 of 108 in December).** All of them combine cheap offers (5% of V) with s ≥ 20% and q ≤ 10% (s = 30% also at a 10% cost share and q = 5%). Figure: `kkbox_value_reference.png`.
- **The horizon H cannot change the sign of net value.** Because c is a share of median V(H), benefit and cost both scale linearly with H.
- **The model choice barely matters for value:** across the six models, the reference-scenario uplift varies by about 4% (December 0.24–0.25 M; February 0.32–0.33 M).

**Limitations:**
- Neither dataset records offers or responses.
- s is assumed constant and independent of risk, although high-risk users may respond least.
- The values cannot estimate a causal retention effect; only an experiment or uplift model could.

## 10. Limitations and deviations

**Validation design**
1. **Grouped CV is not temporal validation.** CV mixes Aug–Oct users across folds. It controls user leakage, not drift. The drift is visible only in December and February (§5.1, §6).
2. **Calibrators and thresholds come from Aug–Oct (4.3% churn) under prior shift.**
   - Probabilities were under-calibrated in December (7.6%) and well calibrated in February (3.5%).
   - The frozen F1 thresholds are not F1-optimal under either base rate.
   - No re-tuning on December or February was done, by design.
3. **December is atypical** (§6). The reference model was chosen on a validation month with a channel-specific anomaly. All models share it, the top three are tied there, and February confirms the same top three, so the choice is not fragile. Even so, the December comparisons describe a shifted month.

**Model fitting**
4. **EBM's internal early stopping uses a row-level split** (interpret's own validation split), not a user-grouped one. Each tuning-set user has up to three rows (one per cohort), so EBM's stopping may be slightly optimistic. This affects EBM only. The boosted models use a grouped inner split.
5. **EBM is expensive.** One fit on Aug–Oct took 23 minutes; the Aug–Dec refit took 1.8 hours (8 outer bags). The 10-trial budget is small relative to the search space, but the surface was flat (§3).
6. **Final models use a fixed iteration count** (mean best iteration from OOF folds), unadjusted for the 1.7× larger refit set. This is a common, conservative choice.

**Scope**
7. **The February subgroup analysis** (seen/unseen) uses the global frozen threshold.
8. **TPE resume:** the tuning was not interrupted, so the caveat in `tune.py` (resumed runs give different proposals) did not apply.

**Deviations, disclosed**
- `run.py`'s sensitivity function was **reordered after the freeze** so EBM runs last (pass 1: all other models; pass 2: EBM). This did not touch the frozen configuration, final models or February test outputs; the 13 frozen hashes are re-verified in §12.
- The laptop slept about 3.6 hours overnight during sensitivity E. The run continued after waking with no lost work.
- SMOTE with LightGBM took about 9.6 hours of compute (SMOTENC on about 160k mixed-type rows per fold), recorded as 47,412 s including the sleep.
- `summarise.py` gained a December-shift figure and a net-value heatmap.
- `diagnostics.py` was added (descriptive only).

## 11. Files

| Path | Contents |
|---|---|
| `src/kkbox_model/{config,data,models,tune,evaluate,run,summarise,diagnostics}.py` | Pipeline code |
| `tests/test_kkbox_model.py` | KKBox modelling tests (§12) |
| `outputs/metrics/kkbox/studies/` | Optuna DB (`optuna_kkbox.db`), per-trial OOF vectors, `<model>_trials.csv`, `<model>_best.json`, `tuning_index.parquet` |
| `outputs/metrics/kkbox/oof/`, `calibration_threshold_oof.csv`, `calibration_curves_oof.csv` | OOF predictions, calibration decisions and thresholds |
| `outputs/metrics/kkbox/validation/` | December predictions, metrics, bootstrap, calibration curves, value grid, `cv_vs_december.csv`, `reference_model.json`, `fit_info.csv` |
| `outputs/metrics/kkbox/frozen_configuration.json` (+ `.sha256`), `final_artifacts_sha256.txt`, `final_fit_info.csv` | Frozen configuration and hashes |
| `outputs/models/kkbox/{dev,validation,final}/` | Calibrators, December-stage models, final Aug–Dec models |
| `outputs/metrics/kkbox/test/` | February predictions (once), `test_run.json`, metrics, bootstrap and calibration for all/seen/unseen, value grid |
| `outputs/metrics/kkbox/sensitivity/{A_53_features,B_log1p_trend,C_original_only,D_official_labels,E_balanced,E_smote}/` | Sensitivity outputs |
| `outputs/metrics/kkbox/diagnostics/` | Segment churn rates, payment-method breakdown, segment performance |
| `outputs/metrics/kkbox/tables/` | `model_comparison.csv`, `tuning_summary_best_params.csv`, `sensitivity_summary.csv` |
| `outputs/figures/kkbox_model/` | `kkbox_pr_auc_cv_dec_feb.png`, `kkbox_calibration_dec_feb.png`, `kkbox_december_shift.png`, `kkbox_sensitivity.png`, `kkbox_value_reference.png` |
| `outputs/reports/run_logs/kkbox_{tune,validate,freeze,test,sensitivity,diagnostics_*}.log` | Run logs |

## 12. Preservation and checks

Checked 2026-11-17 after all runs finished.

| Check | Result |
|---|---|
| Full test suite (`pytest tests`) | **198 passed, 0 failed, 0 skipped** (166 pre-existing + 32 KKBox modelling) |
| KKBox modelling tests (artefact tests included) | OOF complete and grouped; threshold/calibrator provenance OOF-only; December predictions reproduced from saved models; frozen hashes; February scored once (guard refuses a second scoring); February outputs unchanged; sensitivity variants complete; diagnostics consistent |
| KKBox input tables (`kkbox_model_input_sha256.txt`) | 7/7 identical: approved labels and feature tables unchanged |
| KKBox frozen configuration + final models + calibrators | 13/13 identical |
| February outputs (`kkbox_test_outputs_sha256.txt`, recorded after the run) | 13/13 identical; file mtimes 2026-11-16 21:51–22:07, unchanged since |
| Frozen Telco artefacts (`xai_telco_pre_run_sha256.txt`) | 17/17 identical |
| Telco frozen configuration and calibrators | 2/2 identical |
| Phase 5 primary outputs (`cf_telco_primary_sha256.txt`) | 28/28 identical |
| Git | not used (no commits, pushes or branches) |

**Hash manifests:** the KKBox and Telco frozen manifests were written in Windows text mode (CRLF), so GNU `sha256sum -c` cannot parse them. They were verified with Python (`run.verify_frozen()` and a direct check). The hashes match.

## 13. Proposed next step (awaiting approval)

Phase 3/4 for KKBox: global and local explanations, then explanation-quality analyses on the frozen final pipelines.

Two points to settle first:
1. **Scope of the stability study.** One EBM refit on Aug–Dec takes 1.8 h, so seed and bootstrap retraining needs a subsample or a reduced EBM configuration.
2. **Treatment of the December auto-renew anomaly** in the explanation analyses.
