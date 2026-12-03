# Telco vs KKBox: comparative analysis of prediction, explanation and counterfactual results

**Date:** 2026-11-18
**Approval:** final comparative analysis and dissertation, approved (Stage 1).
**Status:** complete. This is a synthesis of completed work. No model was trained, scored or explained for this report, and no existing output or report was changed.

**Sources.** Every number below is taken from one of the completed reports listed here. A few ratios are calculated from reported values; each one is marked *(derived)* and its formula is given.

| Short name | File |
|---|---|
| Telco audit | `telco_dataset_audit.md` |
| Telco validation | `telco_corrected_validation_report.md` |
| Telco test | `telco_corrected_test_report.md` |
| Telco XAI | `telco_xai_report.md` |
| Telco CF | `telco_counterfactual_report.md` (incl. §10 sensitivity) |
| KKBox audit | `kkbox_dataset_audit.md` |
| KKBox target | `kkbox_target_report.md` |
| KKBox features | `kkbox_feature_report.md` |
| KKBox modelling | `kkbox_modelling_report.md` |
| KKBox XAI | `kkbox_xai_report.md` |
| KKBox CF | `kkbox_counterfactual_report.md` |
| Log | `progress_log.md` |

**How to read this report.**
- Section 1 is the summary.
- Section 2 explains why most metrics cannot be compared directly across the two datasets.
- Sections 3–9 compare the results topic by topic. Most sections end by separating:
  - **Consistent across datasets:** findings that point the same way in both datasets.
  - **Dataset-specific:** findings that appear in only one dataset.
- Section 10 covers practical implications and limitations.
- Section 11 maps the evidence to the research question and objectives, and lists the gaps that the evidence cannot fill.

---

## 1. Summary

1. **The two datasets measure different things, so metrics are not comparable directly.**
   - Telco is a single snapshot: 7,043 customers, 26.5% churn, and a churn flag supplied with the data.
   - KKBox is a monthly panel: a 10% user sample, six labelled cohorts and 3.2–8.7% churn per cohort. Its label had to be reconstructed: a user churns if they do not renew within 30 days of expiry.
   - Prevalence differs by a factor of about 7.6 between the test sets (0.265 vs 0.035, *(derived)*). PR-AUC levels (Telco about 0.67, KKBox about 0.45) therefore say nothing about which problem is "easier". Lift over the base rate tells the opposite story: about 2.5× for Telco against 12.8× for KKBox.
2. **Boosted trees lead in both datasets, but the glass-box EBM keeps up only in Telco.**
   - Telco: CatBoost, EBM, XGBoost and LightGBM are statistically tied.
   - KKBox: CatBoost is ahead of every other model. Its lead over LightGBM and XGBoost is small (0.004–0.005), but EBM trails by 0.035.
   - Logistic regression and the decision tree are significantly worse than CatBoost in both datasets.
3. **Imbalance corrections did not help in either dataset.** Class weighting and SMOTE/SMOTENC never improved PR-AUC beyond the tie margin, and they distorted probabilities. Training on the natural class distribution and tuning the decision threshold was the better approach in both.
4. **Temporal structure matters only for KKBox, and there it matters a great deal.**
   - CV ROC-AUC was about 0.93, falling to 0.75–0.79 in December and recovering to 0.85–0.86 in February.
   - The December drop traces to a one-month churn spike in one payment channel.
   - February performance splits sharply between seen users (PR-AUC 0.301) and unseen users (0.682).
5. **Explanations are coherent and faithful in both datasets, but the agreement and stability measures are clearly weaker on KKBox.**
   - SHAP's top features beat random features in faithfulness tests in both datasets.
   - SHAP–LIME local top-5 overlap is 0.71–0.85 on Telco but 0.42–0.52 on KKBox.
   - Cross-model SHAP rank agreement (mean τ) is 0.82 on Telco but 0.52 on KKBox.
   - Direction agreement stays at 99–100% in both. The disagreement is about order, not direction.
6. **LIME is the least reliable method on KKBox, for a reason that can be identified.**
   - Its binary representation inflates rare high-risk states. It ranks `last_txn_is_cancel` first for 120 of 120 CatBoost users, although only 7 of them cancelled.
   - Its local fit is weak (median R² 0.28–0.58), and its top-1 feature is barely more faithful than a random feature.
7. **Logistic regression rankings need grouping wherever features are correlated.**
   - On KKBox, LR splits credit between near-duplicate transaction features: the individual |SHAP| values sum to 0.199 against a group net of 0.023.
   - Only grouped readings are reliable for LR.
   - On Telco this was largely prevented by design: TotalCharges, which had r = 0.9996 with tenure × MonthlyCharges, was replaced.
8. **Counterfactuals are dominated by one commitment-type lever in each dataset: Contract in Telco, auto-renew in KKBox.**
   - A valid counterfactual exists for 96% of Telco customers and 73.9% of KKBox users under all three models.
   - Without the dominant lever, this falls to 40% (Telco, Contract fixed). On KKBox a payment switch alone suffices for only 0.6–3.5%.
   - **On KKBox, auto-renew is partly built into the renewal-based churn label, so its counterfactual success is not evidence of causal retention.**
9. **Counterfactuals are less typical than the original customers in both datasets.**
   - The median nearest-neighbour distance ratio is about 2.2 (Telco C1) and 2.0–2.3 (KKBox).
   - Telco Contract upgrades for short-tenure customers rely on profiles with almost no exact matches.
   - On KKBox, DiCE's genetic search favours rare payment channels, so suggested alternatives should be ordered by observed frequency.
10. **On these small discrete action spaces, exhaustive enumeration beats DiCE as an oracle in both datasets.** DiCE adds no validity. Its value is a short, diverse menu of options.
11. **Coverage of the research question and objectives.**
    - Objectives 2–4 are covered.
    - Two parts of the specified method were not carried out, and both are reported here as gaps:
      - stability under *model retraining*;
      - the planned profit criterion for counterfactuals.
    - The Telco fairness check and the Streamlit dashboard (objective 5) **have not been implemented** (§11).

---

## 2. Dataset characteristics, churn definitions, class imbalance and temporal structure

### 2.1 Side by side

| Aspect | IBM Telco | KKBox (WSDM 2017) | Source |
|---|---|---|---|
| Domain | Telecom subscriptions (phone, internet, add-ons) | Music streaming subscriptions | spec |
| Unit | One row per customer | One row per (user, monthly expiry cohort) | Telco audit; KKBox features §3 |
| Size used | 7,043 customers | 10% MD5 user sample (242,350 of 2,426,143 users); 499,758 user-cohort rows, 114,882 distinct users | Telco audit §1; Log 2026-11-11; KKBox features §3 |
| Features | 19 (demographics, account, services, charges; `ChargesDeviation` replaces `TotalCharges`) | 49 primary (30 transaction, 19 listening); 53 in sensitivity A (+4 member) | Telco validation §4.1; KKBox features §2 |
| Churn definition | The dataset's own `Churn` flag (Yes/No) | Reconstructed R30: `is_churn = 0` iff a renewal follows within 30 days of the (cancellation-adjusted) expiry; v1 history, v1 + v2 outcomes | Telco audit; KKBox target §2 |
| Definition provenance | Supplied with the data; how it was defined is not documented in the project sources | Re-implements the official labeller. It agrees 98.77% with the official `train.csv`, which itself is not reproducible from the released data | KKBox audit §6.1; KKBox target §2 |
| Prevalence | 26.54% (2.77 negatives per positive) | 3.21–8.71% by cohort; Feb 2017 test 3.50% (about 27.5 negatives per positive *(derived: 82,662 / 3,001)*) | Telco audit §1; KKBox features §3 |
| Temporal structure | None (snapshot) | Monthly cohorts: tune Aug–Oct 2016, refit-only Nov, validate Dec, Jan gap, test Feb 2017 | KKBox modelling §2 |
| Split | Stratified 64/16/20: 4,507 / 1,127 / 1,409 | Time-ordered with a two-month maturity gap; grouped CV by user inside tuning | Telco validation §2; KKBox features §8 |
| Test set | 1,409 customers, 374 churners | 85,663 users, 3,001 churners | Telco test §1; KKBox modelling §7 |
| Repeat entities | None (test ∩ train + val = 0) | Heavy: 91,108 of 114,882 users in more than one cohort; 7,333 February users unseen in Aug–Dec | Telco test §5.1; KKBox features §3, §8 |
| Main data risks | `TotalCharges` collinearity (r = 0.9996); 11 blank charges; 13 duplicate profiles across splits | Right-censoring of v1 (6.86% artefact in Feb); v2 provenance; snapshot member table; about 20% of active users with no logs | Telco audit; KKBox target §5–6; KKBox features §9 |

### 2.2 Why the churn definitions are not interchangeable

- **Telco.** The label is given, and nothing in the project's sources records how or when it was defined. The data cannot show whether a customer was still bound by a contract at the time, or when they left relative to the snapshot.
- **KKBox.** The label is defined *by renewal behaviour*. A user is retained if a renewal transaction appears within 30 days of expiry.
  - Two consequences follow:
    - The label is mechanically linked to billing features. An active auto-renew subscription produces a renewal unless it is cancelled.
    - It depends on which transaction source is used. Using v1 alone gave a spurious 6.86% February churn rate because of right-censoring; the approved PRIMARY rate is 3.50% (KKBox target §5).
  - The official labels differ for 1,052 of the 85,656 overlapping February users. Against those labels, CatBoost's PR-AUC is 0.410 rather than 0.448 (KKBox modelling §8.4).
- **Implication.** A "churner" means a different thing in each dataset, and so does "retained". Every cross-dataset comparison below is therefore a comparison of *patterns* (rankings, agreement, stability, feasibility), not of levels.

### 2.3 Effect of class imbalance on evaluation

| Quantity | Telco test | KKBox February test | Why it differs |
|---|---|---|---|
| No-skill PR-AUC (= prevalence) | 0.265 | 0.035 | Base rate |
| Best PR-AUC | 0.668 (EBM), 0.667 (CatBoost) | 0.448 (CatBoost) | Not comparable: different floors |
| PR-AUC lift over base rate | about 2.5× *(derived: 0.667 / 0.265)* | 12.8× (reported) | Lift normalises for prevalence. KKBox ranking is much stronger relative to its base rate |
| ROC-AUC | 0.830–0.847 | 0.853–0.861 | Insensitive to prevalence, roughly similar |
| Top 10% size vs churners | 141 vs 374: **recall ceiling 0.377** | 8,567 vs 3,001: ceiling 1.0 | The recall-at-10% definition behaves differently |
| Recall in the top 10% (CatBoost) | 0.286 (precision 0.759) | 0.693 (precision 0.24) | High prevalence caps recall; low prevalence caps precision |
| Brier | 0.135–0.142 | 0.0247–0.0260 | Brier scales with p(1 − p), so a small KKBox Brier is not "better" calibration |

**Points for interpretation:**
- PR-AUC is the right *within*-dataset primary metric for both datasets, because it focuses on the minority class. It must not be compared *across* datasets, and on KKBox it must not be compared across cohorts either:
  - CV PR-AUC 0.643 at 4.3% churn;
  - December 0.616 at 7.6%;
  - February 0.448 at 3.5%.
  - December's higher churn rate made its PR-AUC look similar to CV, although lift fell from about 15 to 8 (KKBox modelling §5.1).
- The F1-optimal thresholds were chosen on out-of-fold training predictions in both datasets:
  - Telco: 0.285–0.355, flagging 33–40% of test customers.
  - KKBox: 0.27–0.30, chosen at 4.3% churn. These are not F1-optimal under December's or February's base rates, and the F1 surface is flat enough that sensitivity B moved CatBoost's threshold from 0.275 to 0.315 (KKBox modelling §8.2).
  - Threshold-based metrics are therefore the least portable across time and datasets.

### 2.4 Effect of temporal structure on evaluation

- **Telco** has no temporal dimension. Its 95% CIs reflect test-set sampling only (PR-AUC about ±0.05), and nothing can be said about drift.
- **KKBox shows three things a snapshot cannot:**
  1. **Grouped CV is optimistic about future months.** It controls user leakage but not drift: CV ROC-AUC about 0.93 against 0.75–0.79 in December and 0.85–0.86 in February (KKBox modelling §5.1, §7.1).
  2. **Validation months can be atypical.**
     - In December 2016, churn among active auto-renew users of payment method 41 rose to 3.64%, against 0.63–0.98% in Aug–Nov and 1.00% in February.
     - Within the auto-renew segment, the reference model's ROC-AUC was 0.37.
     - The reference model was nevertheless chosen on December. The decision held, because February confirmed the same top three (KKBox modelling §6, §10).
  3. **The population mix drives the headline metric.**
     - Unseen February users (7,333; 14.4% churn) reach PR-AUC 0.682.
     - Seen users (78,330; 2.48% churn) reach only 0.301.
     - The 0.448 headline is a blend of two very different problems (KKBox modelling §7.2).

**Consistent across datasets:**
- PR-AUC is the informative primary metric.
- Calibration-preserving training is preferable to rebalancing.
- Threshold metrics depend on the base rate.

**Dataset-specific:**
- Everything temporal (drift, atypical validation months, seen/unseen split) is observable only on KKBox.
- Label construction and label-source uncertainty are KKBox-only issues.

---

## 3. Predictive performance of the six models

### 3.1 Final test results

| Model | Telco PR-AUC [95% CI] | Telco ROC-AUC | Telco Brier | KKBox Feb PR-AUC [95% CI] | KKBox ROC-AUC | KKBox Brier | KKBox recall top 10% |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.631 [0.576, 0.681] | 0.839 | 0.1389 | 0.407 [0.388, 0.427] | 0.857 | 0.0256 | 0.684 |
| Decision tree | 0.622 [0.570, 0.672] | 0.830 | 0.1421 | 0.391 [0.374, 0.410] | 0.853 | 0.0260 | 0.678 |
| XGBoost | 0.664 [0.611, 0.713] | 0.847 | 0.1350 | 0.443 [0.424, 0.461] | 0.858 | 0.0248 | 0.689 |
| LightGBM | 0.658 [0.605, 0.707] | 0.846 | 0.1357 | 0.444 [0.426, 0.463] | 0.860 | 0.0248 | 0.692 |
| **CatBoost** (reference in both) | 0.667 [0.615, 0.715] | 0.845 | 0.1351 | **0.448 [0.430, 0.467]** | **0.861** | **0.0247** | **0.693** |
| EBM | **0.668** [0.615, 0.716] | 0.846 | 0.1351 | 0.413 [0.394, 0.432] | 0.859 | 0.0256 | 0.666 |

Sources: Telco test §3.1; KKBox modelling §7.1.

### 3.2 Paired differences against CatBoost (95% CI)

| Model | Telco ΔPR-AUC | KKBox ΔPR-AUC | Telco verdict | KKBox verdict |
|---|---|---|---|---|
| LR | −0.036 [−0.057, −0.018] | −0.041 [−0.050, −0.032] | worse | worse |
| Decision tree | −0.045 [−0.070, −0.021] | −0.056 [−0.063, −0.049] | worse | worse |
| XGBoost | −0.003 [−0.011, 0.004] | −0.005 [−0.008, −0.002] | tied | worse (by 0.005) |
| LightGBM | −0.009 [−0.019, 0.001] | −0.004 [−0.007, −0.001] | tied | worse (by 0.004) |
| EBM | +0.001 [−0.007, 0.008] | −0.035 [−0.042, −0.028] | tied | worse |

Sources: Telco test §3.3; KKBox modelling §7.1.

**Caution on "significance":** the KKBox test set is 60 times larger, so tiny differences become significant.
- The XGBoost and LightGBM gaps (0.004–0.005) are statistically detectable, but they make no practical difference to value: the reference-scenario uplift varies by about 4% across all six models (KKBox modelling §9).
- The Telco CIs (about ±0.05) cannot separate the top four models at all.
- Neither set of CIs includes variation from retraining with other seeds or splits (Telco test §3.3; KKBox modelling §7).

### 3.3 Calibration and probability quality

| | Telco | KKBox |
|---|---|---|
| Calibration chosen | None for 5 models; Platt for CatBoost (slope 1.028, close to the identity) | None for all six (no model met the ≥ 1% Brier rule) |
| Test calibration | Mean p̂ 0.262–0.268 vs 0.265; ECE 0.020–0.045 | February mean prediction 3.1–3.5% vs 3.5%; ECE 0.003–0.006; slope 0.87–1.06 |
| Under shift | Not testable | December under-predicted (5.6–5.7% vs 7.6%; slopes 0.49–0.65) |

Sources: Telco validation §4.3; Telco test §3.1; KKBox modelling §4, §5.1, §7.1.

### 3.4 Imbalance handling (the specification asked for weighting, SMOTE and threshold tuning to be compared)

| | Telco (validation) | KKBox (December and February) |
|---|---|---|
| Class weighting | Never better than the tie margin of 0.005; inflated p̂ to 0.40–0.41 | LR: significantly worse in both months; LightGBM: worse in Dec, tied in Feb; Brier always worse |
| SMOTE(NC) | Worst for every model (−0.004 to −0.032) | Worst overall; LightGBM −0.061 February PR-AUC, about 9.6 compute-hours |
| Decision | No adjustment; threshold tuned on OOF | No adjustment; threshold tuned on OOF |

Sources: Telco validation §4.2; KKBox modelling §8.5. This matches van den Goorbergh et al. (2022), cited in KKBox modelling §8.5. KKBox's E analysis covered LR and LightGBM only; Telco tuned all six models under each strategy.

**Consistent across datasets:**
- The three boosted models form the leading group.
- LR and the decision tree are significantly behind CatBoost.
- Unweighted models are well calibrated at their own base rate.
- Rebalancing harms probability quality without improving ranking.
- Model-guided top-10% targeting beats random targeting in every assumption scenario.

**Dataset-specific:**
- EBM is level with the best models on Telco but significantly behind on KKBox (§4).
- LR's Telco deficit appeared only on the test set (it was tied on validation: 0.666 → 0.631).
- Calibration failure under shift was observed only on KKBox December.

---

## 4. Differences in model rankings across datasets

| Rank by test PR-AUC point estimate | Telco | KKBox |
|---|---|---|
| 1 | EBM 0.668 | CatBoost 0.448 |
| 2 | CatBoost 0.667 | LightGBM 0.444 |
| 3 | XGBoost 0.664 | XGBoost 0.443 |
| 4 | LightGBM 0.658 | EBM 0.413 |
| 5 | LR 0.631 | LR 0.407 |
| 6 | Decision tree 0.622 | Decision tree 0.391 |

**What changes, and plausible reasons** (reasons marked *interpretation* were not tested experimentally):

1. **EBM drops from joint first to a clear fourth.**
   - Telco's selected EBM has no interaction terms and suits 19 mostly categorical features (Telco validation §4.6).
   - KKBox's EBM has 10 pairwise interactions. Three of them enter its top 10 (KKBox XAI §3), and its shape functions show sharp steps in the timing features.
   - *Interpretation:* KKBox risk depends on joint billing states and on a fine-grained structure across 49 correlated features. Boosted trees capture this with deeper interactions than an additive model with 10 pairs.
   - Two practical constraints also apply:
     - EBM's tuning budget was 10 trials, because one Aug–Dec refit took 1.8 h.
     - Its internal early stopping used a row-level rather than a user-grouped split (KKBox modelling §10, items 4–5).
   - The data cannot separate model capacity from tuning budget.
2. **LR is fifth in both datasets, but for different reasons.**
   - Telco: LR was tied on validation and fell 0.036 on test; the report attributes this to validation sampling variation plus a small real gap (Telco test §5.2).
   - KKBox: LR is weakly regularised (C = 66.4) on strongly collinear features. It degrades least in December (ROC-AUC 0.791 against 0.748–0.763), which the report says is *probably* because smoother scores rank the anomalous churners less extremely (KKBox modelling §5.1; not tested).
3. **The decision tree is last in both datasets.**
4. **Gaps scale with the problem.**
   - On Telco, the whole spread from the best to the worst model is 0.046 PR-AUC, inside the overlap of the CIs of neighbouring models.
   - On KKBox, it is 0.057 with CIs of about ±0.02.
   - On both, the differences among the top models are smaller than the uncertainty about deployment conditions, such as December-type drift and threshold transfer.

**Consistent across datasets:** the same reference model (CatBoost, pre-specified from validation in both), the same two weakest models, and the boosted trees in the leading group.
**Dataset-specific:** the position of the glass-box EBM. Interpretable-by-design models were competitive on the small, low-dimensional snapshot but not on the large behavioural panel.

---

## 5. SHAP, LIME and the other explanation methods

### 5.1 Methods and design (kept as similar as possible)

| Element | Telco | KKBox | Note |
|---|---|---|---|
| SHAP | Interventional permutation SHAP; background of 100 train + val rows; 16 antithetic permutation pairs | Same estimator; background of 100 Aug–Dec development rows | Same estimator for all six models in both datasets, so attributions are comparable within each dataset |
| Explained rows | All 1,409 test customers | 1,315 February users (600 seen + 600 unseen, population-weighted, plus a 120-user common set) | KKBox SHAP for every user would take about 30–90 CPU-hours per model |
| LIME | 5,000 samples, quartile discretiser, 10 seeds, 100 common customers | 5,000 samples, 10 seeds, 120 common users; **custom adapter** for NaN and the 24-level categorical (bins plus an explicit missing bin; real development values decoded) | Standard LIME cannot handle KKBox's NaNs |
| Permutation importance | Test set, PR-AUC drop, 30 repeats; groups permuted jointly | All February users, PR-AUC drop, 10 repeats; 9 correlated groups | Fewer repeats are justified by a 60-times-larger evaluation set |
| Native cross-checks | EBM terms; exact LR; CatBoost ShapValues; TreeSHAP | Same, plus XGBoost / LightGBM `pred_contrib` | — |
| Correctness | Additivity ≤ 1.3e-14 (one EBM customer 5.2e-6); EBM and LR exactly equal to the closed form | Additivity ≤ 1.6e-9 (probability scale); EBM and LR equal the exact values to 1.7e-15 on unclipped outputs | Both are exact to numerical precision |

Sources: Telco XAI §2; KKBox XAI §2.

### 5.2 Global importance: what the models rely on

| | Telco | KKBox |
|---|---|---|
| Dominant features (SHAP) | Contract, tenure, InternetService; then OnlineSecurity, MonthlyCharges, TechSupport, PaymentMethod | `last_is_auto_renew` (rank 1 in 5 of 6 models), `days_since_last_txn`, `days_to_expiry`, `last_payment_method`; `last_txn_is_cancel` decisive for the few cancellers |
| Near-zero | Partner, gender | Individual listening features (each ≤ 0.02 PR-AUC by permutation) |
| Permutation top feature | tenure (5 of 6 models) | `last_is_auto_renew` (all 6) |
| Grouped importance | Contract + tenure group: 0.21–0.27 PR-AUC when removed | Payment-method group 0.249–0.316; listening group (16) 0.08–0.18; txn-count group 0.027–0.072 |
| Nature of the top signal | Commitment and tenure (account structure) | Renewal state and billing cycle (contract mechanics) |

Sources: Telco XAI §1, §3, §7.2; KKBox XAI §1, §3.

### 5.3 Agreement between methods within a model

| Model | Telco SHAP–LIME τ (global) | KKBox SHAP–LIME τ (global) | Telco SHAP–Perm τ | KKBox SHAP–Perm τ | Telco SHAP–Native τ | KKBox SHAP–Native τ |
|---|---|---|---|---|---|---|
| CatBoost | 0.88 | 0.36 | 0.78 | 0.73 | 0.93 | 0.82 |
| EBM | 0.72 | 0.47 | 0.69 | 0.61 | 0.99 | 1.00 |
| LR | 0.80 | 0.47 | 0.68 | 0.56 | 0.95 | 1.00 |
| XGBoost | 0.84 | 0.48 | 0.77 | 0.75 | 0.99 | 0.78 |
| LightGBM | 0.93 | 0.52 | 0.82 | 0.68 | 0.95 | 0.87 |
| Tree | 0.71 | 0.35 | 0.74 | 0.75 | 0.94 | 0.74 |

Sources: Telco XAI §3.3; KKBox XAI §3.3. The KKBox SHAP–Native column uses the log-odds scale. Native TreeSHAP estimates a different, path-dependent quantity in both datasets, so it is a cross-check, not ground truth.

**Local agreement (per customer):**

| | Telco (100 customers) | KKBox (120 users) |
|---|---|---|
| Top-5 overlap, SHAP vs LIME run 0 | 0.71–0.85 | 0.42–0.52 |
| Kendall τ (all features) | 0.56–0.75 (19 features) | 0.15–0.36 (49 features) |
| Direction agreement on shared top-5 | 0.988–1.000 | 0.996–1.000 |
| Effect of averaging 10 LIME runs | τ +0.01 to +0.10; overlap barely changes | small improvement (e.g. CatBoost τ 0.15 → 0.24) |

Sources: Telco XAI §5.2; KKBox XAI §5.2.

### 5.4 Limitations of LIME on KKBox

The approval asked for this to be explained explicitly. Three linked problems appear, and the third is a direct consequence of the first:

1. **Misleading rare-feature rankings.**
   - LIME represents every feature as "inside vs outside the instance's bin". For a binary feature with a rare, high-risk state, the few perturbed samples that switch into that state move the prediction a great deal.
   - The surrogate's coefficient is therefore large *whatever the user's actual value*.
   - Result: `last_txn_is_cancel` (0.4% of development users) is ranked first for 120 of 120 CatBoost users and 119 of 120 LR users, although only 7 users actually cancelled. SHAP ranks it first for exactly those 7.
   - The same mechanism lifts `last_discount`, `last_plan_days` and `mean_plan_days`.
   - LIME is answering "what single change would matter most", not "what drives this prediction now" (KKBox XAI §5.3).
2. **Weak local fit.**
   - Median R² is 0.28 (tree), 0.34 (EBM), 0.38 (LR), 0.39 (CatBoost), 0.50 (XGBoost) and 0.58 (LightGBM). For the tree, 10.6% of explanations have R² < 0.2.
   - The lowest-agreement users all have R² 0.26–0.35 and show the cancellation pattern.
   - On Telco, mean R² was 0.47–0.51 (tree 0.35). A poorer fit went with lower SHAP–LIME agreement (Spearman ρ 0.49–0.68 for five models; exploratory, Telco XAI §5.3).
   - Note that the two reports use different summaries: **mean** R² for Telco and **median** for KKBox. The ranges are indicative, not a like-for-like comparison.
3. **Weak top-1 faithfulness.** LIME's top-1 feature beats the random-set mean for only 15–19% of KKBox users, and the CI includes 0 for EBM and LR (KKBox XAI §7.1).
   - For a non-canceller, replacing `last_txn_is_cancel` with a donor value almost always gives 0 again (99.6%), so the prediction barely moves.
   - At k = 3 and 5, LIME's sets include auto-renew and timing features and are as faithful as SHAP's.
   - On Telco, LIME's top-1 was clearly better than random for every model (+0.063 to +0.104).

**Conclusion:** on KKBox, LIME rankings should not be used on their own, and a LIME explanation with a low R² should not be shown to a user without a warning. This was already recommended in Telco XAI §5.3.

**Consistent across datasets:**
- The core drivers identified by SHAP, permutation importance and native explainers agree within each dataset.
- SHAP and LIME almost never disagree on direction.
- LIME's agreement with SHAP falls as its local fit worsens.

**Dataset-specific:**
- LIME's rare-state inflation is a KKBox phenomenon, driven by rare binary states and many sparse bins.
- On Telco, method disagreement was mainly about PhoneService/ChargesDeviation ranks and was attributed, untested, to independent sampling and quartile blurring (Telco XAI §3.4).

---

## 6. Explanation stability, agreement and faithfulness

### 6.1 Stability (no model retrained in either dataset)

| Source of variation | Telco: top-5 overlap / τ | KKBox: top-5 overlap / τ |
|---|---|---|
| SHAP explainer seed (local) | 0.98–0.99 / 0.92–0.99 (tree 0.94 overlap) | 0.89–0.95 / 0.88–0.94 |
| SHAP background resample (local) | 0.91–0.95 / 0.86–0.95 | 0.81–0.87 / 0.74–0.82 |
| LIME seed (local) | 0.83–0.97 / 0.63–0.87 | 0.80–0.96 / 0.37–0.60 |
| Sign stability of top-5 | ≥ 0.9998 | ≥ 0.99 (tree under background 0.987) |
| Global SHAP, bootstrap of explained rows | τ 0.988–0.999 | τ 0.96–0.98 |
| Global SHAP, background resample | τ 0.97–0.99 | τ 0.90–0.94 |
| Global LIME across seeds | τ 0.95–0.99 | τ 0.84–0.95 |
| Permutation importance, single repeats | τ 0.57–0.72 | τ 0.83–0.94 |
| Within-group vs between-group order swaps | Within-group swaps slightly more frequent (18 of 19 cells) | Similar rates within and between groups |

Sources: Telco XAI §6; KKBox XAI §6.

**Reading:**
- **SHAP is stable to its own randomness in both datasets.** The background sample is the largest source of SHAP variation in both, and more so on KKBox, where 100 rows are drawn from 414,095. The background size should be reported whenever SHAP is used.
- **LIME's order is unstable on KKBox** (τ 0.37–0.60), although its top-5 set is about as stable as SHAP's. LR is the exception: its top five are very stable (0.96), but they overlap little with SHAP's.
- **Permutation importance is unstable on Telco but stable on KKBox.** This follows from evaluation-set size: 1,409 vs 85,663 rows. It is a property of the test set, not of the method.
- **Important deviation from the specification.** The specification planned stability tests in which "models are retrained with different seeds and bootstrap samples". Neither dataset did this.
  - The stability measured here is *explainer* stability on fixed frozen models: seed, background and evaluation bootstrap.
  - For KKBox, this was an explicit approval item ("no model is retrained", approval item 7), justified by the 1.8-hour EBM refit.
  - Variation in explanations across *retrained models* is therefore not measured. The closest proxy is cross-model agreement (§6.2), which compares different model families rather than retrained copies of one model (see §11, gap G1).

### 6.2 Agreement across models

| | Telco | KKBox |
|---|---|---|
| Mean pairwise SHAP τ (all 15 pairs) | 0.82 | 0.52 |
| Primary three | Identical top-5 sets; mean τ 0.84 | CatBoost–EBM 0.57; LR–any 0.28–0.38 |
| Tree ensembles | High | CatBoost–XGBoost 0.76, CatBoost–LightGBM 0.71, XGBoost–LightGBM 0.80 |
| Permutation importance | Mean τ 0.70 (least agreeing method) | Mean 0.48 |

Sources: Telco XAI §1, Log 2026-11-13; KKBox XAI §3.4.

**Part of the KKBox drop is structural.** With 49 features against 19 there are many more near-zero features whose order can swap, which lowers τ even when the top features agree. The other part is LR (§6.4).

### 6.3 Faithfulness (realistic replacement from real donor rows, against random size-matched feature sets)

| | Telco | KKBox |
|---|---|---|
| Local: SHAP top-k minus random (k = 1) | +0.081 to +0.133 | +0.105 to +0.165 |
| Local: LIME top-k minus random (k = 1) | +0.063 to +0.104 | +0.005 to +0.028 (CI includes 0 for EBM, LR) |
| Local significance | Wilcoxon p < 0.001 for every model, method and k | p < 1e-4 everywhere, including LIME k = 1, where a minority of large changes drives the mean |
| Global (PR-AUC drop), k = 3 and 5 | Every method's top-k beats all 50 random sets for every model | 35 of 36 comparisons beat the random 95th percentile; the exception is LR SHAP top-3 |
| Notable k = 1 result | SHAP's Contract is beaten by tenure for the tree ensembles (shared credit between correlated features) | LR SHAP top-1 (`subscription_days_total`) is below the random 95th percentile |
| Grouped faithfulness | The top correlated group beats random groups (+0.067 to +0.136) | LR's top SHAP group is **no better than random** (−0.006, CI includes 0) |

Sources: Telco XAI §7; KKBox XAI §7.

**Design caveat for both datasets.** Hooker et al. (2019) point out that removing features creates inputs a model never saw. Both studies therefore *replace* values with real donor rows instead of zeroing or mean-imputing them, and compare with random feature sets. This reduces the removal problem but does not remove it: donor values can still produce rare combinations, such as `days_since_last_txn` with an inconsistent `days_to_expiry` (KKBox XAI §10).

### 6.4 Why logistic regression rankings need grouping

- **Mechanism.** When features are highly collinear, a linear model can fit large coefficients of opposite sign whose effects cancel. SHAP faithfully reports each feature's contribution, so these show up as large individual attributions that net to little.
- **KKBox evidence.** In the 7-feature transaction group (`txn_count_365/180/90`, `renewal_count_365`, `days_since_first_txn_365`, `total_amount_paid`, `subscription_days_total`):
  - LR's mean SHAP is −0.049 for `subscription_days_total`, +0.039 for `total_amount_paid` and +0.012 for `txn_count_365`;
  - per user, the |SHAP| values sum to 0.199, but the group nets to 0.023;
  - CatBoost: 0.022 against 0.019.

  Consequences:
  - LR's global top two are `subscription_days_total` and `total_amount_paid`, unlike every other model.
  - Its SHAP top-1 feature is not globally faithful.
  - Its cross-model τ is 0.28–0.38.
  - Removing the whole group together cancels the opposing parts (KKBox XAI §3.4, §7).
- **Telco evidence.** The design largely avoided the problem: `TotalCharges` (r = 0.9996 with tenure × MonthlyCharges) was replaced by `ChargesDeviation`, chosen on the pre-registered tie rule *for explanation quality, not performance* (Telco validation §4.1). LR's Telco ranking matches the other models (top-5 identical across the primary three). The remaining correlated groups (Contract + tenure; the internet/services group) cause only modest order swaps (Telco XAI §6.3).
- **Practical rule** (both datasets): report LR attributions at the level of correlated groups, or reduce collinearity before fitting. Grouped permutation importance and grouped faithfulness are the safer readings for every model.

**Consistent across datasets:**
- SHAP top features are faithful.
- SHAP is stable to its seed.
- The background sample is the main source of SHAP variance.
- Correlated features share credit.
- Grouped readings are more reliable than individual ones.
- Direction is stable.

**Dataset-specific:**
- Agreement and stability are uniformly lower on KKBox: more features, rare binary states, more collinearity and very small probabilities. Output-scale agreement is also lower on KKBox (global τ 0.69–0.88 against 0.92–0.99), because most risks are near zero, where log-odds stretch small differences.
- LR's credit-splitting is severe only on KKBox.

---

## 7. Feature-importance patterns and dataset-specific behaviour

1. **Both datasets are dominated by "commitment" variables, not by satisfaction or usage.**
   - Telco: Contract (single-feature AUC 0.740) and tenure (0.735) lead every model.
   - KKBox: auto-renew status and the billing-cycle timing features lead.
   - Engagement-type information appears only as a block: Telco's services group, KKBox's 16 listening features, worth 0.08–0.18 PR-AUC together.
   - *Interpretation:* models trained on observational account data learn who is currently locked in, which is close to the outcome definition. That is useful for ranking but limits explanations as guides to *why* customers leave.
2. **KKBox's top features include non-actionable timing artefacts** (`days_to_expiry`, `days_since_last_txn`). They are mechanically linked (their sum is about the plan length). Permuting one alone can create impossible combinations, which may inflate single-feature permutation importance: the pair permuted together removes less PR-AUC than either alone, 0.034 against 0.073 and 0.064 (KKBox XAI §3.2).
3. **Population heterogeneity changes explanations on KKBox.**
   - Unseen users have larger attributions on 14 of the top 15 features, up to 13 times larger.
   - `last_txn_is_cancel` moves from rank 21 for seen users to rank 5 for unseen users (KKBox XAI §3.1).
   - Telco has no comparable subgroup structure (no returning customers).
4. **Explanations help diagnose model failure under drift (KKBox only).**
   - December's method-41 churners were explained exactly like loyal users: cosine 0.99 with stayers and −0.70 with ordinary churners.
   - This supports the reading that the spike came from outside the features.
   - The final model still treats method 41 as protective in February (mean SHAP −0.0096 against −0.0094 for the December-stage model).
   - The anomaly is therefore not presented as a churn driver (KKBox XAI §8).
5. **Rare but decisive states.** `last_txn_is_cancel` (KKBox) ranks about 11th by global SHAP but 2nd–4th by permutation importance. Mean |SHAP| rewards features that matter for everyone; PR-AUC-based importance rewards features that matter for the few churners. Telco has no such extreme rare state, so the two views diverge less.
6. **Glass-box shapes are informative in both datasets.**
   - EBM's term importance agrees with its SHAP ranking: τ 0.98 on Telco and 0.91 on KKBox (log-odds).
   - On KKBox, the EBM shapes show sharp thresholds: `days_to_expiry` ≤ 5 adds about +1.6 log-odds. These steps later make EBM's KKBox counterfactuals the most sensitive to a ±3-day timing shift (§8).

---

## 8. Counterfactual feasibility, validity, plausibility and actionability

### 8.1 Design comparison

| Element | Telco | KKBox |
|---|---|---|
| Eligible population | 463 test customers flagged by all three primary models (458 month-to-month) | 1,703 February users flagged by all three (598 seen, 1,105 unseen; 1,375 manual renewal, 250 cancelled, 78 auto-renew) |
| Exact enumeration | The 100 sampled customers × 3 configurations × 3 models | **All 1,703** × 2 configurations × 3 models |
| DiCE sample | 100 (35 from the XAI common set; all month-to-month) | 100 (24 from the XAI common set + 76 stratified) |
| Immutable | tenure, SeniorCitizen, gender, Partner, Dependents (plus non-actionable services) | 35 historical features (timing, counts, cancellation, all 19 listening, plan history); 2 excluded (plan days, list price) |
| Actionable | Contract upgrade; cheque → automatic payment; add the six internet add-ons at list price (MonthlyCharges recomputed) | Auto-renew 0 → 1; supported payment channel (≥ 20 users; **never 41**); C2: an observed discount |
| Derived features | MonthlyCharges from a price model; ChargesDeviation held fixed (recomputed in S1) | 9 recomputed exactly (`n_payment_methods` by rule, with alternatives) |
| Configurations | C1 (Contract may change), C2 (Contract fixed), S1 (ChargesDeviation recomputed) | C1 (renewal set-up), C2 (+ discount) |
| Runs | DiCE genetic seeds 0–2 + random; 5 CFs; 300 s timeout | Same |
| Queries | 3,600 records (3,000 run) | 2,400 records (1,800 run) |

Sources: Telco CF §1; KKBox CF §1, §3.

### 8.2 Feasibility (customer level, exact enumeration)

| | Telco | KKBox |
|---|---|---|
| Valid CF exists (CatBoost / EBM / LR) | C1: 100 / 97 / 99%; C2: 54 / 45 / 58% | C1: 74.0 / 75.8 / 74.0% (C2 identical) |
| Under all three models | C1 96%; C2 40% | 73.9% |
| Without the dominant lever | 40% (all three, Contract fixed) | Payment switch alone: 0.6 / 3.5 / 3.5% |
| Users with no solution | C1: 0 / 3 / 1 customers (all tenure ≤ 6) | 14.7% cancellers (immutable); 3.1% no supported set-up; 6.4–8.2% have alternatives but none is enough |
| Effect of the forbidden option | — | Allowing method 41: **0** extra solvable users |
| Effect of discounts or charges | S1 (charges recomputed): one EBM customer changes; conclusions unchanged | C2 discounts add no solvable user; they give price-only routes to 68–177 users |

Sources: Telco CF §2, §4, §9; KKBox CF §2, §5.

### 8.3 Validity, proximity, sparsity, robustness and plausibility (DiCE outputs)

| Criterion | Telco | KKBox |
|---|---|---|
| Validity (frozen model) | 100% of returned CFs | 100% |
| Feasible under all rules | 100% (10 rules) | 100% (10 rules) |
| Found in enumeration | 100% | 100% |
| Minimal | Genetic C1: 55 / 49 / 68%; random 35–45% | 99.6–100% |
| Sparsity (mean changes) | C1 genetic 1.86–2.25 | 1.87–1.93 action groups (≈ one coupled "set up auto-renew" action) |
| Margin ≥ 0.05 below threshold | C1 44–73%; C2 18–35% | 94.9–100% |
| Valid under the other two models | C1: CatBoost 45%, EBM 69%, LR 78% | 94.1–98.5% |
| Other robustness | ±$2.105 price band: 90–95% | All checks (models, n_methods rule, ±3-day timing, margin): 90.3–98.1% |
| kNN distance ratio (median) | C1 2.2; C2 1.9–2.1; Contract change at tenure ≤ 6: 3.5 | Genetic 2.19–2.26; random 2.03–2.05 |
| Support | Primary rule (≥ 10, same Contract, tenure ±3) always passes (min 14). Strict exact match: 79–83% of C1 CFs < 10; realistic rate 51 / 45 / 62% → 13 / 10 / 15% | Set-up support ≥ 20 built into feasibility. Median set-up support: genetic 283–699, random 12,877–14,634 |
| Seed-to-seed Jaccard | 0.89–0.96 | 0.54–0.64 |

Sources: Telco CF §5–8, §10; KKBox CF §7–8.

### 8.4 The auto-renew limitation (KKBox)

- **The label.** It is `is_churn = 0` iff a renewal follows within 30 days of expiry. An active auto-renew subscription renews automatically at expiry unless it is cancelled.
- **What the models learned.** Partly a *mechanical* association: auto-renew users are, almost by definition, those whose next renewal appears in the data.
- **What the counterfactual does.** One that "turns on auto-renew" mostly moves the user into that group. About 97% of DiCE proposals enable auto-renew, and once it is on, CatBoost scores the user at 0.023 whichever channel is chosen (worked example, user 33554).
- **What follows.** This is **not** evidence that persuading a user to enable auto-renew would retain an otherwise departing customer, who could still cancel. It is the strongest reason the KKBox counterfactuals must be read as model behaviour only (KKBox CF §12.1).
- **Telco analogue (interpretation only).** Telco's Contract lever is tied to tenure (association 0.675), and short-tenure customers on long contracts barely exist in training: profile support is 0 for most such counterfactuals (Telco CF §10). Whether a longer contract also reduces churn *by definition* cannot be determined, because the Telco label's definition is not documented in the project sources. The parallel with KKBox is that in both datasets the dominant lever is a **commitment state closely related to how the outcome is observed**, not a measure of satisfaction.

### 8.5 Lower typicality and the value of ordering by observed frequency

- **Telco.**
  - Counterfactuals are about 2.2 times further from their five nearest development customers than the original customers are.
  - For short-tenure Contract upgrades the ratio is 3.5, and exact profile support is 0 for 75–79% of them (tenure 0–6).
  - The model's low score for such profiles is an extrapolation.
- **KKBox.** Counterfactuals are 2.0–2.3 times further away. An auto-renew set-up attached to a manual-renewal history (for example, `auto_renew_share` = 1/n) is a rare 49-feature profile, even though the set-up itself is observed for at least 20 users.
- **Ordering by frequency.**
  - DiCE's genetic search treats all permitted payment codes as equally close. It therefore proposes rare channels (method 11: 35 users in total; 16: 267; 18: 396) as often as common ones.
  - Random search proposes common ones (40, 37, 31) with support in the thousands. For CatBoost and LR, the risk after enabling auto-renew is nearly identical across channels.
  - So, among model-equivalent options, **ordering the menu by observed set-up frequency** puts the best-supported, most plausible options first without changing validity.
  - The Telco analogue is to prefer minimal, well-supported Contract-fixed options where they exist.

### 8.6 Actionability

| Category | Telco | KKBox |
|---|---|---|
| Dominant action | Contract upgrade: a two-year contract alone works for 74 / 73 / 51 customers | Enable auto-renew (with a coupled channel switch): 2,063–2,097 CFs per model |
| Secondary actions | OnlineSecurity (12 / 6 / 15), PaymentMethod (6 / 2 / 12), TechSupport (9 / 4 / 9) as single changes | Payment switch only (0–72); discount only (14–28); auto-renew + discount (0–1) |
| Interpretability of actions | Named services and contract types | Payment codes are **anonymous**: "use method 16" names what the model favours, not a known channel |
| Cost of actions | Add-ons +$2.6 to +$9.7/month on average | Discounts at observed price points only (99 or 129 instead of 149) |

Sources: Telco CF §2, §5; KKBox CF §9.

**Consistent across datasets:**
- Counterfactuals concentrate on one commitment lever, and alternatives are much weaker.
- DiCE outputs are always valid and inside the enumerated space.
- Counterfactuals are about twice as atypical as the originals.
- No causal claim is possible.

**Dataset-specific:**
- **Telco:** Contract-dependence is extreme (41–52% of customers need it), and minimality is the binding realistic criterion. Cross-model transfer is weak, especially for CatBoost (45%).
- **KKBox:**
  - Feasibility is capped at about 74% by immutable cancellations and unsupported plans.
  - Counterfactuals are almost all minimal and transfer well across models (94–98%).
  - The label-mechanics problem is direct and documented.

---

## 9. DiCE compared with exhaustive and random search

| | Telco | KKBox |
|---|---|---|
| Size of action space | ≤ 576 scenarios (191 in C1 for a typical fibre customer) | ≤ 2 × 24 × (1 + discounts) per user |
| Enumeration | 182,616 scenario × model rows in 26 min | All 1,703 users in about 30 min (half of it the method-41 diagnostic); under 1 s per user |
| DiCE run time | Genetic median 5.3 s/query; random 2.1 s | Genetic 8–11 s; random 0.8–1.0 s |
| DiCE found valid (solvable queries) | 100% | 100% |
| Genetic reaches the true minimum | about 99% (enumeration has fewer changes in 1.0–1.4% of C1) | Enumeration has fewer action groups in 0–1.7% |
| Random reaches the true minimum | Misses in 17–28% of C1 queries | Misses in 0% |
| Share of minimal set-ups returned | Genetic C1 51–60%; random 36–39% | Genetic 57–61%; random 58–60% |
| Diversity | Random gives more diverse sets (Gower 0.110–0.123 vs 0.088–0.097) | Many equivalent channels; Jaccard across runs 0.37–0.64 |
| Plausibility difference | Random adds more paid add-ons (+$5.4 to +$6.4 vs +$2.6 to +$4.2/month) | Genetic proposes rarer channels (median support 283–699 vs 12,877–14,634) |
| Failure modes found | Pilot: genetic hangs when no valid scenario exists (fixed by the enumeration pre-check); `stopping_threshold` silently reset above 0.5 (fixed by rescaling) | Needs one continuous feature (a passive column was added); `randrange(0)` crash on one-member populations, 398 of 1,200 genetic queries (stream-identical shim; 431 rerun) |

Sources: Telco CF §3, §5, §7; Log 2026-11-15; KKBox CF §6–7, §10, §13.

**Reading:**
- **When the action space is small and discrete, enumeration is the stronger tool in both datasets.** It is complete, exact and cheap. In both studies it served as the oracle that confirmed every DiCE output.
- **DiCE's genetic search is better than random search on sparsity on Telco** (larger space with add-on bundles). **On KKBox the two are equivalent on sparsity**, and random search proposes better-supported options.
- **Neither DiCE method optimises risk or support.** Both stop once the threshold is crossed. Ranking the returned options by support, as §8.5 recommends, is a reporting step outside DiCE.
- **The library needed four interventions across the two studies.** Two were performance/output-identical patches or input adaptations; the other two were the threshold rescaling and the crash shim. These are reproducibility findings in their own right: unmodified dice_ml 0.12 would have silently used a wrong stopping threshold on Telco and crashed on a third of KKBox genetic queries.

---

## 10. Practical retention implications and limitations

### 10.1 What a retention team could defensibly take from these results

1. **Risk ranking works in both settings.** Top-10% targeting beats random targeting under every value assumption tested (Telco: 648 of 648 rows; KKBox: 108 of 108 per model and set).
   - Whether a campaign is *profitable* depends entirely on assumed offer cost and success rate:
     - KKBox net value is positive in only 15 of 108 February scenarios (cheap offers with s ≥ 20%).
     - Telco campaign value is negative in 74–76 of 648 rows.
   - These are scenarios. Neither dataset records offers or responses.
2. **Explanations are reliable enough to show *what the model uses*, with conditions:**
   - use SHAP (stable and faithful in both datasets) as the primary local explanation;
   - report grouped attributions for correlated features, and always for LR;
   - show LIME only with its R², and not at all on its own for KKBox-type data;
   - report the SHAP background size, because it is the main source of variation.
3. **Counterfactuals identify which lever the *model* responds to.** The answer in both datasets is a commitment lever (contract length or auto-renew). This is a hypothesis about where to test interventions, not an estimate of their effect.
   - On KKBox, the auto-renew lever is partly a restatement of the label.
   - Customers whose risk is driven by an immutable cancellation (14.7% of flagged KKBox users) are outside what a model-based recourse can address.
4. **Present option menus ordered by observed frequency, and flag low-support profiles.** Telco short-tenure Contract upgrades and KKBox rare channels are valid but weakly supported by the data.
5. **Monitor for drift (KKBox).** A single-channel event in one month can make a well-calibrated model rank a whole segment below chance. Explanations can detect this, but the features cannot anticipate it.

### 10.2 Limitations of the comparison

- **Different labels, prevalence and units** (§2). Only patterns are compared, never levels.
- **Different sizes:** confidence intervals are not equally informative. Telco's local results rest on 100 customers (27 churners); KKBox's on 120 users.
- **One frozen model per family and dataset; no retraining stability** (§6.1). Seed-to-seed variation in the *models* is unmeasured.
- **Explanations are of the models, not of customers.** No result in either dataset is causal. Associations may be confounded, and past offers were not randomised (specification).
- **Counterfactual action spaces were approved separately for each dataset** and differ in kind. Feasibility percentages answer "within this action space", not "in general".
- **Samples:** Telco CFs cover 100 of 463 eligible customers. KKBox enumeration covers all 1,703 eligible users, but DiCE only 100. KKBox is itself a 10% user sample (sample and full cohort rates within ±0.15 points; KKBox audit/Log).
- **Telco test-set exposure:** the test set was scored once before, by provisional legacy models. Disclosed, informed nothing (Telco test §6).
- **KKBox label uncertainty:** v2 provenance could understate churn by up to 0.36 points in Aug–Dec (KKBox target §6).

---

## 11. Research question and objective coverage

**Research question (specification):** *How reliably and consistently do post-hoc explainability methods (SHAP and LIME) explain customer churn predictions across different machine learning models and subscription datasets, and to what extent can these explanations support actionable and realistic customer retention strategies?*

**Answer supported by the evidence:**
- **Reliability and consistency.**
  - SHAP is faithful (top features beat random in both datasets) and stable to its own randomness.
  - Its consistency *across models* is high on a small, low-dimensional snapshot (mean τ 0.82) and moderate on a large, correlated behavioural panel (0.52), where LR's credit-splitting is the main outlier.
  - LIME agrees with SHAP on direction but much less on ranking. Its reliability depends on local fit, and on KKBox it is distorted by rare binary states.
- **Actionability.**
  - Explanations and counterfactuals consistently point to one commitment lever per dataset.
  - Under strict feasibility constraints, valid model-based scenarios exist for most flagged customers (Telco 96%, KKBox 73.9% under all three models). They are robust across models on KKBox and less so on Telco.
  - Their realism is limited: lower typicality, sparse exact-match support for some profiles, anonymous KKBox channels, and on KKBox a lever entangled with the label definition.
  - They support *hypotheses* for retention experiments, not retention strategies with known effects.

| Objective (spec) | Status | Evidence | Gap |
|---|---|---|---|
| 1. Literature review on churn prediction and XAI reliability | Drafted in dissertation Ch. 3 from the specification's sources | Spec references | Needs expansion and verification by the author (dissertation checklist) |
| 2. Prepare both datasets; define churn; features; leakage-safe splits | **Met** | Telco audit/validation; KKBox audit, target, features (L1–L10 leakage tests) | — |
| 3. Train and compare baseline, black-box and interpretable models on performance, calibration and profit | **Met** | Telco validation/test; KKBox modelling | Profit is hypothetical by design |
| 4a. SHAP, LIME and EBM explanations: stability, agreement, faithfulness | **Met, with one deviation** | Telco XAI; KKBox XAI | G1: no model-retraining stability |
| 4b. Counterfactual retention actions within the limits of historical data | **Met for validity, plausibility, robustness; partly for value** | Telco CF; KKBox CF | G2: no per-counterfactual profit criterion; G3: strategies are grouped by action type only |
| 5a. Streamlit prototype | **Not met** | `app.py` is a legacy placeholder that loads the superseded provisional Telco models; it has not been rebuilt or tested | G4 |
| 5b. Critical evaluation, limitations, ethics | Drafted in dissertation Ch. 9–10 | This report | G5: the planned Telco fairness check was not carried out |

### 11.1 Gaps the existing evidence cannot support

| ID | Gap | Why it matters | What would close it |
|---|---|---|---|
| G1 | **Stability under model retraining** (seeds, bootstrap refits), as the specification planned, was not run for either dataset | Explanation instability caused by the *training* process is unmeasured; cross-family agreement is only a proxy | Refit each primary model with several seeds and bootstrap samples (cheap for Telco; for KKBox, a subsample or a reduced EBM) and repeat the global SHAP rankings |
| G2 | **Estimated value of counterfactual actions** (profit across offer costs and success rates), listed in the specification's usefulness criteria, was not computed | The usefulness assessment rests on validity, plausibility and robustness only | Attach the existing value grids to counterfactual-eligible customers; it remains scenario-only |
| G3 | **Grouping counterfactuals into "a few retention strategies"** was done only as action categories | Strategy-level summaries for a manager are missing | A descriptive grouping of the minimal change sets |
| G4 | **Streamlit dashboard not implemented or tested** | Objective 5 is not met | Build on the frozen models and saved explanations; must not be claimed as complete |
| G5 | **Telco fairness check** (gender, SeniorCitizen), planned under Ethics and noted as pending in Telco XAI §9, was not carried out | The ethics section cannot report it | Group-wise metrics and explanation comparison on the frozen Telco test predictions |
| G6 | **Telco churn-label definition** is not documented in the project sources | The Contract-lever analogy to KKBox (§8.4) stays an interpretation | Cite the dataset documentation, or state it as unknown |
| G7 | **No causal or uplift evidence** in either dataset | Retention effects cannot be estimated | A/B test or uplift modelling (outside scope) |
| G8 | **Cross-dataset statistical tests** were not run: comparisons here are descriptive (ranges side by side) | Differences such as τ 0.82 vs 0.52 have no formal CI for the difference | Not needed for the conclusions drawn; noted for transparency |
| G9 | **LIME R² summaries differ** (mean for Telco, median for KKBox) | Direct comparison is approximate | Recompute one summary from the saved LIME outputs (a read-only analysis) |

---

*No experiment was rerun for this report. No model, prediction, dataset or existing report was modified.*
