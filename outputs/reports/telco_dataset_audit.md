# IBM Telco Customer Churn — Dataset Audit

- **Date:** 2026-11-11
- **Script:** `python -m src.audit.telco_audit`, which is read-only.
- **Machine output:** `outputs/reports/audit_data/telco_audit.json`
- **Safety check:** MD5 checksums of `telco_train.csv`, `telco_test.csv` and `telco_model_metrics.csv` were verified as unchanged after the audit. No models were retrained.

## 1. Raw file

`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`: 977,501 bytes, 7,043 rows × 21 columns.

| Check | Result |
|---|---|
| Identifier | `customerID`: 7,043 unique values, 0 duplicates |
| Target | `Churn` Yes/No. Yes = 1,869 (**26.54%**), No = 5,174. Imbalance is 2.77 negatives per positive |
| Numeric | `SeniorCitizen` (0/1), `tenure` (0–72 months), `MonthlyCharges` (18.25–118.75) |
| Text that should be numeric | `TotalCharges` is stored as text and has **11 blank strings**. All 11 rows have `tenure = 0` |
| NaN (as parsed) | 0. The only missing values are the 11 blanks above |
| Exact duplicate rows | 0 including the ID; **22 when the ID is excluded** |
| Categorical levels | 15 text columns. Service columns include the levels "No internet service" and "No phone service", which are structurally determined by `InternetService`/`PhoneService` |

Interpretation:
- **Blank `TotalCharges`:** these are customers in their first month who have not been billed yet. Imputing 0 is logically justified, and the existing pipeline already does this. They are not missing at random.
- **The 22 ID-less duplicates:** Keeping them is recommended, as they are genuinely distinct customers. Seven of the cross-split matches have opposite churn labels (§3), which shows these are different people rather than copied records.

## 2. Existing processed split

Produced by `src/prepare_telco.py`: an 80/20 split, stratified on `Churn`, with seed 42.

| | Rows | Features | Churn = 1 | Churn rate | NaN | Duplicate rows |
|---|---|---|---|---|---|---|
| train | 5,634 | 19 | 1,495 | 26.535% | 0 | 15 |
| test | 1,409 | 19 | 374 | 26.544% | 0 | 0 |

- `customerID` has been removed and `TotalCharges` is numeric.
- **Reproducibility: confirmed.** Re-running the split logic in memory produces frames identical to both saved CSVs (`DataFrame.equals` is True for both).
- **No validation split exists.** All model choices so far were made without one.

## 3. Leakage screening

| Check | Result | Verdict |
|---|---|---|
| ID column in the features | absent | OK |
| Post-outcome variables | none. The data is a single snapshot, and no columns describe what happened after churn | OK |
| Highest single-feature AUC (train) | Contract 0.740, tenure 0.735, OnlineSecurity 0.708 | No feature is suspiciously predictive (all < 0.75) |
| Test rows whose feature vector also appears in train | 13 (0.9% of test). 7 of the matched pairs have conflicting labels | Duplicate customer profiles, not copied records. Acceptable; documented |
| `TotalCharges` vs `tenure × MonthlyCharges` | Pearson r = **0.9996** | Not target leakage, but near-perfect collinearity (see below) |
| `tenure` vs `TotalCharges` | r = 0.83 | Collinear |

**Collinearity matters for this project.** SHAP and LIME attributions, and permutation importance, are split unpredictably between near-duplicate features. This can show up as instability or disagreement between explanation methods that is an artefact of the data rather than of the method. For the explanation experiments, Phase 2 should consider one of the following:
- (a) drop `TotalCharges`;
- (b) replace it with the derived feature `TotalCharges − tenure × MonthlyCharges`;
- (c) keep it and explicitly analyse grouped attributions.

## 4. Group structure (train), relevant to fairness

| Group | Churn rate |
|---|---|
| Female / Male | 26.6% / 26.4% |
| SeniorCitizen 0 / 1 | 23.7% / **41.1%** (16% of customers are seniors) |
| Contract: month-to-month / one year / two year | 42.8% / 11.1% / 2.9% |
| Internet: Fiber / DSL / None | 42.1% / 18.7% / 7.3% |
| Electronic check / other payment methods | 45.7% / 14.9–19.3% |

## 5. Existing saved models (reloaded, not retrained)

All six `outputs/*_telco.joblib` files load without version warnings. Their recomputed test metrics match `outputs/telco_model_metrics.csv` **exactly** (maximum absolute difference 0.0).

| Model | Class weighting | ROC-AUC | PR-AUC | F1@0.5 | Brier | Recall@top10% | Mean p̂ (true rate 0.265) |
|---|---|---|---|---|---|---|---|
| EBM | none | 0.8445 | 0.6638 | 0.594 | 0.1357 | 0.286 | 0.267 |
| CatBoost | none | 0.8441 | 0.6614 | 0.588 | 0.1362 | 0.289 | 0.265 |
| XGBoost | none | 0.8429 | 0.6592 | 0.585 | 0.1365 | 0.291 | 0.265 |
| Logistic Reg. | balanced | 0.8416 | 0.6327 | 0.614 | 0.1687 | 0.286 | **0.416** |
| LightGBM | balanced | 0.8341 | 0.6468 | 0.622 | 0.1608 | 0.283 | **0.372** |
| Decision Tree | balanced | 0.8318 | 0.6185 | 0.621 | 0.1688 | 0.267 | **0.408** |

Findings:
1. **Class weighting is inconsistent.** The models with `balanced` weighting overestimate churn probability (mean p̂ 0.37–0.42 vs 0.265). That explains their worse Brier scores and better F1 at the fixed 0.5 threshold. The models are therefore not comparable on calibration or F1.
2. **The profit column is wrong.** It is 3,525 for every model, calculated as `141 × (0.15×300 − 20)`, and never uses labels or probabilities.
3. **Recall@top10% has a hard ceiling.** The top 10% holds k = 141 customers, so recall cannot exceed 141 / 374 = **0.377**. The models identify 100–109 churners among their top 141 (precision@10% ≈ 0.71–0.77). Precision@10% and lift should be reported alongside recall.
4. These metrics come from untuned single fits evaluated once on the test set. They are **provisional** and should not appear in the dissertation as final results.

## 6. Conclusion

The Telco data is clean and small, and the existing split is exactly reproducible. No target leakage was detected. The work still needed is:
- a validation split (or CV-only tuning);
- consistent imbalance handling;
- a correct profit function;
- a documented decision on the `TotalCharges` collinearity.

All of these are planned in `phase_1_implementation_plan.md`.
