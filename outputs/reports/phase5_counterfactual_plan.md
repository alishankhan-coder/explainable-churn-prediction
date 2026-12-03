# Phase 5 Plan: DiCE Counterfactuals on the Frozen Telco Models

**Date:** 2026-11-15
**Status:** 🟡 **proposal awaiting approval. No counterfactual has been generated.**
**Approval basis so far:** "Phase 4 has been reviewed and approved. Proceed with Phase 5" (2026-11-15). That message fixed the five immutable demographic and tenure features and asked for this plan before any full experiment.
**Inputs:** the frozen CatBoost, EBM and LR pipelines, the frozen calibrators and the thresholds from Step 5. They are only loaded and scored; nothing is refit. Everything stays local, with no commits.

Facts checked for this plan (read-only; no counterfactuals were run):
- `dice_ml` 0.12 is installed.
- §2 gives the price structure, §5 the eligible customers and §6 the Contract–tenure association.

---

## 1. Feature roles

The models use 19 features. `customerID` and `TotalCharges` are not model inputs. They are carried alongside the data and never changed.

### 1.1 Immutable (DiCE may never change them)

| Feature | Type | Reason |
|---|---|---|
| tenure | continuous (0–72 months) | Fixed by decision. It is history and cannot be changed by an offer. |
| SeniorCitizen | binary | Fixed by instruction; demographic. |
| gender | binary | Fixed by instruction; demographic. |
| Partner | binary | Fixed by instruction; household. |
| Dependents | binary | Fixed by instruction; household. |
| PhoneService | binary | The core product holding. Adding or removing a phone line is a different product sale, not a retention offer. |
| MultipleLines | categorical (3) | An extra line is an upsell, not a retention lever. It also depends on PhoneService. |
| InternetService | categorical (3: DSL, Fiber optic, No) | Depends on infrastructure and availability. "Downgrade fibre to DSL" is a classic implausible counterfactual: it exploits the observational link between fibre and churn and is not an offer. |
| PaperlessBilling | binary | "Switch back to paper bills" is not a retention intervention. The model's preference for paper billing reflects who uses it (correlation), not something an offer can change. |
| `customerID`, `TotalCharges` (history) | identifier / historical aggregate | Preserved as instructed. |

### 1.2 Mutable, with the transitions allowed for each customer

DiCE accepts a set of allowed values per query. Each customer's allowed set is built from their current value, so only the transitions below are possible.

| Feature | Type | Allowed transitions | Retention intervention it represents |
|---|---|---|---|
| Contract | categorical (ordered) | Month-to-month → One year or Two year; One year → Two year. **No downgrades.** | Offer a longer contract (usually with an incentive). |
| PaymentMethod | categorical (4) | Electronic check or Mailed check → Bank transfer (automatic) or Credit card (automatic). Customers already on automatic payment are fixed. | Autopay enrolment incentive. |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport | categorical (3) | **No → Yes only**, and only if InternetService ≠ No. "No internet service" is never changed. | Add-on offer or trial. |
| StreamingTV, StreamingMovies | categorical (3) | As above: No → Yes only, internet customers only. | Content add-on offer. |

The add-ons are never removed. Removing services to lower the price is not proposed as a retention action.

### 1.3 Derived (recomputed, never chosen by DiCE)

| Feature | Rule |
|---|---|
| MonthlyCharges | **Original value + the list-price difference caused by the changed services** (§2). The customer's own deviation from list price is kept. |
| ChargesDeviation (= TotalCharges − tenure × MonthlyCharges) | **Decision D5.1 below.** |

## 2. Price-consistency layer

MonthlyCharges is almost exactly a price list. A linear model on the service dummies (train + val, 5-fold CV) gives R² = **0.9988**, MAE $0.78 and 95th-percentile error $2.11. The fitted prices are:
- base $35.0;
- phone +$10.0; multiple lines +$5.0; fibre +$25.0 (no-internet −$3.6);
- security, backup, protection and support about +$5.0 each;
- TV and movies about +$10.0 each.

Contract and payment method add nothing to price.

Because of this, DiCE must not move MonthlyCharges freely: a lower bill without fewer services would be an unmodelled discount (D5.3). Instead, a wrapper sits around each frozen pipeline:
1. DiCE proposes changes to the mutable features only.
2. The wrapper recomputes MonthlyCharges (and ChargesDeviation per D5.1) from the original row and the service changes.
3. It scores with the frozen pipeline.
4. **Every returned counterfactual is rebuilt and re-scored independently** with the untouched pipeline. That rebuilt row is the one stored and evaluated.

## 3. DiCE configuration

| Setting | Value | Reason |
|---|---|---|
| Interface | `dice_ml.Data` built on train + val (5,634 rows); `continuous_features` = tenure, MonthlyCharges, ChargesDeviation; the 16 categorical/binary features declared as categorical with their exact training levels (SeniorCitizen as the strings "0"/"1") | Correct feature types; DiCE draws values only from observed levels. |
| Model | `dice_ml.Model(backend="sklearn")` wrapping the consistency layer and frozen pipeline | Model-agnostic, so it is identical for all three models. |
| Decision rule | The wrapper returns p′ = σ(logit(p_dec) − logit(t)). p_dec is CatBoost's **Platt-calibrated** probability, or the raw probability for EBM and LR. t is the frozen threshold (CatBoost 0.3247, EBM 0.2951, LR 0.3342). Then `stopping_threshold = 0.5` | **DiCE 0.12 silently resets any stopping threshold above 0.5 to 0.25 for target class 0** (`explainer_base.py:673`). Rescaling makes p′ ≤ 0.5 ⇔ p_dec ≤ t exactly. Validity is then re-checked strictly (p_dec < t) on the frozen pipeline. |
| Target | `desired_class = 0` ("not flagged as churn risk") | |
| Primary method | `method="genetic"`, `total_CFs = 5`, default proximity/sparsity/diversity weights, `posthoc_sparsity_param = 0.1`, seeds 0, 1, 2 | Handles mixed categorical data and the per-query constraints; several diverse options per customer. |
| Comparison method | `method="random"`, same constraints, seed 0 | Checks robustness to the search method. |
| Constraints | `features_to_vary` = the mutable list (§1.2) minus anything frozen for that customer; `permitted_range` = the per-customer transition sets | |
| Time limit | Each query runs in a worker with a 300 s timeout. A timeout is recorded as a failure, never dropped. | |

### 3.1 Two experimental configurations

| Config | Mutable features | Purpose |
|---|---|---|
| **C1, full actionable set** | Contract + PaymentMethod + 6 add-ons | The main result. |
| **C2, Contract fixed** | PaymentMethod + 6 add-ons | Shows whether non-contract levers alone can move the prediction. This directly addresses the Contract–tenure issue (§6). |

## 4. Constraints and feasibility rules (all re-checked independently after generation)

1. No immutable or derived feature differs from its original value, apart from the derived recomputation.
2. Every categorical value is one of the observed training levels. Contract, PaymentMethod and add-on changes follow only the allowed transitions (§1.2).
3. **Logical consistency.**
   - "No internet service" appears in all six add-ons if and only if InternetService = No.
   - "No phone service" appears in MultipleLines if and only if PhoneService = No.
   - Both hold by construction, since those features are immutable; they are checked anyway.
4. MonthlyCharges equals the recomputed list price, and stays within the training range [$18.40, $118.75]. Any counterfactual outside the range is flagged, not clipped.
5. A counterfactual identical to the original, or a duplicate of another for the same customer, is removed and the removal is counted.

Any counterfactual that fails a rule is **reported as infeasible**, not silently filtered out.

## 5. Customer sample

- **Eligible:** test customers flagged by **all three** primary models at their frozen thresholds. There are **463** (259 actual churners). They are 458 month-to-month and 5 one-year customers; 371 fibre and 92 DSL; 302 pay by electronic check.
- **Sample (n = 100, identical for the three models and both configurations):**
  - **All 35 eligible customers from Phase 4's common 100.** This links each counterfactual to that customer's SHAP and LIME explanations. It includes the two showcase customers who are flagged: 1069-XAIEM (highest-risk churner) and 4927-WWOOZ (highest-risk non-churner).
  - **65 more drawn from the remaining 428** eligible customers, stratified by actual churn, InternetService and PaymentMethod group (electronic check / mailed check / automatic), with seed 42.
  - The sample is written to `design.json` before any generation.
- **Not included:**
  - **Customers flagged by only one or two models (96).** A counterfactual only makes sense where the model flags the customer. These could be a later exploratory set if wanted.
  - **The two other showcase customers** (lowest-risk churner, borderline). They are not flagged by all three models, so there is no counterfactual to generate.
- Because nearly all eligible customers are on month-to-month contracts, **results describe month-to-month customers**. The 5 one-year customers are reported separately rather than averaged in.

## 6. Contract and tenure: why C2 and a support check are needed

- **They are strongly associated** in the training data (correlation ratio 0.675; one correlated group in Phase 4). Median tenure is 12 months on month-to-month, 44 on one-year and 64 on two-year contracts.
- **Long contracts at short tenure are rare.** Only **48 of 5,634** train + val customers have a one-year or two-year contract with tenure ≤ 6 months.
- **This creates an extrapolation risk.** A counterfactual moving a 3-month month-to-month customer to a two-year contract places them where the models have almost no data. There the predicted drop in risk partly reflects what long-contract customers were like, for example their long tenure, not what a contract change would do. Phase 4 showed Contract and tenure share credit (report §7.2).
- **How the plan addresses this:**
  - **C2** shows what remains possible without Contract.
  - **The plausibility metrics (§7) include a Contract × tenure support count** for each counterfactual.
  - **Reporting language:** "under model M, this customer would no longer be flagged if their record showed a two-year contract". Never "a two-year contract would retain this customer".

## 7. Evaluation metrics

All metrics are per model × configuration × method, with bootstrap 95% CIs over customers where relevant.

| Property | Metric |
|---|---|
| **Generation outcome (failures reported)** | Per customer: *success* (5 valid), *partial* (1–4), *failed* (0 valid), *timeout*, *error*. Failure rates are broken down by contract, internet type and initial risk. Failed customers stay in every denominator. |
| **Validity** | Share of counterfactuals with p_dec < t on the frozen pipeline after rebuild. Share of customers with ≥ 1 valid counterfactual. **Margin:** t − p_dec, and the share with margin ≥ 0.05, since a counterfactual just below the threshold is fragile. |
| **Proximity** | Gower distance to the original over the 19 features (categorical mismatch 0/1; continuous range-normalised). ΔMonthlyCharges in $. |
| **Sparsity** | Number of changed actionable features (mean and distribution); share of single-change counterfactuals. Derived changes are not counted as extra changes. |
| **Plausibility** | (a) Constraint checks §4 (expected 100%; verified). (b) **Neighbourhood distance:** mean Gower distance to the 5 nearest train + val customers, as a ratio to the original customer's (> 1 = moving into sparser regions). (c) **Contract × tenure support:** train + val customers with the counterfactual's contract and tenure within ±3 months (flagged below 10). (d) Share inside the observed MonthlyCharges range. |
| **Diversity** | Mean pairwise Gower distance among each customer's counterfactuals; number of distinct sets of changed features. |
| **Robustness** | (a) **Cross-model validity:** a counterfactual generated for model A, scored by B and C at their frozen thresholds. (b) **Seed stability:** across the 3 genetic seeds, Jaccard overlap of the changed-feature sets and the share of customers whose minimal counterfactual uses the same features. (c) **Method stability:** genetic vs random, the same comparisons. (d) **Price-error robustness:** each valid counterfactual re-scored after perturbing MonthlyCharges by ±$2.11 (the price model's 95th-percentile error); share still valid. |
| **Cross-model consistency** | Per customer, Jaccard similarity of the most frequently changed features across the three models. Agreement on the sparsest valid counterfactual. Share of customers for whom all three models need a Contract change (C1), and for whom C2 succeeds for all, some or none of the models. |

## 8. Outputs, preservation and tests

- **Code:** new package `src/cf_telco/` (config, consistency layer, generation, metrics, figures); nothing existing is edited.
- **Outputs:** `outputs/cf/telco/` and `outputs/figures/cf_telco/`; report `outputs/reports/telco_counterfactual_report.md`.
- **Freeze checks:** SHA-256 of the frozen artefacts re-checked before and after the run.
- **Tests (written before the run):**
  - the consistency layer reproduces each training customer's own MonthlyCharges to within the price-model error when nothing changes;
  - the threshold rescaling is exact at p = t;
  - a constraint-violating row is detected;
  - transitions are enforced;
  - failures are recorded rather than dropped.
- **Pilot:** 3 customers × 3 models × C1, genetic, seed 0. Checks timing and that nothing errors before the full run. The pilot results are reported only as timing and errors, not as findings.
- **Expected run time:** to be measured in the pilot. Roughly 100 customers × 3 models × 2 configurations × 4 generation runs ≈ 2,400 queries, an estimated 1–4 h on 6 workers. If the pilot is far slower, the plan is reviewed before the full run.

## 9. Decisions needed

| ID | Question | Recommendation |
|---|---|---|
| D5.1 | When services change, does ChargesDeviation (a) **stay fixed** (history treated as unchanged), or (b) get **recomputed** with TotalCharges fixed? | **(a) as primary, (b) as sensitivity.** Under (b), a $5 add-on for a 30-month customer moves ChargesDeviation by −$150. The model would then read the offer as a billing anomaly, which is an artifact of the formula. |
| D5.2 | Are added add-ons charged at list price, or complimentary (bill unchanged)? | **List price as primary.** The models never saw free add-ons. A complimentary variant can be a sensitivity analysis if wanted. |
| D5.3 | Is a price discount allowed as a lever (e.g., MonthlyCharges up to 20% lower)? | **Not in the primary analysis.** Price response is causal and unknown, and a discount is not identifiable in these data. It could be an optional, clearly labelled sensitivity configuration. |
| D5.4 | Are InternetService, PhoneService, MultipleLines and PaperlessBilling immutable (§1.1)? | **Yes**, for the reasons given. |
| D5.5 | Run C2 (Contract fixed) alongside C1? | **Yes.** It is the main safeguard for the Contract–tenure question. |
| D5.6 | Sample of 100 (§5)? | **Yes.** |
