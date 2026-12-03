# Phase 5 Pilot: DiCE Counterfactuals on Three Customers

**Date:** 2026-11-15
**Status:** pilot complete. **The full 100-customer experiment has NOT been started** (the code refuses without `--confirm-full`).
**Approval basis:** "Phase 5 — Approval to Implement DiCE Counterfactuals" (2026-11-15): decisions D5.1–D5.6, implementation, unit tests and a three-customer pilot, then stop.
**Plan:** `phase5_counterfactual_plan.md`. **Code:** `src/cf_telco/`. **Pilot outputs:** `outputs/cf/telco/pilot/`.

> Counterfactuals here are hypothetical model scenarios: "under model M, this record would no longer be flagged if it showed X". They do not show that offering X would prevent churn. Nothing below is a causal claim.

---

## 1. Summary

- **Implementation and tests:**
  - **21 new tests, 151/151 pass overall.** The tests cover immutable features, one-direction changes, add-on eligibility, derived MonthlyCharges, both ChargesDeviation rules, threshold rescaling, re-scoring on the frozen pipelines, support counts, failures and denominators.
  - **Frozen artefacts:** 17 SHA-256 hashes verified before and after the run.
- **Pilot:** 3 customers × 3 models × 3 configurations (C1, C2 and sensitivity S1) × 4 runs (genetic seeds 0–2, random) = **108 queries**, run in 26 min on 6 workers.
- **Every returned counterfactual (342 rows) is valid on the frozen pipeline and passes every feasibility rule.** No immutable feature changed, no contract was downgraded, no add-on was removed or given to a customer without internet, and MonthlyCharges was always the recomputed list price.
- **Main finding: Contract dominates.**
  - For the two higher-risk customers, **no valid scenario exists without a Contract change** (C2), for all three models. This was confirmed by exhaustively scoring every allowed scenario.
  - Only the customer just above threshold (0410-IPFTY) can be moved below it by one add-on.
- **Failures (32 of 108 queries: 24 timeouts, 8 "none returned") are all genuine infeasibility.** DiCE's genetic search hangs (300 s timeout) when no valid scenario exists, and the random search reports "no counterfactuals found". All are kept in the denominators.
- **Problems found that matter for the full run** (§6):
  1. About half of DiCE's distinct change sets contain a **redundant paid add-on** (e.g., + StreamingTV $9.96 on top of a Contract change that works alone).
  2. **The highest-risk customer has tenure 1 month.** Their only valid scenarios are a two-year contract plus autopay plus 2–4 add-ons (+$10–20 per month). Only 18 training customers are on a two-year contract at a similar tenure.
  3. The sensitivity rule S1 pushes one counterfactual's ChargesDeviation outside its training range.
  4. Many LR counterfactuals sit only just below the threshold.
- **Proposed changes before the full run** are in §8: an exact feasibility pre-check, a minimality metric, a range check for S1, and a realistic-candidate rule that excludes redundant changes.

## 2. What was implemented

| Module | Role |
|---|---|
| `config.py` | Approved roles (immutable / mutable / derived), configurations C1, C2 and S1, DiCE settings, sample and evaluation constants |
| `features.py` | Per-customer allowed transitions; price-consistency layer (MonthlyCharges = original + list-price change of added add-ons; ChargesDeviation fixed or recomputed); independent rule checker (10 rules) |
| `models.py` | Frozen decision function (pipeline → frozen calibrator, flagged if p ≥ t); threshold rescaling for DiCE; DiCE wrapper (rebuilds derived features for candidate rows only; prediction cache) |
| `dice_patch.py` | Performance-only vectorised `label_decode` for DiCE's genetic method; a test shows identical output to the original |
| `design.py` | Customer sample (no test outcomes used) |
| `generate.py` | One record per query; process pool with a hard per-query timeout; statuses returned / none_returned / no_actionable_features / timeout / error |
| `evaluate.py` | Re-scoring on the frozen pipelines, all metrics, outcome tables, seed/method robustness, cross-model consistency |
| `run.py` | Stages design / pilot / full (full is locked); SHA-256 freeze check before and after |

**Price model** (train + val, CV R² 0.999, MAE $0.78, 95th-percentile error $2.11): OnlineSecurity +$5.04, OnlineBackup +$4.96, DeviceProtection +$5.03, TechSupport +$5.05, StreamingTV +$9.96, StreamingMovies +$9.95.

**Threshold handling.**
- DiCE 0.12 silently turns any stopping threshold above 0.5 into 0.25 for class 0.
- The wrapper therefore gives DiCE p′ = σ(logit p − logit t), so that 0.5 corresponds to the frozen threshold.
- Tests confirm that p < t ⇔ p′ < 0.5, and that the thresholds and stored predictions are unchanged.
- **All reported validity uses p from the frozen pipeline with the strict rule p < t.**

### 2.1 Engineering issues found and fixed during implementation (before the pilot)

1. **Speed.** The first genetic query (LR) took 230 s.
   - Profiling showed about 52% of the time in DiCE's per-value `LabelEncoder.inverse_transform` and about 24% in pandas row assignment in the wrapper.
   - Fix: vectorised decode (identical output, tested) plus column-wise numpy and a prediction cache keyed by the full row.
   - Result: 230 s → 52 s for LR and about 10 s for CatBoost and EBM. The same 4 counterfactuals were returned before and after.
2. **Timeout clock.** The timeout first started when a task was handed to a worker, so Windows process start-up counted as query time (the pool test caught this). It now starts when the worker reports that it has begun the task. One-off explainer set-up (0.0–2.4 s) is recorded separately.
3. **DiCE rounds continuous values** to 2 decimal places, e.g., −9.150000000000091 → −9.15. Candidate detection in the wrapper uses a half-cent tolerance; rows are always rebuilt from the original's exact values.
4. **A test bug of mine:** duplicate index labels made a test row-edit append a row instead of editing it. Fixed in the test; the wrapper was correct.

## 3. Sample (fixed before any counterfactual; no test outcomes used)

- **Eligible:** 463 test customers flagged by all three primary models at their frozen thresholds (458 month-to-month, 5 one-year).
- **Sample of 100:**
  - **35 from the Phase 4 common set.** Disclosure: that set was originally drawn stratified by the test label for Phase 4; the dependence is inherited, and no outcome is used here.
  - **65 drawn** from the other 428 eligible customers, stratified by InternetService × payment group, seed 42.
- **Composition:** **100% month-to-month** (none of the 5 one-year customers was drawn); 80 fibre and 20 DSL; payment 66 electronic check, 14 mailed check, 20 automatic.
- **Conclusions apply to this high-risk, month-to-month, mostly fibre group**, not to the whole customer base (test set: 55% month-to-month).
- **Pilot customers** were chosen by risk only, at the lowest, median and highest mean margin over the three models:

| Customer | Tenure | Internet | Payment | Add-ons already | p (CatBoost / EBM / LR) | Thresholds |
|---|---|---|---|---|---|---|
| 0410-IPFTY | 31 | Fibre | Bank transfer (auto) | OnlineBackup, StreamingMovies | 0.349 / 0.304 / 0.406 | 0.325 / 0.295 / 0.334 |
| 4647-MUZON | 18 | Fibre | Credit card (auto) | DeviceProtection, StreamingTV, StreamingMovies | 0.532 / 0.551 / 0.583 | |
| 1069-XAIEM | 1 | Fibre | Electronic check | StreamingMovies | 0.901 / 0.900 / 0.816 | |

## 4. Generation outcomes (all 108 queries in the denominator)

| Model | Config | success | partial | failed | timeout | share with ≥ 1 valid counterfactual |
|---|---|---|---|---|---|---|
| CatBoost | C1 | 8 | 4 | 0 | 0 | 1.00 |
| CatBoost | C2 | 4 | 0 | 2 | 6 | 0.33 |
| CatBoost | S1 | 8 | 4 | 0 | 0 | 1.00 |
| EBM | C1 | 8 | 0 | 1 | 3 | 0.67 |
| EBM | C2 | 4 | 0 | 2 | 6 | 0.33 |
| EBM | S1 | 8 | 0 | 1 | 3 | 0.67 |
| LR | C1 | 8 | 4 | 0 | 0 | 1.00 |
| LR | C2 | 4 | 0 | 2 | 6 | 0.33 |
| LR | S1 | 8 | 4 | 0 | 0 | 1.00 |

Counts combine the 3 genetic and 1 random run per customer. "Partial" means fewer than 5 distinct valid counterfactuals; with 1–2 allowed changes there are often fewer than 5 possible. There were no errors and no customers without actionable features.

**Every failure and timeout is genuine infeasibility.** Scoring all allowed scenarios (24–288 per customer in C1, 8–96 in C2) on the frozen pipelines shows no valid scenario exists in exactly those cells:
- **4647-MUZON, C2:** best attainable p is 0.37 / 0.36 / 0.37 against thresholds of about 0.30–0.33.
- **1069-XAIEM, C2:** best p is 0.71 / 0.74 / 0.54.
- **1069-XAIEM, C1, EBM:** best p is 0.360 against a threshold of 0.295, even with a two-year contract, autopay and every add-on.

DiCE's genetic search never finishes in these cases, because it looks for valid starting points indefinitely.

**Timing (completed queries):**
- Genetic: CatBoost mean 34 s (median 12 s, max 116 s), EBM 7 s, LR 24 s.
- Random: 4–6 s.

## 5. Quality of the generated counterfactuals (valid and feasible rows)

| Model | Config | n | Changes (mean) | Single-change share | Contract changed | Margin (mean) | Margin ≥ 0.05 | kNN distance ratio | Valid under all 3 models | Price-error robust |
|---|---|---|---|---|---|---|---|---|---|---|
| CatBoost | C1 | 47 | 1.85 | 0.45 | 0.81 | 0.100 | 0.70 | 2.07 | 0.53 | 0.85 |
| CatBoost | C2 | 20 | 1.60 | 0.40 | 0 | 0.073 | 1.00 | 1.17 | 1.00 | 1.00 |
| EBM | C1 | 40 | 1.48 | 0.53 | 0.73 | 0.098 | 0.83 | 1.37 | 0.83 | 0.83 |
| EBM | C2 | 20 | 1.45 | 0.55 | 0 | 0.065 | 0.80 | 1.15 | 0.80 | 0.80 |
| LR | C1 | 54 | 2.74 | 0.26 | 0.83 | 0.042 | **0.39** | 2.43 | 0.74 | 0.94 |
| LR | C2 | 20 | 1.60 | 0.40 | 0 | 0.031 | **0.20** | 1.17 | 1.00 | 1.00 |

C2 rows all come from one customer, 0410-IPFTY.

- **Proximity:** mean Gower distance 0.08–0.15, i.e. 1.5–2.7 of 19 features changed. MonthlyCharges rises by $4–9 on average, because added add-ons are charged at list price.
- **Plausibility:**
  - The kNN distance ratio is about 2 for C1 versus 1.15–1.17 for C2. **Contract changes move customers into regions about twice as far from their nearest real training customers.** This is the Contract–tenure association made visible.
  - Contract × tenure support was ≥ 10 for every counterfactual (minimum 18), so the pre-specified realistic-candidate rule passed everything. It does not discriminate on these three customers (§6).
- **Diversity:** customers have 1–7 distinct valid change sets per model.
- **Robustness:**
  - **Seeds:** genetic seeds give the same changed-feature sets (Jaccard 1.00 for C1 and C2; 0.98 for S1).
  - **Method:** genetic vs random gives 0.82–0.84 for C1 and 1.00 for C2.
  - **Price error:** ±$2.11 on MonthlyCharges keeps 80–100% of counterfactuals valid.
- **Cross-model:**
  - Changed-feature sets agree across models with Jaccard 0.60–1.00.
  - For 4647-MUZON **every valid counterfactual of every model changes Contract.**
  - Counterfactuals generated for CatBoost are valid under all three models only 53% of the time in C1.
- **S1 vs C1:** almost the same scenarios. S1 shifts ChargesDeviation by −$89 on average (as low as −$465). **1 of 141** S1 counterfactuals falls outside the training range of ChargesDeviation (−$371 to +$373), which is extrapolation.

## 6. Inspection for unrealistic recommendations

| # | Issue | Example | Assessment |
|---|---|---|---|
| 1 | **Redundant paid changes.** DiCE returns counterfactuals whose changes include one that is not needed. | 0410-IPFTY: "StreamingTV = Yes; Contract = Two year" (+$9.96), while "Contract = Two year" alone is valid. Exhaustive check: only **26 of 52** distinct DiCE change sets are minimal. | Mathematically valid, **not a sensible recommendation**. DiCE's diversity objective fills the 5 slots with variants. Needs a minimality metric (§8). |
| 2 | **Very large bundle for a 1-month customer.** | 1069-XAIEM (tenure 1): only valid scenarios are a two-year contract + autopay + OnlineSecurity + TechSupport (+ 1–2 more add-ons for LR), +$10–20 per month. EBM: none exists at all. | Valid for CatBoost and LR, but a 4–6 change bundle. Contract × tenure support is 18, so the rule passes, but few new customers sign two-year contracts. The models have learned that such contracts go with long tenure. **Not a realistic retention plan.** |
| 3 | **Adding paid services lowers predicted risk.** | OnlineSecurity or TechSupport = Yes (+$5) moves 0410-IPFTY below threshold for all models. | This reflects the observed association (customers with security/support churn less), not the effect of offering them. Must be reported as such. |
| 4 | **Contract dominates and C2 fails.** | 4647-MUZON and 1069-XAIEM: no valid scenario without Contract. | Expected from Phase 4 (Contract and tenure carry overlapping information). A Contract change is credited partly with what long-contract customers are like, including their longer tenure. **No causal reading.** |
| 5 | **Fragile LR counterfactuals.** | Only 39% (C1) and 20% (C2) of LR counterfactuals are ≥ 0.05 below threshold. | Valid, but borderline. Report the margin alongside validity. |
| 6 | **S1 extrapolation.** | 1 counterfactual with ChargesDeviation −$465. | Flag it, and exclude it from realistic candidates. |

No counterfactual changed an immutable feature, downgraded a contract, removed a service, or gave internet add-ons to a customer without internet. The rule checker confirms this for all 342 rows.

## 7. Conclusions from the pilot

- **The pipeline works as intended,** and its outputs are checked against the frozen models.
- **The allowed space is small (8–576 scenarios per customer).** It can be enumerated exactly, which gives the true set of valid scenarios, the minimum number of changes needed, and a benchmark for what DiCE finds or misses.
- **Hangs on infeasible customers dominate run time.** About 30% of genetic queries (24 of 81) were infeasible. In the full run, without a fix, this would add about 11 h of timeouts (about 800 × 300 s on 6 workers).

## 8. Proposed changes before the full run (awaiting approval)

| ID | Proposal | Reason |
|---|---|---|
| P5.1 | **Exact feasibility pre-check.** For every customer × model × configuration, score all allowed scenarios on the frozen pipeline. If none is valid, record the outcome **"no valid scenario exists"** (counted as failed and kept in denominators) and do not run DiCE. | Turns a 300 s hang into an exact, reportable result. Cuts the full run from an estimated 13–14 h (about 11 h of it timeouts) to an estimated **2–3 h**: 900 cells, about 70 s per feasible cell, 6 workers. |
| P5.2 | **Use the enumeration as a benchmark:** per customer, the number of valid scenarios, the minimum number of changes needed and the best attainable p. For DiCE: did it find a minimum-change scenario? | Measures DiCE's quality, not just its output. |
| P5.3 | **Minimality flag per counterfactual:** no proper subset of its changes is valid. | Catches redundant paid add-ons (§6, item 1). |
| P5.4 | **Realistic-candidate rule = valid ∧ feasible ∧ MonthlyCharges and ChargesDeviation within training range ∧ Contract × tenure support ≥ 10 ∧ minimal.** | Support ≥ 10 alone passed everything. Adding minimality and the range check makes the rule meaningful. It still makes no causal claim. |
| P5.5 | **ChargesDeviation range check** (in-range flag; S1 only can violate it). | §6, item 6. |
| P5.6 | **Keep everything else as approved:** C1, C2 and S1; genetic seeds 0–2 and random; the 100-customer sample; the 300 s timeout as a safety net. | |

## 9. Files

- `outputs/cf/telco/design.json`: sample, pilot customers, thresholds and composition.
- `outputs/cf/telco/pilot/`: `records.jsonl` (raw DiCE output for all 108 queries), `queries.csv`, `counterfactuals.csv`, `outcomes_by_model_config_method.csv`, `robustness_seed_method.csv`, `cross_model_consistency.csv`, `run_meta.json`.
- `outputs/reports/run_logs/cf_telco_pilot.log`: the run log.
- `tests/test_cf_telco.py`: tests.
- The exhaustive enumeration in §4 and §6 was a one-off diagnostic, run on the frozen pipelines without changing any output. It is not yet part of the code; P5.1–P5.2 would add it.
