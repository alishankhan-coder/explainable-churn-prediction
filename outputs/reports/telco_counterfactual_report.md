# Phase 5 — Telco DiCE counterfactuals: full 100-customer experiment

**Date:** 2026-11-16

**Approval basis:**
- "Phase 5 — Approval for Full 100-Customer Counterfactual Experiment" (P5.1–P5.5);
- design decisions D5.1–D5.6 (`phase5_counterfactual_plan.md`);
- pilot report `telco_counterfactual_pilot_report.md`.

**Status:** the full experiment is approved. The supplementary stricter-support sensitivity analysis (§10, approved 2026-11-16) is added and awaits review. Nothing has been committed or pushed.

> **Scope of every conclusion in this report.** Results apply only to:
> - the **approved action space**: Contract upgrades; cheque-to-automatic payment; adding the six internet add-ons at list price, with MonthlyCharges recomputed;
> - the **100 sampled test customers flagged by all three frozen models**;
> - the three frozen decision rules.
>
> All 100 are **month-to-month** customers (458 of the 463 eligible are month-to-month). A "valid counterfactual" means only that the frozen model's score falls below its frozen threshold. It is **not** evidence that the change would cause the customer to stay. No causal claim is made anywhere in this report.

---

## 1. What was run

| Item | Value |
|---|---|
| Customers | 100 (fixed in `design.json` before any counterfactual was generated; no test outcome used). 35 come from the Phase 4 common set, which was originally drawn label-stratified (disclosed in the plan). |
| Tenure mix | 45 with tenure 0–6, 9 with 7–12, 23 with 13–24, 23 with 25–72 |
| Models | CatBoost (Platt calibration, t = 0.3247), EBM (t = 0.2951), logistic regression (t = 0.3342). All final scoring uses the original frozen pipelines. |
| Configurations | **C1** (primary): Contract may be upgraded. **C2**: Contract fixed. **S1** (sensitivity): as C1, but ChargesDeviation is recomputed instead of held fixed. |
| Runs per cell | DiCE genetic search with seeds 0, 1 and 2, plus DiCE random search with seed 0. Up to 5 counterfactuals per query; 300 s timeout. |
| Total | 100 × 3 models × 3 configurations × 4 runs = **3,600 query records** |
| Exact enumeration (P5.1) | Every customer × configuration × model: the whole approved action space (191 scenarios in C1/S1 and 63 in C2 for a typical fibre customer), scored by the frozen pipelines. 182,616 scenario × model rows, 26 min. |
| DiCE actually run | **3,000 queries** (the 600 records in cells with no valid scenario were recorded as no-solution without calling DiCE). Wall time 1 h 42 min on 6 workers. |
| Frozen-artefact check | 17/17 SHA-256 hashes identical **before and after** the run. |
| Tests | **166/166 pass** (36 Phase 5 tests, including 7 for the supplementary analysis in §10). |

Outputs:
- run data in `outputs/cf/telco/full/`;
- tables in `outputs/cf/telco/full/tables/`;
- figures in `outputs/figures/cf_telco/`;
- log in `outputs/reports/run_logs/cf_telco_full.log`.

---

## 2. Headline findings

1. **Can a counterfactual be found at all? Almost always if Contract may change; about half the time if not.**
   - **C1:** at least one valid scenario exists for 100% (CatBoost), 97% (EBM) and 99% (LR) of customers, and for 96% under all three models at once.
   - **C2 (Contract fixed):** this falls to 54%, 45% and 58%, and to **40%** for all three models at once (95% CI 30–49%).
2. **Contract is almost the whole story.**
   - In C1, 74% (CatBoost), 73% (EBM) and 51% (LR) of customers can be moved below the threshold by a **single change**. For nearly all of them that change is a Contract upgrade: a two-year contract works for 74 / 73 / 51 customers on its own.
   - Single non-Contract changes rarely work. Adding OnlineSecurity works for 12 / 6 / 15 customers, PaymentMethod for 6 / 2 / 12 and TechSupport for 9 / 4 / 9.
   - **41–52%** of customers have *no* valid scenario without a Contract change.
3. **DiCE matched the enumeration in every case.**
   - Every one of the 3,000 queries in a solvable cell returned at least one valid counterfactual. There were **0 failed, 0 timeouts and 0 errors**.
   - Every DiCE counterfactual appears in the enumeration as a valid scenario (agreement 100%).
   - DiCE's direct minimality check agrees with the enumeration-based check 100% of the time.
4. **About half of DiCE's counterfactuals are not minimal.**
   - In C1 genetic search, only 55% (CatBoost), 49% (EBM) and 68% (LR) of distinct valid counterfactuals are minimal.
   - Non-minimal ones add more paid add-ons: on average +$5.03/month against +$2.94/month for minimal ones.
   - Minimality is the *only* realistic-candidate criterion that removes anything, so the combined realistic rate equals the minimality rate.
5. **The "support ≥ 10" criterion is met but is weak evidence.**
   - Every counterfactual reaches ≥ 10 training customers with the same Contract within ±3 months of tenure. The minimum is 14.
   - For customers with tenure ≤ 6, an upgraded contract has a median of **18** such customers, against **1,047** for their actual month-to-month contract (2%).
   - A stricter, supplementary exact-match check (matching Contract, InternetService and PaymentMethod, tenure ±6) finds **fewer than 10** such training customers for every short-tenure Contract-upgrade counterfactual, and **zero** for most of them. §6 discusses this, and §10 reports it as a separately labelled sensitivity analysis.
   - Under that supplementary definition, the C1 realistic-candidate rate falls from 51 / 45 / 62% to **13 / 10 / 15%**. The share of customers with a realistic scenario falls from 100 / 97 / 99% to **54 / 51 / 59%**, about the level reached with Contract fixed. The primary results are unchanged.
6. **Under the approved action space, every customer has a realistic candidate whenever any valid scenario exists.** The customer-level realistic rate equals the customer-level feasibility rate in every cell. The reason is that the fewest-change valid scenario is minimal by construction, and the range and support criteria never bind.

---

## 3. Outcomes per query (P5.1; nothing is dropped)

Denominator = all queries in the cell (300 genetic or 100 random per model × configuration). Source: `tables/outcome_rates.csv`.

| Model | Config | Method | Success (5 returned) | Partial (1–4) | Failed (none returned) | **No solution in action space** | Timeout | Error |
|---|---|---|---|---|---|---|---|---|
| CatBoost | C1 | genetic | 87.7% | 12.3% | 0 | 0% | 0 | 0 |
| CatBoost | C1 | random | 97.0% | 3.0% | 0 | 0% | 0 | 0 |
| CatBoost | C2 | genetic | 33.0% | 21.0% | 0 | **46%** | 0 | 0 |
| CatBoost | C2 | random | 40.0% | 14.0% | 0 | **46%** | 0 | 0 |
| CatBoost | S1 | genetic | 89.0% | 11.0% | 0 | 0% | 0 | 0 |
| EBM | C1 | genetic | 84.3% | 12.7% | 0 | **3%** | 0 | 0 |
| EBM | C1 | random | 89.0% | 8.0% | 0 | 3% | 0 | 0 |
| EBM | C2 | genetic | 19.0% | 26.0% | 0 | **55%** | 0 | 0 |
| EBM | C2 | random | 28.0% | 17.0% | 0 | 55% | 0 | 0 |
| EBM | S1 | genetic | 86.3% | 11.7% | 0 | 2% | 0 | 0 |
| LR | C1 | genetic | 81.3% | 17.7% | 0 | **1%** | 0 | 0 |
| LR | C1 | random | 91.0% | 8.0% | 0 | 1% | 0 | 0 |
| LR | C2 | genetic | 27.0% | 31.0% | 0 | **42%** | 0 | 0 |
| LR | C2 | random | 36.0% | 22.0% | 0 | 42% | 0 | 0 |
| LR | S1 | genetic | 88.0% | 11.0% | 0 | 1% | 0 | 0 |

(S1 random has the same pattern; see the CSV.)

- **No-solution** cells are recorded with the message *"No valid counterfactual exists within the approved action space."* This is a statement about the approved action space only, not about unrestricted feature space.
- **Partial** outcomes are mostly structural. In 288 of the 550 partial queries, the action space contains fewer than five valid scenarios. The median number of valid scenarios is 4 for partial queries and 76.5 for full-success queries.
- **Run time** (solvable cells): genetic search median 5.3 s (mean 15.4 s, max 131 s); random search median 2.1 s. In the pilot, all 24 timeouts were in cells with no valid scenario. The pre-check removed this failure mode entirely.

---

## 4. Exact feasibility (customer level; P5.1)

Source: `tables/feasibility_enumeration.csv`, `contract_dependence.csv`, `feasibility_by_tenure.csv`.

![Exact feasibility](../figures/cf_telco/feasibility_c1_vs_c2.png)

| | CatBoost | EBM | LR | All three |
|---|---|---|---|---|
| C1: ≥ 1 valid scenario (95% CI) | 100% (100–100) | 97% (94–100) | 99% (97–100) | 96% (92–99) |
| C2: ≥ 1 valid scenario (95% CI) | 54% (44–64) | 45% (36–55) | 58% (48–67) | 40% (30–49) |
| Needs a Contract change (C1 yes, C2 no) | 46% | 52% | 41% | — |
| No valid scenario in either configuration | 0% | 3% | 1% | — |
| Median valid scenarios (C1 / C2) | 107.5 / 2 | 65.5 / 0 | 69 / 2 | — |
| Mean fewest changes needed (C1 / C2, solvable only) | 1.38 / 1.89 | 1.45 / 2.47 | 1.86 / 2.16 | — |

![Fewest changes](../figures/cf_telco/min_changes_distribution.png)

**Tenure.** Feasibility without a Contract change rises steeply with tenure. Under C2, the share of customers with a valid scenario is:

| Tenure band | CatBoost | EBM | LR |
|---|---|---|---|
| 0–6 (n = 45) | 27% | 18% | 36% |
| 25–72 (n = 23) | 100% | 70% | 96% |

The C1 no-solution cases (3 customers under EBM, 1 under LR) all have tenure ≤ 6. For them, even the full bundle of every allowed change leaves the score above threshold.

---

## 5. Quality of the DiCE counterfactuals (validity, proximity, sparsity, diversity)

Source: `tables/cf_quality.csv`. Distinct valid feasible counterfactuals are pooled over seeds. No identical-to-original or duplicate rows were returned (0 removed).

| Model | Config | Method | CFs | Mean margin below *t* | Margin ≥ 0.05 | Gower distance | Δ Monthly $ | Mean changes | Single-change share | Includes Contract | Diversity (Gower) | Distinct change sets / query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CatBoost | C1 | genetic | 1,447 | 0.099 | 73% | 0.099 | +2.60 | 1.86 | 33% | 93% | 0.090 | 2.9 |
| CatBoost | C1 | random | 491 | 0.099 | 73% | 0.114 | +5.38 | 2.12 | 13% | 88% | 0.121 | 4.2 |
| CatBoost | C2 | genetic | 675 | 0.038 | 35% | 0.122 | +8.49 | 2.23 | 16% | — | 0.094 | 3.2 |
| EBM | C1 | genetic | 1,404 | 0.080 | 62% | 0.108 | +3.20 | 2.02 | 25% | 97% | 0.088 | 3.2 |
| EBM | C1 | random | 470 | 0.084 | 65% | 0.119 | +5.36 | 2.21 | 12% | 94% | 0.110 | 4.3 |
| EBM | C2 | genetic | 510 | 0.030 | 20% | 0.145 | +9.71 | 2.66 | 10% | — | 0.094 | 2.7 |
| LR | C1 | genetic | 1,412 | 0.051 | 44% | 0.121 | +4.18 | 2.25 | 26% | 91% | 0.097 | 3.1 |
| LR | C1 | random | 473 | 0.059 | 50% | 0.134 | +6.43 | 2.48 | 11% | 89% | 0.123 | 4.3 |
| LR | C2 | genetic | 690 | 0.030 | 18% | 0.131 | +8.67 | 2.40 | 21% | — | 0.088 | 2.9 |

- **Validity:** 100% of returned counterfactuals are valid on the frozen pipelines, and all pass the 10 feasibility rules, in every cell.
- **Robustness of the margin:**
  - C2 counterfactuals sit close to the threshold: only 18–35% are at least 0.05 below it, against 44–73% in C1.
  - LR counterfactuals have the smallest margins under every configuration.
  - Valid under the ±$2.105 price-error band (95th-percentile residual of the price model): 94.5% of C1, 90.2% of C2 and 93.3% of S1 counterfactuals.
- **Proximity and cost:** genetic search finds closer and cheaper counterfactuals than random search, with fewer changes and less added monthly charge. Random search gives more diverse sets. Without Contract (C2), the model can only be satisfied by adding several paid add-ons: +$8.5 to +$9.7 per month on average.
- **Most frequent minimal change sets (C1, genetic + random pooled):**
  1. Contract alone (CatBoost 439, EBM 358, LR 295 counterfactuals);
  2. Contract + PaymentMethod;
  3. Contract + TechSupport or OnlineSecurity.
- **kNN distance ratio** (5-NN distance of the counterfactual ÷ that of the original): median 2.2 (C1) and 1.9–2.1 (C2). The *mean* (17–55) is dominated by originals that have very close training neighbours, so medians are reported. For Contract-changing counterfactuals of customers with tenure ≤ 6, the median is 3.5.

---

## 6. Realistic candidates: each criterion separately (P5.4)

Source: `tables/cf_quality.csv`, `tables/support_detail.csv`.

![Criteria](../figures/cf_telco/realistic_criteria.png)

Share of distinct valid DiCE counterfactuals meeting each criterion:

| Model | Config | Method | Valid | Feasible | In training range (MC and CD) | Support ≥ 10 | Minimal | **All five (realistic)** |
|---|---|---|---|---|---|---|---|---|
| CatBoost | C1 | genetic | 100% | 100% | 100% | 100% | 55.4% | **55.4%** |
| CatBoost | C1 | random | 100% | 100% | 100% | 100% | 38.1% | **38.1%** |
| CatBoost | C2 | genetic | 100% | 100% | 100% | 100% | 64.0% | **64.0%** |
| EBM | C1 | genetic | 100% | 100% | 100% | 100% | 48.9% | **48.9%** |
| EBM | C1 | random | 100% | 100% | 100% | 100% | 34.9% | **34.9%** |
| EBM | C2 | genetic | 100% | 100% | 100% | 100% | 72.7% | **72.7%** |
| LR | C1 | genetic | 100% | 100% | 100% | 100% | 67.7% | **67.7%** |
| LR | C1 | random | 100% | 100% | 100% | 100% | 44.8% | **44.8%** |
| LR | C2 | genetic | 100% | 100% | 100% | 100% | 65.7% | **65.7%** |
| EBM | S1 | genetic | 100% | 100% | **99.7%** | 100% | 53.2% | **53.0%** |
| LR | S1 | random | 100% | 100% | **98.3%** | 100% | 48.5% | **47.9%** |

Every non-minimal counterfactual is kept in the outputs and flagged (`minimal = False`), with the original DiCE result preserved. Nothing is silently discarded.

**How strongly the support criterion binds.** The approved threshold (≥ 10 training customers with the same Contract and tenure within ±3 months) is always met. However, this is because the threshold is low, not because the data contain many similar customers:

| C1, Contract changed | CFs | Support min | Support median | Original's support median | Ratio | Profile support median (supplementary) | Profile support < 10 |
|---|---|---|---|---|---|---|---|
| tenure 0–6 | 2,419 | 14 | 18 | 1,047 | 0.02 | **0** | **100%** |
| tenure 7–12 | 472 | 28 | 37 | 547 | 0.07 | 0 | 92% |
| tenure 13–24 | 1,210 | 30 | 44 | 305 | 0.14 | 1 | 90% |
| tenure 25–72 | 1,186 | 37 | 107 | 202 | 0.47 | 8 | 54% |

*Profile support* counts training customers with the same Contract, InternetService and PaymentMethod and tenure within ±6 months. It is reported as supplementary context, **not** as a sixth criterion; §10 analyses it in full as a separately labelled sensitivity analysis. It shows that almost no training customer combines a fibre (or DSL) service, the new payment method, a one- or two-year contract and a very short tenure. The model's low score for such a profile is therefore an **extrapolation** into a region it barely saw in training.

Without a Contract change (C2), support is unaffected (median 299). This is the main caveat on interpreting C1 counterfactuals for new customers as realistic interventions.

**Customer-level realistic availability.** Within the enumeration, a realistic scenario exists for exactly the same customers as a valid scenario: 100 / 97 / 99% in C1 and 54 / 45 / 58% in C2. This holds because the fewest-change valid scenario is always minimal, and the other criteria do not bind.

---

## 7. DiCE vs exhaustive enumeration (P5.2)

Source: `tables/benchmark_summary.csv`, `benchmark_dice_vs_enumeration.csv`, `benchmark_checks.json`. Denominator = queries in cells where at least one valid scenario exists.

![Benchmark](../figures/cf_telco/benchmark_dice_vs_enumeration.png)

| Model | Config | Method | DiCE found valid | DiCE found ≥ 1 minimal | Enumeration needs fewer changes than DiCE's best | DiCE min changes / enum min changes | Valid scenarios available (median) | Share of minimal scenarios DiCE found |
|---|---|---|---|---|---|---|---|---|
| CatBoost | C1 | genetic | 100% | 99.3% | 1.3% | 1.39 / 1.38 | 107.5 | 60% |
| CatBoost | C1 | random | 100% | 92.0% | 23.0% | 1.61 / 1.38 | 107.5 | 39% |
| CatBoost | C2 | genetic | 100% | 100% | 0.6% | 1.90 / 1.89 | 17 | 90% |
| EBM | C1 | genetic | 100% | 99.7% | 1.4% | 1.47 / 1.45 | 71 | 51% |
| EBM | C1 | random | 100% | 88.7% | 27.8% | 1.73 / 1.45 | 71 | 36% |
| EBM | C2 | genetic | 100% | 100% | 0% | 2.47 / 2.47 | 8 | 90% |
| LR | C1 | genetic | 100% | 99.3% | 1.0% | 1.87 / 1.86 | 70 | 56% |
| LR | C1 | random | 100% | 93.9% | 17.2% | 2.03 / 1.86 | 70 | 36% |
| LR | C2 | genetic | 100% | 100% | 0% | 2.16 / 2.16 | 8 | 91% |

- Integrity checks: `dice_valid_in_enumeration` = 1.0 and `minimality_agreement` = 1.0.
- **Genetic search almost always reaches the true minimum number of changes.** It finds the smallest intervention in about 99% of queries.
- **Random search is clearly weaker on sparsity.** In 17–28% of C1 queries, the enumeration finds a solution with fewer changes than any random-search counterfactual.
- In this small discrete space (≤ 576 scenarios), the enumeration itself is the stronger tool. DiCE's added value lies in returning a diverse set, not in finding solutions the enumeration misses: there are none to find.
- "Enumeration lower p" (enumeration reaches a lower churn score than DiCE's best) is 92–99% in C1. This is expected, because DiCE stops once a scenario is valid rather than minimising the score.

---

## 8. Robustness and cross-model results

Source: `tables/robustness_summary.csv`, `cross_model_summary.csv`.

**Seeds and methods.** In every solvable cell, all four runs returned something; no run was valid while another failed.

| Model | Config | Seed-to-seed Jaccard (change sets) | Genetic-vs-random Jaccard |
|---|---|---|---|
| CatBoost | C1 | 0.91 | 0.58 |
| EBM | C1 | 0.90 | 0.64 |
| LR | C1 | 0.89 | 0.70 |
| CatBoost / EBM / LR | C2 | 0.92 / 0.96 / 0.95 | 0.88 / 0.96 / 0.91 |

Genetic search is stable across seeds. Random search proposes noticeably different change sets in C1, typically with extra add-ons.

**Across models.**
- A valid scenario exists under all three models for 96% of customers in C1 and 40% in C2 (§4).
- Share of each model's counterfactuals that are also valid under the other two frozen models:

  | | CatBoost | EBM | LR |
  |---|---|---|---|
  | C1 | 45% | 69% | 78% |
  | C2 | 23% | 72% | 42% |

  CatBoost's counterfactuals transfer least well. They often sit just below CatBoost's own threshold through a combination that the other models score above theirs.
- Jaccard similarity between models in C1, computed per customer over the set of features changed by any of each model's counterfactuals: 0.70–0.77.
- Every DiCE counterfactual for the customer changes Contract in C1 for 84% (CatBoost), 93% (EBM) and 80% (LR) of customers.

---

## 9. ChargesDeviation sensitivity (S1; P5.5)

Source: `tables/s1_sensitivity.csv`, `s1_solution_flips.csv`.

- In the primary configurations (C1, C2), ChargesDeviation is held fixed. It never changes and is always in range.
- **S1** recomputes ChargesDeviation as CD₀ + tenure × (MC₀ − MC_new). Adding add-ons lowers it: mean change −34 to −47, largest −636.
- **Out-of-range values** fall below the training minimum (−370.85) in 0.05% (CatBoost), 0.47% (EBM) and 0.47% (LR) of S1 counterfactuals. These come from 13 customer × model cases (9 distinct customers), all with tenure 30–63 and several add-ons. A long tenure multiplies the price change. They are **flagged as implausible, not clipped**, and none is counted as a realistic candidate.
- **Effect on conclusions: negligible.** Customer-level feasibility is the same as C1 except for one EBM customer who is solvable under S1 but not under C1. Validity is 100% in both. Minimality and realistic rates differ from C1 by at most 5.5 and 4.6 percentage points, and the robust-margin share by at most 2.1 points. The C1 results are therefore not an artefact of holding ChargesDeviation fixed.

---

## 10. Supplementary sensitivity: stricter exact-match support

*Approved 2026-11-16 as a supplementary analysis only.* The primary analysis (§§3–9) is **unchanged**:
- the five realistic-candidate criteria;
- the primary support rule (≥ 10 customers in the model-development reference population (training + validation, n = 5,634) with the same Contract, tenure ±3);
- every stored classification and percentage.

Before any code was written, the 28 primary Phase 5 output files were hashed (`run_logs/cf_telco_primary_sha256.txt`); all 28 are identical afterwards. Nothing was regenerated, re-scored or retrained. The analysis reads the saved counterfactuals and enumeration and writes only to `outputs/cf/telco/full/support_sensitivity/`.

### 10.1 Definition (how matching is calculated)

**Reference population:** the model-development reference population (training + validation, n = 5,634), the data used to develop the frozen models. In the rest of §10, "reference customers" means this population. This is the same population the primary rule uses. Test customers are never counted.

**Strict support** of a profile (an original customer, a DiCE counterfactual or an enumerated scenario) is the number of reference customers that match on all of:

| Feature | Matching | Value used |
|---|---|---|
| Contract | exact category | the value **after** the counterfactual change |
| InternetService | exact category | immutable, so the customer's own |
| PaymentMethod | exact category | the value **after** the change |
| tenure | **not binned**: a symmetric window \|tenure_ref − tenure\| ≤ 6 months, inclusive, on integer months | immutable, so the customer's own |

A profile **passes strict support** if the count is ≥ 10, the same threshold as the primary rule.

**Sensitivity realistic candidate** = primary realistic candidate (all five approved criteria) **and** strict support ≥ 10. Replacing the primary support criterion with the strict one gives exactly the same classification, because the primary support criterion passes for every counterfactual (checked in code and in a test).

Your request listed tenure, internet service and payment method. **Contract is also matched**, for two reasons. It is part of the supplementary definition reported in §6. And without it, the measure could not reflect the Contract change that 88–97% of C1 counterfactuals make. For transparency, the same count without the Contract match is also reported. Its median is 63–69 matching customers in every cell, which shows that the sparsity comes specifically from combining a 1- or 2-year contract with the customer's tenure, internet service and payment method.

**What this measure is, and what it is not.**
- It is an **exact-match count** of comparable customers in the model-development reference population (training + validation, n = 5,634).
- It is **not** a nearest-neighbour or local-density measure. The Gower 5-NN distance ratio of §5 is that kind of measure, and it is shown alongside for contrast: median about 2.2 for C1 counterfactuals, against about 1.9–2.1 for C2.
- A counterfactual can have zero exact matches and still have moderately close neighbours, for example customers with the same contract and payment method but a different tenure.
- **Zero exact matches does not mean a counterfactual is invalid or incorrect.** Each one remains valid under its frozen model and feasible under the approved rules. A zero count means only that the model's score for that profile is backed by few or no directly comparable cases in the reference population.

Implementation: `src/cf_telco/support_sensitivity.py`. The recomputed counts equal the `support_profile` column stored by the primary run for all 13,982 counterfactuals.

### 10.2 Results by model (counterfactual level)

Denominator: distinct valid feasible DiCE counterfactuals, all methods pooled (the same population as §6). Source: `support_sensitivity/strict_support_by_model.csv`.

| Model | Config | CFs | Strict support median (IQR) | Zero matches n (%) | < 10 matches n (%) | **Strict pass rate** | Primary support: median / pass rate | **Realistic: primary → strict** |
|---|---|---|---|---|---|---|---|---|
| CatBoost | C1 | 1,938 | 2 (0–7) | 874 (45.1%) | 1,536 (79.3%) | **20.7%** | 37 / 100% | 51.0% → **12.7%** |
| EBM | C1 | 1,874 | 1 (0–5) | 901 (48.1%) | 1,547 (82.6%) | **17.4%** | 36 / 100% | 45.4% → **10.3%** |
| LR | C1 | 1,885 | 1 (0–7) | 905 (48.0%) | 1,499 (79.5%) | **20.5%** | 37 / 100% | 62.0% → **15.1%** |
| CatBoost | C2 | 911 | 46 (42–61) | 0 (0%) | 0 (0%) | **100%** | 299 / 100% | 60.7% → 60.7% |
| EBM | C2 | 692 | 48 (42–59) | 0 (0%) | 0 (0%) | **100%** | 299 / 100% | 69.8% → 69.8% |
| LR | C2 | 932 | 46 (42–59) | 0 (0%) | 0 (0%) | **100%** | 305 / 100% | 63.0% → 63.0% |
| CatBoost | S1 | 1,939 | 2 (0–7) | 865 (44.6%) | 1,530 (78.9%) | **21.1%** | 37 / 100% | 51.6% → **12.8%** |
| EBM | S1 | 1,898 | 1 (0–6) | 899 (47.4%) | 1,520 (80.1%) | **19.9%** | 37 / 100% | 49.6% → **13.0%** |
| LR | S1 | 1,913 | 1 (0–7) | 909 (47.5%) | 1,510 (78.9%) | **21.1%** | 37 / 100% | 63.6% → **15.5%** |

By search method, C1 realistic rate under the strict definition (CatBoost / EBM / LR):
- genetic: 13.7 / 10.7 / 16.2% (primary 55.4 / 48.9 / 67.7%);
- random: 9.8 / 9.1 / 11.6% (primary 38.1 / 34.9 / 44.8%).

The CSV also has per-method rows for every cell.

![Strict support sensitivity](../figures/cf_telco/support_sensitivity.png)

**Comparison with the primary support rule.**
- The primary rule passes 100% of counterfactuals in every cell. The strict rule passes 100% in C2 but only 17–21% in C1 and S1.
- The difference comes **entirely from counterfactuals that change Contract**. Every counterfactual that leaves Contract unchanged passes strict support, in every model and tenure band.
- The original 100 customers all pass: strict support median 163, minimum 15.

### 10.3 Contract-changing counterfactuals by tenure (C1)

Source: `support_sensitivity/strict_support_by_tenure.csv`.

| Tenure band | Model | CFs | Median matches | Zero matches | < 10 matches | Strict pass | Realistic: primary → strict |
|---|---|---|---|---|---|---|---|
| 0–6 | CatBoost | 844 | 0 | 76.5% | **100%** | 0% | 52.1% → **0%** |
| 0–6 | EBM | 790 | 0 | 75.2% | **100%** | 0% | 45.9% → **0%** |
| 0–6 | LR | 785 | 0 | 79.1% | **100%** | 0% | 57.3% → **0%** |
| 7–12 | CatBoost / EBM / LR | 162 / 168 / 142 | 0 / 0 / 0 | 61 / 73 / 63% | 91 / 92 / 92% | 9 / 8 / 8% | → 4.3 / 3.6 / 4.2% |
| 13–24 | CatBoost / EBM / LR | 386 / 420 / 404 | 3 / 1 / 1 | 32 / 41 / 43% | 91 / 89 / 91% | 9 / 11 / 9% | → 3.9 / 4.8 / 6.2% |
| 25–72 | CatBoost / EBM / LR | 389 / 420 / 377 | 11 / 7 / 7 | 2 / 3 / 5% | 50 / 55 / 57% | 50 / 45 / 43% | → 23.1 / 23.8 / 27.3% |

For customers with tenure ≤ 6, **no** Contract-upgrade counterfactual reaches 10 exact matches under any model.

### 10.4 Customer level (exact enumeration)

Does at least one scenario in the approved action space satisfy all five primary criteria *and* strict support? Source: `support_sensitivity/customer_level_strict_summary.csv`; 95% bootstrap CIs over customers.

| Model | C1: primary → strict (CI) | Customers losing their last realistic scenario | C2: primary = strict | S1: primary → strict |
|---|---|---|---|---|
| CatBoost | 100% → **54%** (44–64) | 46 | 54% | 100% → 54% |
| EBM | 97% → **51%** (41–60) | 46 | 45% | 98% → 61% |
| LR | 99% → **59%** (49–68) | 40 | 58% | 99% → 66% |

Under strict support, allowing a Contract upgrade adds almost nothing to the set of customers with a well-supported realistic scenario. Only 0 (CatBoost), 6 (EBM) and 1 (LR) customers have a strict-supported realistic scenario in C1 but not in C2, all with tenure 25–47.

### 10.5 Reading these results

- The primary conclusion stands: under the approved criteria, valid, feasible and minimal counterfactuals exist for almost every customer, and most of them involve a Contract upgrade.
- The sensitivity analysis qualifies *how much evidence* lies behind those Contract-upgrade counterfactuals. For new and short-tenure customers, the frozen models are being queried in profile combinations that are rare or absent in the model-development reference population (training + validation, n = 5,634).
- If such counterfactuals are excluded, the remaining well-supported options are essentially the Contract-fixed ones of C2: payment-method changes and add-ons, usually several together.
- Both readings are reported. Neither proves a counterfactual correct or incorrect.

---

## 11. Interpretation and limitations

1. **What the models "ask for" is mostly a longer contract.** Contract has the strongest SHAP attributions (Phase 4). Here, Contract is also the dominant *actionable* lever: for 41–52% of customers nothing else in the approved action space suffices. This is a statement about the models' decision surfaces, not about customer behaviour.
2. **Contract and tenure are entangled in the data** (association 0.675). A short-tenure customer on a two-year contract barely exists in training (§6). Counterfactuals that upgrade the contract for new customers therefore rely on model extrapolation. They are mathematically valid but **weakly supported** as realistic interventions, and the approved support threshold of 10 does not filter them out.
3. **Sparse exact-match support reduces confidence in model behaviour around those profiles** (§10).
   - Under the supplementary exact-match definition, 79–83% of C1 counterfactuals have fewer than 10 comparable customers in the model-development reference population (training + validation, n = 5,634), and 45–48% have none. For tenure ≤ 6 the figure is 100%.
   - When exact-match support is sparse, the frozen models' predictions for these profiles, and therefore the validity of the counterfactual, rely more heavily on generalisation from customers with different feature combinations. Each model generalises in its own way: tree splits for CatBoost, additive shape functions for EBM, linear terms for LR. The predictions are still learned from observed customers; what is sparse is the direct evidence for this particular combination of contract, internet service, payment method and tenure.
   - Sparse exact-match support is not the same as distance from the data. A profile with no exact match can still have reasonably close nearest neighbours, which is why the Gower 5-NN ratio is reported separately (§5, §10.1).
   - The three models may generalise differently in these regions. This is consistent with the lower cross-model validity of C1 counterfactuals (§8).
   - Sparse support does **not** show that these counterfactuals are wrong. It means their scores cannot be checked against directly comparable observed cases, so they deserve less confidence than counterfactuals in well-populated regions.
   - **The strict-support result depends on how it is defined.** It depends on the selected matching features (Contract, InternetService, PaymentMethod) and on the ±6-month tenure window. A different feature set, a wider or narrower window, or a different threshold would give different counts and pass rates. Near matches outside the window or with a different category are not counted. The figures in §10 should therefore be read as the result of this specific definition, not as a definition-free measure of data support.
4. **Valid ≠ effective.** The frozen models were trained on observational data. Offering a contract or an add-on does not reproduce the characteristics of customers who *chose* those options, so no retention effect can be inferred.
5. **Price assumptions.** Add-ons are charged at list price with no discounts (primary analysis). MonthlyCharges come from a price model (CV MAE $0.78). The ±$2.105 robustness check is passed by 90–95% of counterfactuals.
6. **Sample scope.** The results cover the 100 customers flagged by all three models, all month-to-month and 80% fibre. They do not generalise to the wider customer base or to customers flagged by only one model. 35 of the 100 were inherited from the label-stratified Phase 4 common set; sample selection did not otherwise use outcomes.
7. **Small discrete space.** With at most 576 scenarios, exhaustive enumeration is exact and cheap. DiCE was run as approved and benchmarked against it. In a larger or continuous action space, DiCE's role would differ.

---

## 12. Changes made

**Full-run analysis (2026-11-16):**
- `src/cf_telco/summarise.py` (new):
  - summary tables, plus a supplementary `support_detail` table and median/p90 kNN-ratio and profile-support columns, added after inspecting the results;
  - 4 figures, inspected visually after fixing three layout problems (overlapping value labels and error bars, legend over bars, x-label collisions).

**Supplementary stricter-support sensitivity (2026-11-16, §10):**
- `src/cf_telco/support_sensitivity.py` (new). Reads saved outputs only and writes to `outputs/cf/telco/full/support_sensitivity/`:
  - `cf_strict_support.csv`, `strict_support_by_model.csv`, `strict_support_by_tenure.csv`, `strict_support_originals.csv`, `customer_level_strict.csv`, `customer_level_strict_summary.csv`, `meta.json`;
  - figure `outputs/figures/cf_telco/support_sensitivity.png`.
- `outputs/reports/run_logs/cf_telco_primary_sha256.txt` (new): hashes of the 28 primary Phase 5 outputs, recorded before the sensitivity code was written.
- `tests/test_cf_telco.py`: 7 new tests.
  - Hand-checked exact-match counts, including the inclusive window edges and each matched category.
  - Agreement with the primary row-level definition.
  - Parsing of the stored change text.
  - The 28 primary output hashes are unchanged.
  - Primary classifications are carried through unchanged; the sensitivity can only remove candidates, never add them.
  - The summary tables agree with the row-level table and with the published primary table.
  - Customer-level strict availability is a subset of primary availability.

**Integrity:** no changes to frozen models, thresholds, predictions, counterfactuals, experiment records, final evaluation metrics or legacy outputs. The 17 frozen hashes and the 28 primary-output hashes are verified. No Git operations.

## 13. Reproducing the results

From the project root:
```
python -m src.cf_telco.summarise             # primary tables and figures
python -m src.cf_telco.support_sensitivity   # supplementary §10
```
Both are deterministic: bootstrap seeds are fixed, and neither touches the models.
