# KKBox counterfactual analysis (DiCE) on the frozen February 2017 models

**Date:** 2026-11-18
**Approval:** KKBox counterfactual analysis (DiCE), approved. The starting point is `kkbox_xai_report.md` §13.
**Status:** complete; awaiting review. Nothing has been committed or pushed.

> **Scope of every conclusion in this report.** Results apply only to:
> - the **approved action space**: enabling auto-renew; switching to a supported payment channel other than 41; in C2 also an observed discount on the current period;
> - users **flagged by all three frozen primary models** (CatBoost, EBM, LR) in February 2017;
> - the three frozen decision rules.
>
> A "valid counterfactual" means only that the frozen model's score falls below its frozen threshold. It is **not** evidence that the change would make the user stay. **No causal claim is made anywhere in this report.** §12.1 explains why the main lever, auto-renew, is partly built into the churn label itself.

---

## 1. What was run

| Item | Value |
|---|---|
| Models | Frozen final CatBoost (t = 0.2752), EBM (t = 0.2969) and LR (t = 0.3028). Fit on Aug–Dec 2016; no calibration (identity). Nothing was retrained, recalibrated or re-thresholded. |
| Eligible users | **1,703** February 2017 users flagged by all three models (p ≥ t): 598 seen, 1,105 unseen; by current set-up, 1,375 manual renewal, 250 last transaction a cancellation, 78 auto-renew. Selected from frozen predictions only; no February outcome was used. |
| Exact enumeration | **All 1,703 eligible users** × 2 configurations × 3 models. Every feasible set-up was rebuilt and scored (`enumeration/`). This is the oracle and the exhaustive baseline. |
| DiCE sample | **100 users** (`sample_manifest.csv`): all 24 eligible users from the XAI phase's 120-user common set, plus 76 drawn at random, stratified by seen/unseen × current set-up (seed 42). Composition: 35 seen / 65 unseen; 79 manual, 16 cancelled, 5 auto-renew. |
| Configurations | **C1 (primary):** renewal set-up (enable auto-renew; switch payment method). **C2:** C1 plus an observed discount on the current period's price. |
| Runs per cell | DiCE genetic search with seeds 0, 1 and 2, plus DiCE random search with seed 0 (random baseline). Up to 5 counterfactuals per query; 300 s timeout. As in Telco Phase 5. |
| Query records | 100 × 3 models × 2 configurations × 4 runs = **2,400**, all kept. 1,800 were run with DiCE. 600 were decided from the enumeration without calling DiCE: 456 with no feasible alternative set-up and 144 with alternatives but no valid one. |
| Counterfactuals evaluated | **6,403** (after removing unchanged and duplicate rows within each query) |
| Run time | Enumeration about 30 min, of which half is the separately labelled method-41 diagnostic. DiCE 62 min on 6 workers, plus a 25-min rerun of 431 queries after a library crash fix (§13). |
| Hash checks | 137 protected files hashed before execution (`run_logs/cf_kkbox_pre_run_sha256.txt`), all identical afterwards; Telco checks also pass (§14) |
| Tests | 19 new tests (`tests/test_cf_kkbox.py`); full suite **235 / 235 pass** |

## 2. Headline findings

1. **About three quarters of flagged users can be moved below the threshold, and almost always by one lever: enabling auto-renew.**
   - A valid counterfactual exists for 74.0% (CatBoost), 75.8% (EBM) and 74.0% (LR) of the 1,703 flagged users; 95% CIs ±2.1 points. For **73.9%** one exists under all three models at once.
   - Nearly all of these turn auto-renew on, together with a switch to a channel that supports it when the current one does not.
   - Once auto-renew is on, CatBoost's risk is the same whichever eligible channel is chosen (example in §11). The channel hardly matters to the model; the auto-renew switch does.
2. **Every user without a solution falls into one of three explained categories. No constraint was relaxed to create a solution.**
   - **14.7%** have a cancellation as their last transaction: immutable, and their set-up already shows auto-renew = 1.
   - **3.1%** have no supported alternative set-up (mainly 47 users on a 30-day/150 plan with method 28, a plan never observed with auto-renew).
   - **6.4–8.2%** have alternatives, but none lowers their risk enough. They are high-risk users: median p 0.56 for CatBoost, 0.92 for EBM.
3. **Forbidding payment method 41 costs no feasibility.** A labelled diagnostic enumeration that allows method 41 finds **zero** additional solvable users for any model or configuration. Method 41 is never proposed, and excluding it changes no customer-level result.
4. **A discount (C2) is never necessary and rarely the minimal option.**
   - C2 adds no solvable user.
   - It gives 68 (LR), 97 (CatBoost) and 177 (EBM) users an alternative price-only route: paying 99 or 129 instead of 149 for the same 30-day plan.
   - DiCE proposes a discount alone in only 64 of 3,199 valid C2 counterfactuals, plus 1 combined with auto-renew.
5. **Feasibility depends on the user's current set-up:**
   - manual-renewal users: 90–95%;
   - users already on auto-renew: 1–3% for CatBoost and LR, 42% for EBM, where only a payment switch remains;
   - cancellers: 0%.
6. **DiCE matched the exact enumeration in every solvable query.**
   - Every one of the 1,800 queries returned at least one valid counterfactual.
   - All 6,403 counterfactuals are feasible under every rule and lie inside the enumerated space.
   - 99.6–100% are minimal.
   - Within its 5-counterfactual budget, DiCE returns about **57–61% of the distinct minimal set-ups** available.
7. **Genetic and random search are equally valid, but they propose different and less well-supported channels.**
   - The genetic search's proposals have a median set-up support of **283–699** development users, against **12,877–14,634** for random search.
   - DiCE treats all permitted payment codes as equally close, so rare channels such as method 11 (35 users in total) appear as often as common ones.
   - Run-to-run overlap of the proposed set-ups is moderate: Jaccard 0.54–0.64 across genetic seeds, 0.37–0.45 between genetic and random search. The menu of valid options is wide, and different runs pick different items from it.
8. **The counterfactuals are robust but sit in a sparser part of the data.**
   - 94–98.5% stay valid under all three models.
   - 90–98% pass every robustness check: models, the uncertain `n_payment_methods` rule, a ±3-day timing perturbation, and a margin of at least 0.05.
   - Their nearest real development users are about **2.0–2.3 times further away** than the original user's: a manual-renewal history combined with auto-renew today is an uncommon profile.

## 3. Feature classification (before any counterfactual was generated)

The approval required four categories. `feature_classification.csv` lists every feature with its reason; the categories are:

| Category | Features | Count |
|---|---|---|
| **Immutable historical** | Timing (constraint 1): days_since_last_txn, days_since_first_txn_365, days_to_expiry, prior_lapses, mean_renewal_gap. Transaction counts: txn_count_365/180/90, renewal_count_365, cancel_count_365/180. **last_txn_is_cancel** (constraint 2). **All 19 listening features** (constraint 5). Plan history: mean_plan_days, mean_list_price, subscription_days_total, n_distinct_plans. | 35 |
| **Potentially actionable** | `last_is_auto_renew` (0 → 1 only; never disabled); `last_payment_method` (to set-ups observed in ≥ 20 development users; **never 41 unless already the user's method**); `last_amount_paid` (**C2 only**: price points observed for the same plan in ≥ 20 users, below the current price; never on a cancellation transaction) | 3 |
| **Derived, recomputed** | `auto_renew_share` (exact: + Δ / txn_count_365). `n_payment_methods` (rule-based; see below). Price aggregates, all exact over renewal_count_365 non-cancel transactions: last_discount, mean_amount_paid, std_amount_paid, total_amount_paid, mean_discount, share_free_txn, paid_per_plan_day. | 9 |
| **Excluded: no defensible intervention** | `last_plan_days`: a plan-length change would move the expiry date and contradict the immutable `days_to_expiry`, and auto-renew occurs only on 30-day plans. `last_list_price`: the catalogue price of the plan, so changing it is a plan change. Discounts are expressed through the amount paid instead. Both are held fixed. | 2 |

**How the actionable features are read.** The model's `last_*` features describe the user's **current subscription set-up** at the prediction date: renewal setting, payment channel and price of the current period. A counterfactual asks: "had the current subscription been set up this way, what would the frozen model have predicted?" Past behaviour is never edited.

**Derived-feature consistency.**
- The identities used for recomputation hold exactly on all 414,095 development rows (tested). For example, total_amount_paid = mean_amount_paid × renewal_count_365, and auto_renew_share × txn_count_365 is an integer.
- So a change to the current transaction propagates exactly into every aggregate that contains it.
- The one exception is `n_payment_methods`. The data do not record whether the old method was used before or whether the new one is new to the user. The primary rule is: 1 if the user has a single transaction, otherwise n + 1. The alternatives n and n − 1 are used as a robustness check (§8).

**Support rule (plausibility built into feasibility).**
- A changed set-up (method × auto-renew × plan days × list price) must occur in **≥ 20 development users**.
- A discounted price must be observed for the same plan in ≥ 20 users.
- The data show strong coupling:
  - methods 41, 40, 37, 34, 31, 30, 39 and others occur only with auto-renew;
  - 38, 35 and 28 occur only without it;
  - 36 occurs with both.

  For most manual users, enabling auto-renew therefore *requires* a coherent channel switch. The rule enforces this instead of allowing an impossible combination.

## 4. The pipeline (feasibility first)

1. **Action space** (`features.scenarios`): every feasible (auto-renew, method, amount) set-up for the user, built from the rules above. At most 2 × 24 × (1 + observed discounts) combinations.
2. **Exact enumeration** (`enumeration.py`):
   - every scenario is rebuilt (derived features recomputed) and scored by all three frozen models;
   - minimality is determined: a valid scenario is minimal if no other valid scenario changes a strict subset of its actions to the same values;
   - robustness is computed.
3. **DiCE** (`generate.py`, reusing the Telco Phase 5 worker pool and the output-identical decode patch):
   - DiCE searches over the three action features only, with development data as its reference.
   - The wrapper rebuilds each candidate into the user's full 49-feature vector.
   - **Any combination outside the feasible action space is scored as p = 1**, so DiCE cannot return an infeasible counterfactual as valid.
4. **Independent evaluation** (`evaluate.py`):
   - every DiCE output is re-scored by the frozen models and checked against **10 rules** by a separate checker;
   - its metrics are computed;
   - it is looked up in the enumeration.

## 5. Customer-level feasibility: all 1,703 flagged users (exact enumeration)

`enumeration_feasibility.csv`; `enumeration_feasibility.png`. 95% Wilson CIs. C2 gives identical customer-level figures (C2 adds no solvable user).

| C1 | CatBoost | EBM | LR |
|---|---|---|---|
| Has a feasible alternative set-up | 82.2% [80.3, 84.0] | 82.2% | 82.2% |
| **A valid counterfactual exists** | **74.0% [71.9, 76.1]** | **75.8% [73.7, 77.8]** | **74.0% [71.9, 76.1]** |
| Valid under all three models (the same scenario) | 73.9% | 73.9% | 73.9% |
| Robust: all three models, every n_payment_methods value, ±3-day timing, margin ≥ 0.05 | 73.9% [71.7, 75.9] | 73.0% [70.9, 75.1] | 73.9% [71.8, 76.0] |
| Fewest changes = one action group | 20.4% | 22.6% | 21.6% |
| Fewest changes = auto-renew + channel switch (coupled) | 53.6% | 53.2% | 52.4% |
| A payment switch alone suffices | 0.6% | 3.5% | 3.5% |

**By current set-up** (`enumeration_feasibility_by_group.csv`; share with a valid counterfactual, C1):

| Users | n | CatBoost | EBM | LR |
|---|---|---|---|---|
| Seen, manual renewal | 503 | 95.0% | 94.8% | 95.0% |
| Unseen, manual renewal | 872 | 89.6% | 89.6% | 89.7% |
| Unseen, already auto-renew | 78 | 2.6% | 42.3% | 1.3% |
| Cancelled (seen 95, unseen 155) | 250 | 0% | 0% | 0% |

**Why no counterfactual exists** (`no_solution_reasons.csv`, `no_solution_reasons.png`; C1):

| Reason | CatBoost | EBM | LR |
|---|---|---|---|
| Cancelled: no action allowed | 250 (14.7%) | 250 | 250 |
| No supported alternative set-up | 53 (3.1%) | 53 | 53 |
| Alternatives exist, none valid | 139 (8.2%), median p 0.56 | 109 (6.4%), median p 0.92 | 139 (8.2%), median p 0.73 |

- **No supported set-up.** 47 of these 53 users are on a 30-day/150 plan paid with method 28, a plan never observed with auto-renew in the development data (`no_supported_setup_plans.csv`). The rest are on rare 10-, 21- or 30-day free or unusual plans.
- **Method-41 diagnostic** (`diagnostic_method41_not_proposed.csv`; enumeration only, **not a proposal**). Allowing method 41 would add **0** solvable users in every model × configuration cell. The approved prohibition has no cost at the customer level.

`risk_before_after.png` shows the structure. For users with a solution, the best achievable risk falls from a median of 0.41–0.46 to 0.03–0.05, far below every threshold. Everyone else stays on the diagonal: nothing permitted moves their risk.

## 6. DiCE outcomes per query (nothing dropped)

`dice_outcomes.csv`. 100 users per model × configuration × run.

| Model | Run | success (5 valid) | partial (1–4) | failed | no solution (enumeration) | no actionable features | timeout / error (final) |
|---|---|---|---|---|---|---|---|
| CatBoost | genetic (3 seeds, per seed) | 47 | 27 | 0 | 7 | 19 | 0 |
| CatBoost | random | 48 | 26 | 0 | 7 | 19 | 0 |
| EBM | genetic (per seed) | 44–45 | 32–33 | 0 | 4 | 19 | 0 |
| EBM | random | 47 | 30 | 0 | 4 | 19 | 0 |
| LR | genetic (per seed) | 40–41 | 33–34 | 0 | 7 | 19 | 0 |
| LR | random | 48 | 26 | 0 | 7 | 19 | 0 |

(Per-configuration rows are in the CSV; C1 and C2 differ by at most 3 queries per cell.)

- **DiCE found a valid counterfactual in 100% of solvable queries**, with both search methods and for every model and configuration.
- "Partial" means the user has fewer than 5 distinct feasible valid set-ups, or DiCE returned duplicates. It is not a search failure.

## 7. Quality of the DiCE counterfactuals

`dice_quality.csv`, `dice_feasibility_rules.csv`. Values are ranges over models × configurations. "gen." is genetic, "rand." is random.

| Criterion | Genetic | Random |
|---|---|---|
| Valid (frozen model, p < t) | 100% | 100% |
| Feasible: all 10 rules (immutables, cancellation, configuration groups, auto-renew not disabled, **no method 41**, known method, supported set-up, observed discount, derived consistency, n_methods rule) | 100% | 100% |
| Inside the enumerated action space | 100% | 100% |
| Minimal | 99.6–100% | 99.6–100% |
| Sparsity: mean action groups changed | 1.87–1.93 | 1.87–1.93 |
| Proximity: median Gower distance to original (49 features) | 0.053–0.056 | 0.053–0.056 |
| Median margin below threshold (probability) | 0.23–0.24 | 0.22–0.26 |
| **Median set-up support (development users)** | **283–699** | **12,877–14,634** |
| Median kNN distance ratio (CF / original) | 2.19–2.26 | 2.03–2.05 |
| Derived features within development range | 100% | 100% |
| Distinct valid set-ups per successful query | 3.5–3.6 | 3.5–3.6 |
| Median seconds per query | 8–11 | 0.8–1.0 |

**Notes:**
- **Sparsity.** About 1.9 groups are changed because enabling auto-renew usually *requires* a channel switch, a coupled change. Counted as a single action ("set up auto-renew"), almost every counterfactual is a one-action change.
- **Plausibility.** Every counterfactual meets the support rule of at least 20 users, so all are "supported". But genetic search favours rare channels: methods 11, 16, 18, 14 and 19 lead its C1 proposals (`dice_payment_methods_proposed.png`). Random search draws the common ones (40, 37, 31). For a practitioner, the menu should be re-ranked by support. That is a reporting choice and does not affect validity.
- **kNN ratio.** Counterfactuals are about twice as far from real users as the originals. An auto-renew set-up attached to a manual-renewal history (e.g. `auto_renew_share` 1/n) is a less common profile. It is supported at the set-up level, but the full 49-feature profile is rarer.

## 8. Robustness

**Per counterfactual** (DiCE, `dice_quality.csv`):

| Check | Range over models × configurations × methods |
|---|---|
| Valid under all three models | 94.1–98.5% |
| Valid under every admissible n_payment_methods value | 98.2–100% |
| Valid under a ±3-day timing perturbation (days since last transaction / to expiry / since last listen, shifted coherently) | 91.8–100% |
| Margin ≥ 0.05 | 94.9–100% |
| **All of the above** | **90.3–98.1%** |

- EBM's counterfactuals are the most fragile (90–96%). Its shape functions have sharp steps in `days_to_expiry` and `days_since_last_txn` (`kkbox_xai_report.md` §3), so a 3-day shift can cross a step.
- At customer level (§5), 73.0–73.9% of all flagged users have at least one fully robust counterfactual. Almost every user who has a valid one also has a robust one.

**Run-to-run stability** (`dice_run_stability.csv`; Jaccard similarity of the sets of proposed valid set-ups, per user):

| | CatBoost | EBM | LR |
|---|---|---|---|
| Genetic seeds (pairwise), C1 / C2 | 0.63 / 0.56 | 0.64 / 0.60 | 0.63 / 0.54 |
| Genetic seed 0 vs random, C1 / C2 | 0.37 / 0.42 | 0.40 / 0.45 | 0.37 / 0.41 |

Both runs always found valid counterfactuals (no one-sided pairs). They often found *different* valid set-ups, because many equivalent channel options exist and DiCE returns only 5. The *kind* of change is stable: about 97% of proposals enable auto-renew in every run.

## 9. Actionability

`dice_actionability.csv`; valid counterfactuals, all runs.

| Category | CatBoost | EBM | LR |
|---|---|---|---|
| Enable auto-renew (with a coupled channel switch where required) | 2,097 | 2,074 | 2,063 |
| Switch payment channel only | 0 | 72 | 32 |
| Discount only (C2) | 22 | 28 | 14 |
| Auto-renew + discount (C2) | 0 | 1 | 0 |

- **Enabling auto-renew** is a clear customer action that a service can prompt. It is the most actionable change available.
- **A channel switch** is a customer action, but the method codes are anonymous in the data. A proposal such as "use method 16" says which code the model favours, not what that channel is or whether it can be offered.
- **A discount** is a service action with a cost, and it was only explored at price points actually observed for the same plan.

## 10. DiCE vs random search vs exact enumeration (baseline comparison)

`dice_vs_enumeration.csv`, `dice_vs_random_vs_enumeration.png`; solvable queries only.

| | Genetic (per seed) | Random |
|---|---|---|
| Found a valid counterfactual | 100% | 100% |
| Found at least one minimal counterfactual | 100% | 100% |
| Enumeration finds a solution with fewer action groups | 0–1.7% | 0% |
| Share of all minimal set-ups returned | 57–61% | 58–60% |
| DiCE output inside the enumerated valid set | 100% | 100% |
| Enumeration finds a lower-risk valid set-up (C1) | 4–57% | 0–62% |

- With a small, fully enumerable action space, **DiCE adds no validity or minimality over exhaustive enumeration**. Enumeration is cheaper (under 1 s per user, against about 10 s per genetic query) and complete.
- DiCE's value here is a short, diverse menu. Its drawback is that the menu is not ranked by prevalence.
- Random search is 10 times faster than genetic, equally valid, and proposes better-supported channels.
- Neither method optimises for the lowest risk; both stop once the threshold is crossed. For CatBoost and LR, the C1 risk after enabling auto-renew is nearly identical across channels, so "lower-risk" differences are small.

## 11. Worked example (pilot user, February row 33554; manual renewal, method 38, 30-day plan at 149)

- **Original risk:** CatBoost 0.283, EBM 0.306, LR 0.319. All three flag the user.
- **C1 minimal options:** 14 coupled changes of the form "enable auto-renew with channel X", for X ∈ {11, 14, 16, 18, 19, 23, 27, 31, 34, 37, 39, 40, …}.
  - CatBoost risk is **0.023 for every X**.
  - EBM: 0.020–0.171. LR: 0.049–0.069.
  - All are valid under all three models.
- **DiCE genetic (seed 0, CatBoost)** returned 4 of these, with channels 14, 27, 16 and 11. Their support is 254, 1,047, 261 and 35 users. All are robust.
- **Random search** returned channels 40, 37, 31, 39 and 34, each with support in the thousands.

## 12. Interpretation and limitations

### 12.1 Why "enable auto-renew" dominates, and why this is not a retention effect

- The KKBox churn label is `is_churn = 0` if and only if a renewal follows within 30 days of expiry (`kkbox_target_report.md` §2). An active auto-renew subscription renews automatically at expiry unless the user cancels.
- The frozen models therefore learned an association that is partly **mechanical**: auto-renew users are, almost by definition, the ones whose next renewal appears in the data.
- A counterfactual that "turns on auto-renew" mostly moves the user into that group. It does **not** show that persuading a user to enable auto-renew would keep an otherwise departing customer: such a user could still cancel.
- This is the strongest reason the results must be read as model behaviour only.

### 12.2 Other limitations

- **The reading of "current set-up".** The actionable features are attributes of the last transaction. Treating them as the current set-up is the only defensible reading under the immutability rules, but the counterfactual remains a hypothetical about the prediction date, not a timed intervention.
- **Anonymous payment codes.** Channel proposals cannot be translated into business actions without KKBox's own code mapping.
- **Support threshold of 20** (fixed in advance). Higher thresholds would remove the rare channels (11: 35 users; 16: 267; 18: 396) that dominate genetic proposals, but would not change customer-level feasibility, because common auto-renew channels (40, 37, 31, 34) are always available.
- **kNN distance.** The counterfactual profiles are about twice as far from real users as the originals (§7). The set-up is observed, but the full combination with the user's history is rarer.
- **Cancellers (14.7%) are outside scope by design**, because their cancellation is immutable. Whether any action could retain them cannot be studied with this model and these rules.
- **`n_payment_methods`** is not exactly recomputable. Results are reported under the primary rule and confirmed under the alternatives (98–100% agreement).
- **Timing perturbation.** The ±3-day perturbation shifts timing features coherently, but it does not recompute window counts (e.g. txn_count_90, active_days_30). It is a perturbation check, not a re-derivation at a new date.
- **Sample.** DiCE ran on 100 of 1,703 eligible users; enumeration covers all of them. 24 sample users come from the XAI common set, which was drawn stratified by the February label. That dependence is inherited and disclosed; no outcome was used in this phase.
- **The December anomaly** is respected: method 41 is never proposed (§5 diagnostic). The final models still treat method 41 as protective (`kkbox_xai_report.md` §8).

## 13. Incidents, errors and changes

1. **DiCE genetic needs at least one continuous feature.** With only the three categorical action features, dice_ml 0.12's proximity loss failed on an empty array.
   - **Fix (no library change):** one immutable continuous column (`days_to_expiry`) is passed alongside. It is never varied, so its proximity term is always 0, and the wrapper ignores it because the user's own vector supplies every non-action feature.
2. **DiCE genetic crash on tiny action spaces.** In the first full run, **398 of 1,200 genetic queries** raised `ValueError: empty range for randrange()`. The genetic loop de-duplicates its population and then calls `randrange(len/2)`, which is `randrange(0)` when one member is left.
   - **Fix** (`src/cf_kkbox/dice_fix.py`): inside DiCE's genetic module only, `randrange(n < 1)` becomes `randrange(1)`. Every other call is delegated unchanged to the same global random stream.
   - Tests confirm the stream is identical when n ≥ 1, and that a genetic query on the smallest solvable action space now succeeds.
3. **Laptop sleep.** About 17:12–17:41 during the run; 6 queries were recorded as timeouts.
4. **Rerun.** The 431 queries whose latest record was an error or a timeout were rerun with the fix (25 min). All returned.
   - The original failed records remain in `full/records.jsonl` as an audit trail.
   - Evaluation uses the latest record per query, and nothing was dropped.
5. **A syntax error** in the first version of the rerun function (a broken string literal) was caught by test collection before use, and fixed.

## 14. Preservation and tests

- **Before execution:** 137 protected files were hashed in `run_logs/cf_kkbox_pre_run_sha256.txt`:
  - the 13 frozen KKBox artefacts and 7 inputs;
  - the December-stage CatBoost;
  - the February and December predictions and the 13 February test outputs;
  - every file under `outputs/xai/kkbox/` and `outputs/figures/xai_kkbox/`;
  - the modelling and XAI reports.
- **After execution** (2026-11-18 18:15; `outputs/cf/kkbox/verify_after.json`):

  | Item | Files OK |
  |---|---|
  | Counterfactual pre-run manifest | 137 / 137 |
  | `verify_frozen` | 13 / 13 |
  | `verify_inputs` | 7 / 7 |
  | KKBox XAI pre-run | 23 / 23 |
  | February test outputs | 13 / 13 |
  | Telco XAI pre-run | 17 / 17 |
  | Telco Phase 5 | 28 / 28 |
  | Telco frozen configuration and calibrators | OK |

- No model was retrained or recalibrated. February predictions, XAI outputs and Telco artefacts are unchanged. There are no git commits.
- **Tests** (`tests/test_cf_kkbox.py`, 19):
  - feature roles and the required immutables;
  - exact derived-feature identities and propagation;
  - auto-renew share coherence;
  - the action space respecting every constraint, in both configurations;
  - the checker rejecting method 41, edited history, edited listening, stale derived features, out-of-configuration and unobserved price changes;
  - canceller actions being rejected;
  - the DiCE wrapper scoring feasible rows exactly and blocking method 41;
  - enumeration validity and minimality;
  - timing perturbation and Gower properties;
  - DiCE reproducibility and the crash fix;
  - saved-output tests: design, all counterfactuals feasible and never 41, every valid DiCE output inside the enumeration, all 2,400 queries kept, and protected hashes.
- **Full suite: 235 / 235 pass** (216 existing + 19 new; 2026-11-18, `run_logs/cf_kkbox_full_tests.log`).

## 15. Files and reproduction

| Path | Content |
|---|---|
| `src/cf_kkbox/` | `config.py`, `features.py` (classification, action space, recomputation, checker), `models.py` (wrapper), `design.py`, `enumeration.py`, `generate.py`, `dice_fix.py`, `evaluate.py`, `summarise.py`, `run.py` |
| `outputs/cf/kkbox/design.json`, `sample_manifest.csv`, `feature_classification.csv` | Eligible users, the DiCE sample and pilot, the feature classification |
| `outputs/cf/kkbox/enumeration/` | `scenarios_approved.parquet` (every scenario × 3 models), `summary_approved.csv`, `summary_diagnostic_method41_allowed.csv` (labelled diagnostic) |
| `outputs/cf/kkbox/full/` (and `pilot/`) | `records.jsonl` (raw DiCE records, audit trail), `queries.csv`, `counterfactuals.csv`, `benchmark_vs_enumeration.csv`, `stability_runs.csv` |
| `outputs/cf/kkbox/tables/` | 13 summary tables cited above |
| `outputs/figures/cf_kkbox/` | 5 figures |
| `outputs/reports/run_logs/cf_kkbox.log`, `cf_kkbox_pre_run_sha256.txt` | Run log; pre-run hashes |

Reproduce from the project root with `PYTHONPATH=.`:
1. `python -m src.cf_kkbox.run --stage manifest`, then `--stage design`, then `--stage enumerate`.
2. `python -c "from src.cf_kkbox import run; run.dice('full')"`.
3. `python -m src.cf_kkbox.run --stage evaluate`, then `--stage summarise`, then `--stage verify`.

## 16. Proposed next step (awaiting approval)

**Cross-dataset comparison (Telco vs KKBox)** of performance, explanation quality and counterfactual feasibility, followed by the dissertation write-up. One finding should carry into that comparison:
- In both datasets, the dominant counterfactual lever is a **contractual/renewal commitment**: Contract in Telco, auto-renew in KKBox.
- In both cases it is closely tied to how churn is defined.
