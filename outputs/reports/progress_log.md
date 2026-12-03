# Progress Log

Status legend: ✅ done · 🟡 proposed / awaiting approval · ⬜ not started

## 2026-11-19 (final verification stage): full-text register and reference resolution ✅ · NOT submission-ready 🟡

### Done (text and references only; no code, data, results or artefacts changed)
- **New:** `outputs/reports/full_text_reading_register.md`.
  - No source PDF was available locally.
  - Open-access full texts were downloaded from official routes to the session scratch folder (not stored in the project), using `pypdf` installed in the scratchpad only, not the project environment.
  - Full texts were checked for 17 sources, with PDF page numbers for the supporting passages.
  - **11 sources remain abstract-only.**
- **Full-text results:**
  - Hooker ROAR confirmed (the §2.6 [AUTHOR] note was replaced).
  - Krishna metrics confirmed; its rank correlation uses Spearman's coefficient (§2.6 wording corrected).
  - **Gani Joy et al. report a qualitative EBM–SHAP agreement check** that the abstract does not mention. Table 2.1 and the §2.11–2.12 counts were revised from two to three qualitative evaluations; the "no quantitative test" finding still holds.
- **References resolved:**
  - GDPR: full title and OJ L 119, 4 May 2016, pp. 1–88 (EU Publications Office metadata).
  - KKBox: 2017, WSDM Cup 2018 (official WSDM page).
  - Alam: "Udddin" as printed.
  - **Krishna et al.: now 2024, TMLR.**
  - Conference entries standardised.
  - Gower and Wilcoxon page ranges still unconfirmable; DOI kept.
- **Status:** 62 entries: 60 verified, 2 partially verified; cross-check passed.
- **Dissertation edits:**
  - abstract (198 words) now states the 13-study screening without generalising;
  - §1.1 and §2.11–2.12 limited to the screened set, with full-text and abstract counts;
  - Table 2.1 has a "text examined" column;
  - four unsupported generalisations reworded;
  - front-matter placeholders list the student's personal items.
- `reference_verification_report.md` §7, `evidence_checklist.md` (R10–R24, N1, section X) and `dissertation_draft_full.md` updated.

### Pending (student): checklist section X
- 🟡 Read the 11 abstract-only sources.
- 🟡 Front sheet and the declaration of originality and AI use.
- 🟡 Word limit and Critical Self-Evaluation.
- 🟡 Repository link.
- 🟡 Specification appendix.
- 🟡 §9.4 regulatory source.
- 🟡 Gower and Wilcoxon pages.
- 🟡 Final tag and marker removal; Word/PDF formatting.

## 2026-11-19 (night): Academic corrections applied ✅ · author checks pending 🟡

Report: `outputs/reports/academic_corrections_change_report.md`.

### Done (text and references only; no code, data, results or artefacts changed)
- **References:**
  - Platt corrected to 2000, 'Probabilities for SV machines'; in-text updated.
  - GDPR entry reformatted to match its in-text form (OJ details left as a placeholder, not guessed).
  - Unconfirmable NeurIPS, Gower and Wilcoxon page ranges removed.
  - Shapley pp. 307–318; Wachter pp. 841–887 confirmed; Efron and Tibshirani publisher corrected.
  - Telco dataset now BlastChar (2018), attributed to IBM sample data (confirmed from Kaggle's dataset record).
  - DOIs added.
- **Chapter 2** rewritten as prose (about 4,500 words), covering label construction, drift, fairness and uplift.
- **Research gap reframed** on a documented abstract-level screening of 13 churn studies (Table 2.1, Appendix H). The unsupported literature claims are removed.
- **25 new sources**, each confirmed against bibliographic records, with claims limited to abstracts.
- **Attribution fixes:** §1.1, §3.4, §3.6.4, §4.1.1, §4.3, §5.6, §8.2, §8.3.1, §8.4, §9.2 and the abstract (192 words). The Ahmad "XGBoost best" claim was removed (not in the abstract).
- **Cross-check:** 62 entries, 57 verified and 5 partially verified; every entry cited; every citation matched. `dissertation_draft_full.md` rebuilt.
- **Checklist:** R5–R15 updated; R20–R22, N1 and N2 added; L items and C6 updated.

### Pending (author)
- 🟡 GDPR OJ reference.
- 🟡 KKBox competition year.
- 🟡 Gower and Wilcoxon page ranges.
- 🟡 Alam author spelling.
- 🟡 **Full-text reading of the screened and new sources (N1).**
- 🟡 Remove the tags and placeholders before submission.

## 2026-11-19 (evening): Reference verification and literature review audit ✅ · corrections awaiting the author 🟡

### Done (audit only; no dissertation text, reference entry, result or code changed)
- **`outputs/reports/reference_verification_report.md`.**
  - All 37 reference entries were checked against authoritative records: Crossref DOI metadata, official NeurIPS BibTeX, PMLR, the JMLR index, publisher pages, the arXiv API, legislation.gov.uk and the dataset URLs. OpenAlex was used as a cross-check only.
  - Result: **24 verified, 12 partially verified, 0 unverified, 1 incorrect** (Platt: the authoritative record gives 2000 and the chapter title "Probabilities for SV machines").
  - No reference added from memory is fabricated.
  - Citation cross-check: every entry is cited, and every citation has an entry. The exception is the GDPR citation-form mismatch.
- **`outputs/reports/literature_review_audit.md`** (L1–L22). High priority: the "single SHAP plot" claim and the research-gap claims (§2.5) are uncited claims about the churn literature. Also flagged:
  - overgeneralisations about boosting and EBM;
  - an overstated Ascarza paraphrase (§5.6);
  - an attribution risk (§8.2);
  - missing critical comparisons.
- **`evidence_checklist.md`:** R1–R6 and R8 annotated; R9–R19 added; new section L.

### Pending (author)
- 🟡 Correct Platt; resolve the GDPR format.
- 🟡 Confirm or remove the NeurIPS page ranges and the unconfirmed end pages.
- 🟡 Fix the dataset entries; add DOIs.
- 🟡 Run and document a structured churn-XAI literature search to support or soften §2.5.

## 2026-11-19 (later): Dissertation consistency update: dashboard statements and abstract ✅

### Done (documentation only; no results, numbers or artefacts changed)
- **Abstract** (`00_front_matter.md`) rewritten from 461 to **189 words** (UWS limit 200). Only reported results are used:
  - Telco 7,043 customers;
  - SHAP–LIME top-5 overlap 0.71–0.85 vs 0.42–0.52;
  - valid counterfactuals for 96% / 73.9% of flagged customers;
  - the EBM matched the boosted trees on Telco only.
- **Outdated dashboard statements corrected:**
  - §1.3 objective 5;
  - §9.1 item 4, now "Dashboard scope";
  - §10.2 table;
  - §10.3 item 3, now "Dashboard extensions".
- **Related consistency fixes:**
  - §3.8 code structure (dashboard added);
  - §3.9 test table (264 tests, including `test_dashboard.py`);
  - Appendix F (264 tests; launch command);
  - `outputs/dissertation/README.md`.
- **Unchanged research limitations:** retraining stability, per-counterfactual value and the Telco fairness check are still reported as not done.
- **Checklist:** F7, C12 and S2 updated. `dissertation_draft_full.md` regenerated.
- **Final search:** no "not implemented", "not built", "planned dashboard" or "not completed" statement about the dashboard remains.

## 2026-11-19: Streamlit dashboard complete ✅ (built and tested 2026-11-18, about 20:50–21:10) · dissertation documentation updated ✅

### Done
- **Dashboard** (`app.py` plus `dashboard/data.py`): a presentation layer over saved, frozen outputs only. No retraining, rescoring, explanation or counterfactual regeneration, and no raw KKBox logs. It replaces the legacy placeholder `app.py`. Launch with `streamlit run app.py`.
- **Four sections:**
  1. Project overview and model performance;
  2. Customer explorer (saved test-cohort predictions);
  3. Explainability: global top-10 SHAP; local saved SHAP and LIME with R² warnings, agreement and stability;
  4. Counterfactual analysis: saved scenarios, with the Telco short-tenure warning, the KKBox auto-renew label caveat and method 41 never shown.
- **Tests:**
  - 29 new tests in `tests/test_dashboard.py`; full suite **264 / 264 pass**.
  - `app.py` imports cleanly.
  - A headless `streamlit run` passed the health check. All four sections for both datasets, plus the local view, rendered in a headless browser without exceptions (screenshots inspected).
- **Preservation:** a SHA-256 snapshot comparison before and after showed no change under `outputs/`, `data/`, `src/` or `tests/`, apart from the new test file. Changed files: `app.py`, `README.md`, and `requirements.txt` (`plotly` added).
- **Documentation (2026-11-19):**
  - `outputs/dissertation/12_appendices.md`: Appendix G rewritten for the completed dashboard.
  - `evidence_checklist.md`:
    - C4 marked implemented, with its evidence;
    - C12 lists the outdated dashboard statements still in other chapters;
    - F1, F3 and F7–F15 record the UWS *Final Report Guidelines 26-27*;
    - section W records the writing and referencing requirements.
  - `dissertation_draft_full.md` regenerated.

### Pending
- 🟡 Revise the outdated dashboard statements (checklist C12).
- 🟡 Abstract to ≤ 200 words (F7).
- 🟡 Confirm the individual-report word limit and the Critical Self-Evaluation requirement (F12).
- 🟡 Public repository link (F13).
- 🟡 Reference verification (R2–R4, W10).

## 2026-11-18 (late): Telco vs KKBox comparative analysis ✅ · dissertation draft ✅ · awaiting review 🟡

Approval: final comparative analysis and dissertation, approved.

### Done
- **Stage 1:** `outputs/reports/telco_kkbox_comparative_analysis.md`, a synthesis of the completed reports with no new computation. It covers:
  - datasets, labels, prevalence and time structure;
  - performance and model rankings;
  - SHAP, LIME and other explanation methods;
  - stability, agreement and faithfulness;
  - counterfactuals, and DiCE against enumeration and random search;
  - practical implications;
  - research-question and objective coverage.
  
  It ends with an evidence-gap list (G1–G9).
- **Stage 2:** dissertation draft in `outputs/dissertation/`:
  - chapters 1–10, references, appendices (about 21k words including references and appendices);
  - `dissertation_draft_full.md`;
  - `evidence_checklist.md`.
- **Checks:**
  - Telco test and KKBox February table values were cross-checked against the saved CSVs.
  - Figure links were checked.
  - Figures 4.1 and 4.2 were inspected; the Figure 4.2 caption notes that its cohort counts come from the Phase-1 audit labeller.

### Not done (reported as gaps, not claimed)
- Stability under model retraining.
- Per-counterfactual value.
- Telco fairness check.
- Streamlit dashboard: `app.py` is a legacy placeholder.
- No UWS formatting guide was found.
- Literature review and added citations need author verification.

### Checks
- No code changed; nothing retrained or rerun.
- **Full suite 235/235 pass.**
- A SHA-256 snapshot of all 996 files in `outputs/`, `data/`, `src/`, `tests/` and the root files, taken before writing and compared afterwards: **0 changed, 0 removed**. 17 files added (the new reports and draft). This log entry was added after the comparison.

## 2026-11-18 (evening): KKBox counterfactuals (DiCE) ✅ · report awaiting review 🟡

Report: `kkbox_counterfactual_report.md`. Approval: KKBox counterfactual analysis (DiCE), approved (the explanation phase was approved at the same time).

### Done
- **Code:** `src/cf_kkbox/` reuses the Telco Phase 5 worker pool, DiCE decode patch and rescaling.
- **Pre-run hashes:** 137 protected files hashed before execution.
- **Feature classification (49):**
  - 35 immutable history: timing, counts, cancellation, all 19 listening features, plan history;
  - 3 actionable: auto-renew 0 → 1; payment method (supported set-up, never 41); amount paid (C2 discount only, observed price points);
  - 9 derived, recomputed exactly (`n_payment_methods` by rule, with alternatives);
  - 2 excluded: plan days and list price.
- **Users:** 1,703 February users flagged by all three models. Exact enumeration covers all of them; DiCE ran on a sample of 100 (C1/C2 × 3 models × genetic seeds 0–2 + random = 2,400 queries).
- **Feasibility (enumeration):**
  - a valid counterfactual exists for 74.0% (CatBoost), 75.8% (EBM) and 74.0% (LR) of flagged users; 73.9% under all three models; robust for 73–74%;
  - almost always by enabling auto-renew, with a coupled channel switch where needed;
  - no solution for 14.7% cancellers, 3.1% with no supported set-up and 6–8% with alternatives that are not enough;
  - allowing method 41 would add 0 users;
  - C2 discounts add no solvable user.
- **DiCE:**
  - valid counterfactual in 100% of solvable queries;
  - all 6,403 counterfactuals feasible (10 rules) and inside the enumerated space; 99.6–100% minimal;
  - genetic search proposes rare channels (median support 283–699 users, against 12,877–14,634 for random);
  - seed Jaccard 0.54–0.64.
- **Tests and checks:**
  - 19 new tests; full suite **235/235**.
  - Hashes after execution: counterfactual manifest 137/137, frozen 13/13, inputs 7/7, KKBox XAI 23/23, February outputs 13/13, Telco XAI 17/17, Telco Phase 5 28/28, Telco frozen configuration OK.

### Incidents
- DiCE genetic needed a continuous feature: a passive, never-varied `days_to_expiry` column was added.
- A dice_ml 0.12 `randrange(0)` crash on tiny populations hit 398/1,200 genetic queries. Fixed by a minimal, stream-identical shim (`dice_fix.py`, tested), and 431 queries were rerun (including 6 timeouts caused by the laptop sleeping at about 17:12–17:41). The failed records are kept as an audit trail.

### Pending
- 🟡 Review of `kkbox_counterfactual_report.md`.
- 🟡 Cross-dataset comparison and dissertation write-up.

## 2026-11-18: KKBox explanation phase ✅ · report awaiting review 🟡

Report: `kkbox_xai_report.md`. Approval: KKBox explanation phase, approved (the modelling phase was approved at the same time).

### Done
- **Code:** `src/xai_kkbox/` (config, core, lime_kk, compute, december, analysis, figures, run) reuses the Telco XAI components: ranking metrics, bootstrap CIs, SHAP estimator and faithfulness design.
- **What was explained:** all six frozen final models; CatBoost is the reference.
  - Population: February 2017. 1,315 users explained with SHAP (600 seen + 600 unseen, population-weighted, plus a 120-user common set).
  - SHAP background: 100 Aug–Dec 2016 development rows.
- **Correctness:**
  - SHAP additivity ≤ 4.4e-7.
  - EBM and LR equal the exact interventional values (unclipped: 1.7e-15). The difference on the clipped log-odds scale is explained by the ±13.8 clip.
  - Native TreeSHAP global τ 0.86–0.94.
- **Main results:**
  - Renewal-state features dominate in every model: auto-renew, days since last transaction, days to expiry, payment method, cancellation.
  - Listening matters as a 16-feature group (0.08–0.18 PR-AUC).
  - Unseen users get larger, transaction-led attributions.
  - LR's individual rankings are distorted by collinear transaction features (individual |SHAP| sum 0.199 against a net of 0.023).
- **SHAP–LIME agreement (local):** top-5 overlap 0.42–0.52; direction agreement 99.6–100%. LIME ranks the rare `last_txn_is_cancel` first for almost every user; LIME median R² 0.28–0.58.
- **Stability:** SHAP seed top-5 overlap 0.89–0.95; background 0.81–0.87; LIME τ 0.37–0.60. Global SHAP bootstrap τ ≥ 0.96.
- **Faithfulness:**
  - Local: SHAP top-k features beat random sets everywhere; LIME's top-1 is barely better than random.
  - Global: top-k sets beat the 95th percentile of random sets in 35 of 36 comparisons; the exception is LR's SHAP top three.
- **December diagnostic (separate):**
  - Spike churners were explained like loyal users (cosine 0.99).
  - The final model still treats method 41 as protective in February (−0.0096 vs −0.0094 for the December-stage model).
- **Tests and checks:**
  - 18 new tests; full suite **216/216**.
  - Hashes OK: KKBox pre-run 23/23, frozen 13/13, inputs 7/7, February outputs 13/13, Telco XAI 17/17, Telco Phase 5 28/28, Telco frozen configuration OK.

### Incidents
- The compute stopped at 22:24 on 2026-11-17 with no error (laptop sleep or shutdown). It resumed 2026-11-18 10:13 and finished 15:52 with no lost work. Total about 8.6 h wall time.
- Fixed the EBM shape-function figure (binary features) and the header and legend layout; all 14 figures were inspected.

### Pending
- 🟡 Review of `kkbox_xai_report.md`.
- 🟡 Approval for KKBox counterfactuals (DiCE), proposal in report §13.
- ⬜ Cross-dataset comparison; dissertation write-up.

## 2026-11-17: KKBox modelling end-to-end ✅ · report awaiting review 🟡

Report: `kkbox_modelling_report.md`. Approval: "EXECUTION TASK: COMPLETE KKBOX MODELLING END-TO-END".

### Done
- **Tuning** (2026-11-16 15:24–19:13): grouped 3-fold CV (groups = msno) on Aug–Oct 2016. **95/95 trials complete, 0 failed.**
  - Best CV PR-AUC: LightGBM 0.6426, CatBoost 0.6425, XGBoost 0.6415, EBM 0.6346, LR 0.6084, DT 0.6034.
- **Calibration and thresholds** (OOF only): **no Platt adopted** for any model (Brier gain < 1%; OOF ECE ≤ 0.002). F1 thresholds 0.27–0.30.
- **December validation** (fit Aug–Oct): reference = **CatBoost**, PR-AUC 0.616 [0.604, 0.627]; XGBoost and LightGBM tied; LR, EBM and DT significantly lower.
  - ROC-AUC fell from about 0.93 (CV) to 0.75–0.79.
  - Diagnosed as a December-only churn spike among auto-renew payment-method-41 users: 0.6–1.0% → 3.6% → 1.0% in February (`diagnostics.py`, descriptive).
- **Freeze and refit** on Aug–Dec (414,095 rows). 13 frozen artefacts hashed before February was loaded. The EBM refit took 1.8 h.
- **February 2017 scored once** (2026-11-16 21:51): CatBoost PR-AUC **0.448 [0.430, 0.467]**, ROC-AUC 0.861, recall in the top 10% 0.693, Brier 0.0247.
  - Seen users: 0.301. Unseen users (7,333, 14.4% churn): 0.682.
  - Calibration holds. CatBoost is significantly ahead of all models (by only 0.004–0.005 over LightGBM and XGBoost).
  - Prevalence disclosure recorded in `test_run.json`.
  - Output hashes recorded in `run_logs/kkbox_test_outputs_sha256.txt` (file mtimes 21:51–22:07, untouched since).
- **Sensitivity analyses:**
  - A (53 features): ≤ +0.003.
  - B (log1p trend): identical for tree models and EBM.
  - C (original-only labels): same ranking.
  - D (official labels): 98.77% agreement; CatBoost 0.410 against official labels.
  - E: class weights and SMOTE worse or tied in every comparison. SMOTE with LightGBM: −0.061 February PR-AUC.
- **Hypothetical value:** top 10% beats random targeting in all scenarios. Net value is positive in only 15 of 108 February scenarios (cheap, effective offers).
- **Figures (5), tables (3), tests:** see §12 of the report.

### Incidents and deviations
- The laptop slept for about 3.6 h overnight during E (SMOTE with LightGBM). The run continued after waking with no lost work.
- SMOTE with LightGBM took about 9.6 compute-hours.
- `run.sensitivity` was reordered after the freeze so EBM runs last. Frozen artefacts and February outputs are unaffected (hashes verified).
- The F1 threshold proved unstable under near-identical OOF vectors (CatBoost 0.275 vs 0.315 in B). Reported.

### Pending
- 🟡 Review of `kkbox_modelling_report.md`. KKBox explanations (Phase 3/4 for KKBox) **not started**, awaiting approval.

## 2026-11-16 (final): Phase 5 approved ✅ · editorial corrections applied ✅

Approval: "Phase 5 report review is complete. The analysis and results are approved, subject to three minor editorial corrections."

### Done (wording only, in `telco_counterfactual_report.md`)
1. **§10:** "training customers" / "training data" changed to "model-development reference population (training + validation, n = 5,634)". The matching population and counts are unchanged.
2. **§11 limitation 3:** "scores do not rest on observed customers" replaced. When exact-match support is sparse, predictions rely more heavily on generalisation from customers with different feature combinations. Added an explicit note that sparse exact-match support differs from nearest-neighbour proximity (Gower 5-NN ratio).
3. **§11 limitation 3:** a new point states that the strict-support result depends on the selected matching features and the ±6-month tenure window.

### Final checks
- **166/166 tests pass.** 17/17 frozen-artefact hashes identical; 28/28 primary Phase 5 output hashes identical.
- No numbers, tables, figures, definitions or classifications changed. No Git operations. Dashboard development not started.

## 2026-11-16 (later): Phase 5 supplementary stricter-support sensitivity ✅ · awaiting review 🟡

Report: `telco_counterfactual_report.md` §10 (plus limitation 3 in §11). Approval: full experiment approved; "Implement a supplementary stricter-support sensitivity analysis only."

### Done
- **Definition:** exact-match count of train + val customers (n = 5,634) on Contract (after the change), InternetService and PaymentMethod (after the change), with tenure in an inclusive ±6-month window (not binned). Passes if ≥ 10. Sensitivity realistic = primary realistic AND strict ≥ 10.
- **Primary analysis untouched:** 28 primary output files hashed beforehand (`run_logs/cf_telco_primary_sha256.txt`) and unchanged afterwards. The 17 frozen hashes are OK. Nothing was regenerated or retrained.
- **Results (C1, CatBoost / EBM / LR):**
  - Counterfactuals with < 10 matches: 79 / 83 / 80%; with zero matches: 45 / 48 / 48%.
  - Strict pass rate: 21 / 17 / 20%, against 100% under the primary rule.
  - Realistic rate: 51 / 45 / 62% → **13 / 10 / 15%**.
  - Customers with a realistic scenario: 100 / 97 / 99% → **54 / 51 / 59%**, about the Contract-fixed (C2) level.
  - C2 is unaffected (100% pass).
  - Tenure ≤ 6 with a Contract upgrade: 100% have < 10 matches.
- **Code:** `src/cf_telco/support_sensitivity.py`; outputs in `outputs/cf/telco/full/support_sensitivity/`; figure `support_sensitivity.png`.
- **Tests:** 7 new; **166/166 pass.**

### Caveats
- Contract is matched in addition to the three requested features, to stay consistent with the definition reported in §6. A no-Contract count is also reported (median 63–69).
- Zero exact matches ≠ invalid counterfactual. The measure is an exact-match count, not a nearest-neighbour or density measure, and it depends on the chosen features and window.

### Pending
- 🟡 Review. Dashboard development not started (as instructed).

## 2026-11-16: Phase 5 full 100-customer counterfactual experiment ✅ · report awaiting review 🟡

Report: `telco_counterfactual_report.md`. Approval: "Phase 5 — Approval for Full 100-Customer Counterfactual Experiment" (P5.1–P5.5).

### Done
- **Run:** 3,600 query records (100 customers × 3 models × C1/C2/S1 × genetic seeds 0–2 + random).
  - Exact enumeration ran first (182,616 scenario × model rows, 26 min).
  - 600 records fell in no-solution cells and were recorded without calling DiCE; 3,000 DiCE queries ran in 1 h 42 min.
  - **0 failed, 0 timeouts, 0 errors.** The 17 frozen hashes are OK before and after.
- **Benchmark integrity:** every DiCE counterfactual appears in the enumeration as valid (1.0), and direct and enumeration minimality agree (1.0).
- **Key results:**
  - At least one valid scenario exists for 100 / 97 / 99% of customers in C1 (CatBoost / EBM / LR), against 54 / 45 / 58% with Contract fixed (C2). For all three models at once: 96% vs 40%.
  - A Contract upgrade is required for 41–52% of customers.
  - Genetic search reaches the true minimum number of changes in about 99% of queries; random search misses it in 17–28%.
  - Only 49–68% of genetic counterfactuals in C1 are minimal; minimality is the only realistic criterion that binds.
  - The support ≥ 10 criterion always passes (minimum 14). Short-tenure Contract upgrades have only about 2% of the original's support and **zero** profile-matched training customers, so the model is extrapolating (reported as a limitation).
  - S1: 0.05–0.47% of counterfactuals have ChargesDeviation out of range (flagged, not clipped); conclusions are unchanged.
- **Code:** `src/cf_telco/summarise.py` (tables, supplementary support detail, 4 figures, visually checked). **Tests 159/159 pass.**

### Pending
- 🟡 Review of the report. Decision on whether to add a stricter-support sensitivity variant (report §12; would need new approval).

## 2026-11-15 (later): Phase 5 implementation, tests and 3-customer pilot ✅ · full run awaiting approval 🟡

Report: `telco_counterfactual_pilot_report.md`. Approval: "Phase 5 — Approval to Implement DiCE Counterfactuals" (D5.1–D5.6; stop after the pilot).

### Done
- **Code:** `src/cf_telco/` (config, features, models, dice_patch, design, generate, evaluate, run). The full stage is locked behind `--confirm-full`.
- **Tests:** 21 new; **151/151 pass.**
- **Sample fixed** (`outputs/cf/telco/design.json`; no test outcomes used): 100 of the 463 customers flagged by all three models, including the 35 from Phase 4. **All 100 are month-to-month.**
- **Pilot:** 108 queries in 26 min. The 17 frozen hashes are OK before and after.
  - All 342 returned counterfactuals are valid on the frozen pipelines and pass every rule.
  - 32 queries failed (24 timeouts, 8 none returned); exhaustive scoring confirms that **all are cases where no valid scenario exists.**
  - Contract dominates: for 2 of 3 customers, no valid scenario exists without a Contract change.

### Issues found and fixed during implementation
1. **Speed:** a genetic query took 230 s. Fixed with a vectorised DiCE `label_decode` (performance only; identical output, tested) and a faster, cached wrapper. Now 7–34 s mean.
2. **Timeout clock** included Windows worker start-up; it now starts when the worker begins the task.
3. **DiCE rounds continuous values** to 2 decimal places; candidate detection tolerates this.
4. **Test bug of mine:** duplicate index labels. Fixed in the test.

### Found in the pilot (see report §6)
- About half of DiCE's distinct change sets contain redundant paid add-ons.
- The highest-risk customer (tenure 1) needs a 4–6 change bundle including a two-year contract.
- LR counterfactuals are often just below the threshold.
- S1 produced 1 counterfactual with ChargesDeviation out of range.
- DiCE's genetic search hangs when no valid scenario exists.

### Pending
- 🟡 Approval of P5.1–P5.6 (report §8: exact feasibility pre-check, enumeration benchmark, minimality, revised realistic-candidate rule, ChargesDeviation range check), then the full 100-customer run.

## 2026-11-15: Phase 5 plan (DiCE counterfactuals) written ✅ · approved; implemented (see entry above)

- Plan: `phase5_counterfactual_plan.md`. Approval basis: "Phase 4 has been reviewed and approved. Proceed with Phase 5" (immutable: tenure, SeniorCitizen, gender, Partner, Dependents; stop and report before the full experiment).
- Read-only checks done for the plan:
  - MonthlyCharges is almost exactly a price list (CV R² 0.9988), so it is recomputed, not varied;
  - 463 test customers are flagged by all three primary models (458 month-to-month);
  - the Contract–tenure association is 0.675, and only 48 of 5,634 train + val customers have a 1- or 2-year contract with tenure ≤ 6.
- **Library pitfall found:** DiCE 0.12 silently resets `stopping_threshold` above 0.5 to 0.25 for target class 0. The plan rescales each model's output so that its frozen threshold maps to 0.5.
- No counterfactuals generated, no new code, nothing changed.
- 🟡 Pending: decisions D5.1–D5.6 (plan §9) and approval of the full experiment.

## 2026-11-15: Phase 4 report written ✅ · Phase 5 plan written (see entry above)

- Report: `telco_xai_report.md` (design, global and local results, scale, stability, faithfulness, incidents, limitations, Phase 5 proposal in §12).
- One exploratory analysis was added and is labelled as not pre-specified: per customer, poorer LIME local fit goes with lower SHAP–LIME agreement (Spearman ρ 0.49–0.68, p < 1e-6, for five models; the tree has ρ 0.18, p = 0.07).
- No new computation; the models and frozen artefacts are untouched.
- 🟡 Pending: approval for Phase 5 (DiCE counterfactuals), including the proposed list of immutable features.

## 2026-11-13: Phase 4, Telco explanations computed and analysed ✅ · written report done 2026-11-15 (see entry above)

Code: `src/xai_telco/` (config written before any explanation was computed). Numeric outputs: `outputs/xai/telco/<model>/`; tables: `outputs/xai/telco/tables/` (17 CSVs); figures: `outputs/figures/xai_telco/` (27 PNGs). All six frozen models are explained; CatBoost, EBM and LR are the pre-specified primary three. Models are only loaded and scored; the pre-run SHA-256 of every frozen model, calibrator, configuration and test file was re-verified (`run_logs/xai_telco_pre_run_sha256.txt`).

### Done
- **Methods:** interventional permutation SHAP over the 19 original features (100 train+val background rows, 3 output scales), LIME (5,000 samples, quartile discretiser, 10 seeds), permutation importance (30 repeats, PR-AUC drop, single features and correlated groups), native explainers (EBM terms, LR coefficients, TreeSHAP) as cross-checks.
- **Exactness checks:** SHAP values sum to the prediction to ≤ 1.3e-14 for every model and customer, except one EBM customer (see incident 2). Permutation SHAP equals EBM's own term contributions and the exact LR attributions.
- **Headline results** (100 common test customers unless stated):

  | | CatBoost | EBM | LR | XGBoost | LightGBM | Tree |
  |---|---|---|---|---|---|---|
  | SHAP–LIME local top-5 overlap | 0.85 | 0.74 | 0.74 | 0.78 | 0.81 | 0.71 |
  | SHAP–LIME local Kendall τ | 0.75 | 0.61 | 0.67 | 0.70 | 0.73 | 0.56 |
  | Stability, SHAP background bootstrap (top-5) | 0.95 | 0.93 | 0.91 | 0.94 | 0.93 | 0.91 |
  | Stability, LIME seed (top-5) | 0.97 | 0.92 | 0.89 | 0.94 | 0.94 | 0.83 |
  | Faithfulness k=1, SHAP local minus random (Δ\|p\|) | 0.087 | 0.081 | 0.082 | 0.087 | 0.094 | 0.133 |
  | LIME local-fit R² (mean) | 0.50 | 0.49 | 0.47 | 0.50 | 0.51 | 0.35 |

  - Signs agree almost perfectly where SHAP and LIME share a top-5 feature (0.99–1.00); disagreement is about ranking, not direction.
  - SHAP-seed variation is negligible (top-5 overlap ≥ 0.98, tree 0.94); the background sample matters more than the explainer seed.
  - Every method's top-k beats size-matched random features for every model and k (Wilcoxon p < 0.001; local and global). Removing the top correlated group also beats random groups (Δ 0.07–0.14).
  - Cross-model: SHAP global rankings agree well (mean τ 0.82; top-5 identical across the primary three); permutation importance agrees least (mean τ 0.70).
  - Output scale: probability vs log-odds rankings agree (global τ 0.92–0.99); CatBoost's Platt calibration barely changes explanations (τ 0.99).
  - Contract and tenure dominate every model; Partner and gender are near zero everywhere.
- **Tests:** 4 new or updated; **130/130 pass.**

### Incidents and corrections
1. **Compute interrupted** on 2026-11-12 at about 21:24 (no process left; cause not logged, most likely sleep or session end). Resumed on 2026-11-13 at 18:29: the stages skip existing outputs, so nothing finished was recomputed. Two resume errors: (a) the first relaunch failed in the launcher before any work, because `runpy` made the worker unpicklable under Windows spawn; (b) only 4 models were relaunched at first, so the decision tree and LR SHAP-stability/faithfulness stages were run separately at 19:57. Both are recorded in `run_logs/xai_telco_compute.log`. Keep-awake was per process only.
2. **EBM additivity, one customer (test row 500).** Residual of 5.2e-6 logit, and up to 2.8e-5 versus EBM's own term contributions. Cause: shap 0.54's tabular masker uses `np.isclose`, not equality, to skip re-scoring. `ChargesDeviation` −9.150000000000091 (test) vs −9.149999999999636 (background row 71) count as equal, but the EBM has a bin edge between them (Δlogit 0.0028). The tests now require exactness everywhere except the 26 test rows identified in advance by this float-near pattern, which get a tolerance of 1e-4; a further test checks that this exception stays small. Negligible for every reported result.
3. **Analysis bug fixed before reporting:** the local faithfulness summary looped over every `k` in the data, including group sizes 2 and 8, which produced 48 empty rows. It now loops over the configured k = 1, 3, 5.
4. **Figure layout:** the subtitle overlapped the title in the three all-model global figures. Fixed and regenerated.

### Notes for interpretation
- Native TreeSHAP differs from the interventional SHAP used here (max |Δ| 0.17–0.30 logit) because it estimates a different quantity (path-dependent, on the model margin). Rankings still agree (global τ 0.93–1.00). This is expected and is not a discrepancy.
- LIME local fits are moderate (R² ≈ 0.5; 0.35 for the tree), which matters when interpreting LIME weights for individual customers.

### Pending
- 🟡 Phase 4 written report (`telco_xai_report.md`), drawing on the tables above.
- 🟡 Approval to begin Phase 5 (DiCE counterfactuals) on the frozen Telco models.

## 2026-11-12 (evening): Step 5, corrected Telco final test evaluation ✅ · Phase 4 awaiting approval 🟡

Full report: `telco_corrected_test_report.md`. Approval: "Approval: Step 5 Final Test Evaluation".

### Done
- **Freeze (19:37):** `frozen_configuration.json` and `frozen_calibrators.joblib`, with SHA-256 in `frozen_configuration.sha256`.
  - Thresholds and the CatBoost Platt calibrator come from the training-only OOF predictions (4,507 rows); they are re-derived and asserted equal to the validation stage.
  - CatBoost is the pre-specified paired-comparison reference.
- **Refit** on train + val (5,634 rows); 6 new files in `outputs/models/telco_corrected/final/`.
- **One-time test scoring (19:42)** of 1,409 customers (374 churners). The run checks the freeze hashes first and refuses to re-score.
- **Results** (test PR-AUC [95% CI]):

  | Model | Test PR-AUC [95% CI] |
  |---|---|
  | EBM | 0.668 [0.615, 0.716] |
  | CatBoost | 0.667 [0.615, 0.715] |
  | XGBoost | 0.664 |
  | LightGBM | 0.658 |
  | LR | 0.631 |
  | Decision tree | 0.622 |

  - ROC-AUC is 0.830–0.847 and Brier 0.135–0.142. Mean p̂ is 0.262–0.268 against a churn rate of 0.265.
  - In paired comparisons with CatBoost, XGBoost, LightGBM and EBM are tied. **LR and the decision tree are significantly worse** on PR-AUC and Brier.
  - Top-10% targeting beats random in all 648 assumption rows (hypothetical, not causal).
- **Subgroup analysis (returning vs unseen):** not applicable to Telco. It is a snapshot, and the customer overlap with train + val is 0. The 7,333 figure is the KKBox count (feature report §8) and is deferred to the KKBox test.
- **Tests:** 7 new; **114/114 pass**.

### Unexpected findings
1. LR fell from 0.666 on validation to 0.631 on test, the largest drop. It was tied with CatBoost on validation and is significantly worse on test. No configuration was changed.
2. As on validation, the decision tree has the highest model-based EV but the lowest label-based value.
3. Refit timings are noisy, varying up to 2× between repeats. The quiet validation timings remain the reference.

### Disclosure
- The test set was scored once before, by the provisional legacy models (2026-11-08). That run is superseded and informed nothing; see report §6.

### Preservation
- Legacy models and metrics, processed Telco data, all KKBox outputs and the 79 part files are unchanged.
- The 82 staged files are unchanged; there are no commits.

### Pending
- 🟡 Approval to begin Phase 4 (SHAP / LIME / permutation importance / EBM) on the frozen Telco models, including the choice of models to explain.

## 2026-11-12: Step 5, corrected Telco modelling, validation stage ✅ · final test evaluation approved and done (see entry above)

Full report: `telco_corrected_validation_report.md`. **The final test set has not been scored.**

### Done
- **Step-4 decisions D4.1–D4.9** recorded in `kkbox_feature_report.md` §11 and the plan §C. No KKBox tables were rebuilt.
- **New package `src/telco_corrected/`;** the legacy scripts are untouched. Split: 4,507 / 1,127 / 1,409 (64 / 16 / 20), each at 26.5% churn; the manifest includes `customerID`.
- **Tuning:** 24 Optuna studies (6 models × {A, B} × none, plus 6 models × B × {balanced, smotenc}), 30 trials each, 5-fold CV PR-AUC on the training split.
- **Out-of-fold calibration:** Platt and isotonic calibrators and F1 thresholds; validation is only scored.
- **Decisions under the pre-registered rules:**
  - variant **B** (tie-break; ΔPR-AUC B − A = −0.0031 [−0.0074, 0.0013]);
  - **no imbalance adjustment** for all models (weighting and SMOTENC inflate p̂ to 0.36–0.41 vs 0.265; SMOTENC is worst everywhere);
  - calibration none for 5 models and **Platt for CatBoost**.
- **Best validation model:** CatBoost (PR-AUC 0.675 [0.618, 0.730]). It is statistically tied with XGBoost, EBM, LR and LightGBM; only the decision tree is worse.
- **Profit bug fixed:** EV now depends on predictions. It is reported together with the label-based value, because model-based EV rewards confident models (the decision tree has the highest EV but a below-average label-based value).
- **Tests:** 31 new; **107/107 pass**.

### Incidents
1. **Laptop slept twice** (20:33–11:51 and 12:40–14:47). The jobs resumed and all studies have 30/30 valid trials. A temporary per-process keep-awake request was used from 14:47; no power settings were changed.
2. **CatBoost runtime:** the search reached deep trees (up to 82 min per study). The total tuning wall time was about 22 h.
3. **Two pipeline bugs found in the benchmark before any real run** and fixed:
   - sklearn mixin order (the scorer received two probability columns);
   - CatBoost `cat_features` breaking `clone`.
4. **Figure layout:** legend and label collisions were found on visual inspection and fixed.

### Pending
- 🟡 Approval of the decisions and of the one-time final test protocol (report §5).

## 2026-11-11 (night): Step 4, KKBox feature table ✅ · Step 5 awaiting approval 🟡

Full report: `kkbox_feature_report.md`.

### Done
- **Code:**
  - `src/features/kkbox_features.py` (dictionary, aggregation, schema, validator);
  - `src/features/build_kkbox_features.py` (builder and real-data checks);
  - `tests/test_kkbox_features.py` (18 tests). **76/76 tests pass.**
- **Feature table:** 499,758 (user, cohort) rows across the six approved cohorts (Jan 2017 is the unused gap). 53 features: 30 transaction (v1 only), 19 log, 4 member; no gender or age.
- **Model-ready tables:** primary (6 cohorts) and original-only (Aug–Dec 2016, 414,095 rows). Labels are joined last; provenance stays in the label files.
- **Leakage checks L1–L10 all pass on real data:**
  - maximum source date equals T in every cohort;
  - features identical with v2 and post-cutoff rows removed from the input;
  - keys and `last_expire` equal the label module's for every row;
  - shuffled rebuilds bit-for-bit identical.
- **Quality:**
  - missing values are all structural (log windows 18–24%, member file 12.9%, renewal gap 5.6%);
  - 0 duplicates; 3 features are near-constant (≥ 95% one value), none dropped;
  - largest train/test drift SMD is 0.22.

### Deviations and decisions to note
1. Transaction "all-history" features use a fixed **365-day lookback**, to avoid calendar-driven drift. This is flagged in the report, §2.
2. `kkbox_log_features.py` changed by one line: a deterministic sort before summing (floating-point reproducibility).

### Errors and corrections
1. **First full build aborted** (reproducibility guard): `total_secs` sums differed by ≤ 1.4e-9 depending on input row order. Fixed with sorted aggregation.
2. **Second build aborted:** the dtypes of the February cohort differed from the six-cohort concatenation. Fixed with a fixed schema (float64, and Int64 for codes) and a test.
3. **The caret near-zero-variance rule misfired** on six zero-inflated count features. A strict "dominant value ≥ 95%" flag was added and both are reported.
4. **Report wording:** the "new test users" figure was first given as 12,996 (absent from tuning cohorts). The correct figure relative to the final refit is 7,333. Corrected.

### Pending
- 🟡 `listening_trend` is heavy-tailed: choose `log1p` in the pipeline or a bounded redefinition (report §9.1).
- 🟡 Approval of the validation strategy (report §8) and of Step 5.

## 2026-11-11 (evening): Step 3, KKBox target module ✅ · Step 4 awaiting approval 🟡

Decision D2.1: **Option A approved.** Features and history come from v1 only; outcomes come from v1 + v2 within the outcome window; original-only labels are kept for sensitivity analysis. Full report: `kkbox_target_report.md`.

### Done
- **`src/data/kkbox_labels.py`:**
  - explicit `LabelConfig` (PRIMARY, ORIGINAL_ONLY, UNION_HISTORY);
  - outcome window (T, last_expire + 29 days];
  - record-level and cohort-level maturity;
  - deterministic deduplication keeping v1;
  - invalid-date handling by role;
  - provenance columns;
  - a `feature_history()` guard (v1 rows ≤ T only).
- **`src/data/build_kkbox_labels.py`:**
  - labels on the 10% sample: primary has 584,256 rows (Aug 2016 – Feb 2017); original-only has 414,095 rows (Aug – Dec 2016);
  - comparison tables in `outputs/metrics/kkbox_label_*`.
- **Tests:** `tests/test_kkbox_labels.py` adds 28 tests; **58/58 pass**. The mutation check (31-day window) is caught.
- **Cohort comparison:**
  - Aug–Dec 2016 change by 0.13–0.35% of users;
  - Feb 2017 changes for 2,873 users (3.35%);
  - every change goes from churn to retained because of a renewal present only in v2.
- **February 2017 explained:** the 6.86% was right-censoring, since v1 ends on 2017-02-28.
  - 2,413 of the changed users renewed in March, which v1 cannot see; 460 renewed in February with a row only in v2.
  - 2,866 + 7 = 2,873, where the 7 are users the old union-history approach had dropped from the cohort.
  - PRIMARY Feb-2017 churn is 3.50%.

### Errors and corrections
1. **Invalid-date rule:** the first version dropped every invalid-expiry row, which discarded 2 valid February renewals (renewal rows with a 1970 expiry). It now handles these by role (see the report, §2), and the tests were updated.
2. **Mislabelled reasons:** the first reason classifier marked 462 February cases as "no renewal observed" when they were renewals present only in v2. It now classifies by renewal date and source.
3. **Accidental command:** a command in this step accidentally invoked `build_kkbox_logs` with no arguments. Its `--confirm-full` guard refused to start (exit 2). The log outputs are unchanged, with timestamps still 13:58–13:59.

### Pending
- 🟡 Approval for Step 4 (KKBox feature table).
- 🟡 Phase 3 decision: how to run the original-only sensitivity analysis, since the test cohort is immature under v1 (report, §6.1).

## 2026-11-11 (late afternoon): full KKBox log pass ✅ · transaction-source decision 🟡

Full report: `kkbox_log_pass_report.md`.

### Done
- **Pre-run checks:**
  - raw `user_logs.csv` size and timestamp unchanged;
  - 145 GB free on D:;
  - no existing log outputs to overwrite;
  - MD5 checksums of the protected files are OK.
- **Full run** (`--confirm-full`, exit 0, no resume needed):
  - 392,106,543 rows read; 19,484,221 kept; 151,807 users;
  - 376.5 s to filter, 432.2 s in total;
  - peak RSS 4.91 GB;
  - final parquet 246.4 MB, part files 549.4 MB.
- **Validation** (`src/data/validate_kkbox_logs.py`): every check passes.
  - Dates are all within the window, every `msno` is sampled, and there are 0 key duplicates.
  - Duplicates: 0 exact and 0 conflicting.
  - Cleaning: 23 negative `total_secs` set to NaN and 4,320 capped.
  - The monthly distribution matches the raw offset sample to within 0.29 percentage points.
  - 30/30 unit tests pass.
- **Transaction methodology changed by instruction:**
  - v1 is primary; v1 + v2 is a sensitivity analysis.
  - The two versions are identified by the `source` column, so no rebuild was needed.
- **Git:** no commits. The staged set is untouched; new files are untracked.

### Deviations and findings
1. **Users with logs:** 151,807 against an estimate of 200–230k. The estimate was wrong; the data are fine. 22.6% of sampled users made their last transaction before the window, and 80.2% of users active in the window have logs.
2. **v1 ends on 2017-02-28.** v1-only R30 labels for the Feb-2017 test cohort are right-censored: 6.86% churn vs 3.47% with v2, and 2,866 labels disagree on the sample. A decision is needed (options A/B/C; A is recommended).

### Pending
- 🟡 Decision on transaction source for outcomes (report §4.2).
- 🟡 Whether to keep the 549 MB of intermediate part files (not deleted).
- ⬜ Steps 3–5 not started, as instructed.

## 2026-11-11 (afternoon): Phase 1 EDA ✅ · Git ✅ · KKBox streaming preparation ✅ · full log pass 🟡

The approved decisions D1.1–D1.6 are recorded below. Additional decisions:
- KKBox gender and age are excluded from the models.
- Telco will compare **TotalCharges vs ChargesDeviation** on the validation set.
- Legacy models are preserved.
- Git is used.

### Done
- **Git:** `git init -b main` and a rewritten `.gitignore`.
  - Tracked: source, tests, notebooks, docs, reports, figures and metrics.
  - Ignored: raw and processed data, samples, archives, venvs, `*.joblib`/`*.parquet`, `outputs/models/`, secrets.
  - Files are staged but **not committed** yet, awaiting approval.
- **Packages:** installed `nbformat` 5.11.1, `nbclient` 0.11.0 and `ipykernel` 7.4.0, which are needed to execute the notebooks.
- **Telco EDA** (`src/eda/telco_eda.py` and `notebooks/01_telco_eda.ipynb`, executed with 0 errors):
  - 7 figures in `outputs/figures/telco/` and 5 tables in `outputs/metrics/telco_eda_*`;
  - distribution and association views use the training split only.
- **KKBox sampling** (`src/data/kkbox_sampling.py`, run in 95 s):
  - 242,350 of 2,426,143 users (9.989%);
  - 2,294,210 sampled transactions after removing 342 exact duplicates;
  - metadata in `data/samples/kkbox_sampling_metadata.json`.
- **KKBox EDA** (`src/eda/kkbox_eda.py` and `notebooks/02_kkbox_eda.ipynb`, executed with 0 errors):
  - 9 figures in `outputs/figures/kkbox/`;
  - the 10% sample matches the full-data cohort churn rates to within ±0.15 percentage points.
- **Streaming pipeline:**
  - modules: `src/data/kkbox_stream.py`, `src/data/build_kkbox_logs.py` (with a `--confirm-full` guard) and `src/features/kkbox_log_features.py`;
  - tests: `tests/test_kkbox_sampling.py` (9) and `tests/test_kkbox_stream.py` (11). **30/30 tests pass overall.**
- **Benchmark:**
  - 20 M real rows in 24.4 s, 1.27 GB peak RAM, 4.97% of rows kept;
  - consolidation stress test: 19.9 M rows in 60 s at 5.0 GB peak.
- **Plan and resource estimate:** `outputs/reports/kkbox_streaming_plan.md`.

### Errors encountered and fixed
1. **Sampling test failure.** `sample_mask` raised `AttributeError` on plain numpy arrays, which `np.array_split` returns in numpy 2.5. It now accepts any array-like input. The sample had already been built from Series input with an identical hashing rule, so it is unaffected.
2. **Date arithmetic.** `aggregate_log_windows` failed with `UFuncTypeError` (pandas `Timestamp` minus numpy datetime64 array). Fixed by switching to Series arithmetic, and verified by the hand-calculated test.
3. **Figure review.** Visual inspection caught a title/subtitle overlap, truncated labels, labels covering the reference line, and two captions that stated unverified interpretations ("price changes", "v2 used for labels only"). All were corrected.

### Pending
- 🟡 **Full 30.5 GB log pass:** awaiting approval. Expected ≈ 8–20 min, ≈ 5 GB peak RAM, ≈ 1 GB disk.
- 🟡 **Decision on the provenance of v2 pre-March transactions:** proposed union as primary, v1-only as a sensitivity analysis.
- ⬜ Step 3: KKBox target module and its tests.
- ⬜ Step 4: feature table and leakage test.
- ⬜ Step 5: corrected Telco modelling pipeline.

## 2026-11-11 — Phase 0 (audit) ✅ and Phase 1 (dataset audit + methodology proposal) 🟡

### Done
- Read the specification `../MSc_Project_Specification_Churn_XAI.docx` in full. There is no `_revised` version.
- Recorded the project structure, environment, hardware, existing outputs and KKBox file inventory. See `phase_0_audit.md`.
- **Verified extraction completeness:** all 9 KKBox CSVs match the uncompressed sizes in their `.7z` headers exactly, and all file tails are well-formed.
- **Python 3.14 compatibility:** 15/15 smoke tests pass (`src/audit/env_smoke_test.py`), covering all six model families plus SHAP, LIME, DiCE, SMOTE/SMOTENC, Optuna, Streamlit and joblib. A Python 3.11 environment is not needed.
- **Telco audit** (`src/audit/telco_audit.py`):
  - the split is exactly reproducible;
  - no target leakage;
  - `TotalCharges` is collinear with tenure × MonthlyCharges (r = 0.9996);
  - the six saved models reproduce the saved metrics exactly;
  - the profit bug and inconsistent class weighting are confirmed.
- **KKBox audit** (`src/audit/kkbox_audit.py`, 610 s):
  - schemas, data types, missingness, anomalies, date ranges and user coverage recorded;
  - `user_logs.csv` was never fully loaded.
- **Official label procedure re-implemented** in Python, with 10 unit tests passing:
  - it reproduces the official Feb-2017 labels with 98.77% agreement on 86.2% of `train.csv` users;
  - the gaps were diagnosed (`src/audit/kkbox_label_gap_diagnostics.py`);
  - cohorts from Sep 2016 to Feb 2017 are fully mature; Mar 2017 (`train_v2`) is censored at 3.8%.
- Installed `pytest` 9.2.0 into `../myenv`. `python-docx` was not needed and was not installed.
- Wrote reports:
  - `phase_0_audit.md`
  - `telco_dataset_audit.md`
  - `kkbox_dataset_audit.md`
  - `phase_1_implementation_plan.md`
- Updated `README.md`.

### Errors encountered and fixed
1. **Console encoding.** Reading the specification failed with `UnicodeEncodeError` (cp1252 console, '◆' character). Fixed by forcing UTF-8 output.
2. **First KKBox audit run.** It failed with `TypeError: '<=' not supported between 'str' and 'int'`. The cause was the audit's sampling code: for offset 0 it did not skip the header, so the header line was parsed as a data row. The code was fixed and fully re-run (exit 0). The failed log is kept as `audit_data/kkbox_audit_run1_failed.log`.

### Workspace note
- Between 11:29 and 11:50, `user_logs.csv.7z`, `user_logs_v2.csv.7z` and `Unconfirmed 742491.crdownload` were removed from the parent folder; they were not deleted by any project script.
- The original `.zip` (8.95 GB) is still present and should be kept.

### Not modified
Raw datasets, `data/processed/*`, the six legacy models and `outputs/telco_model_metrics.csv`. MD5 checksums were verified before and after the Telco audit.

### Pending (awaiting approval)
- Decisions G1–G7 in `phase_1_implementation_plan.md`.
- Phase 1 EDA notebooks and figures; then Phases 2–8 ⬜.

### Decisions and assumptions log
| ID | Decision / assumption | Status |
|---|---|---|
| D0.1 | Specification used: `MSc_Project_Specification_Churn_XAI.docx` (no `_revised` file exists) | ✅ |
| D0.2 | Existing Telco metrics are provisional and must not be reported | ✅ |
| D0.3 | Python 3.14 environment kept; 3.11 only as a fallback | ✅ |
| D1.1 | KKBox primary target = reconstructed R30, with official labels as a secondary benchmark | 🟡 |
| D1.2 | KKBox split: tuning on Aug–Oct 2016, validation on Dec 2016, test on Feb 2017, with a 2-month maturity gap | 🟡 |
| D1.3 | 10% user sample selected by md5 hash of `msno` | 🟡 |
| D1.4 | Gender and age excluded from KKBox models | 🟡 |
| D1.5 | Telco: keep the existing test set; take a validation set from train (64/16/20); replace `TotalCharges` with `charge_residual` | 🟡 |
| D1.6 | Profit reported as two separate quantities: model-based expected value and label-based hypothetical value | 🟡 |
