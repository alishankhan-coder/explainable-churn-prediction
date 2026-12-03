# Literature review audit: dissertation draft

**Date:** 2026-11-19

**Scope:**
- Chapter 2 (`02_literature_review.md`);
- literature-based claims elsewhere: §1.1, §5.6, §8.2–8.4, §9.4.

Companion to `reference_verification_report.md`, which checks whether each reference *exists and is cited correctly*. This audit checks whether each *claim is supported* by the sources cited for it.

**Method.**
- Each claim was compared with the cited source's verified bibliographic record. Where a public abstract was available, it was compared with that too: Krishna et al. 2022, Alvarez-Melis and Jaakkola 2018 and Ustun, Spangher and Liu 2019 (arXiv abstract pages, 2026-11-19).
- Full texts were not read in this audit. Where support depends on the body of a paper, the item is marked **"check against full text"**.
- **No new sources were added, and no dissertation text was changed.** The recommendations below describe what evidence is needed; they do not name unverified papers as if they supported a claim.

**Severity:**
- **High:** an unsupported claim on which the research gap or the conclusions depend.
- **Medium:** overgeneralised or weakly supported.
- **Low:** precision or wording.

---

## 1. Overall assessment

- **The chapter is accurate but thin for its weight.** It is about 1,600 words, against a 15% weight in the marking scheme.
- **It is method-descriptive rather than critical.** It explains SHAP, LIME, permutation importance, EBM and DiCE correctly and cites the original papers. It does not:
  - synthesise or compare empirical studies;
  - contain a single churn-specific XAI study;
  - say how the literature was searched.
- **The research gap (§2.5) is the most exposed part.** It asserts what churn studies typically do ("rarely tested", "usually shown, not evaluated") without citing any churn-XAI study. As written, the gap rests on the project specification rather than on evidence in the dissertation.
- **Citation accuracy is good where citations exist.** The three abstract checks support the claims made about those papers (L13–L15). The weaknesses are missing citations and overgeneralisation, not misrepresentation.

## 2. Issues and recommended corrections

| ID | Location | Claim (as drafted) | Problem | Severity | Recommended correction |
|---|---|---|---|---|---|
| **L1** | §2.1.5; §2.5 item 1; §1.1 ("The project specification notes that churn studies seldom test explanations…") | Most churn studies report a single SHAP plot from one trained model; explanations are "usually shown, not evaluated" | **Unsupported.** No churn-XAI study is cited anywhere. Citing one's own specification is not evidence about the literature. The gap's first and second items depend on this claim | **High** | Run and document a structured search, stating databases, search terms, date range and inclusion criteria. Cite the churn studies that use SHAP/LIME and tabulate what each evaluates: stability, agreement, faithfulness, counterfactuals. Then state the gap *relative to that set*, e.g. "Of the *n* churn studies reviewed, *k* reported …". If the search is not done, soften to "In the churn studies consulted for this project, explanations were typically presented without stability or faithfulness tests", and remove "most" and "rarely" |
| **L2** | §2.1.2 | "Ensemble and boosting methods have become dominant on tabular data" | **Overgeneralised.** Supported only by one telecom study (Ahmad, Jafar and Aljoumaa, 2019) and by algorithm papers (XGBoost, LightGBM, CatBoost), which describe methods and do not establish dominance | Medium | Either cite comparative evidence (independent benchmark studies of tabular or churn classifiers, located and verified by the author) or narrow the claim to "Gradient-boosted trees performed best in Ahmad, Jafar and Aljoumaa (2019) and are widely used in applied churn work". Mention that the present study's own results (§5) give mixed support: the boosted trees led, but by small margins |
| **L3** | §2.1.2 | XGBoost, LightGBM and CatBoost "are now standard" | Unsupported as a field-level claim; the cited papers introduce the libraries | Low | Rephrase to "widely used open-source implementations", or support with evidence of adoption |
| **L4** | §2.1.2 | The EBM "is often reported to come close to black-box accuracy" | **Needs stronger and independent evidence.** The only sources (Lou et al., 2013; Nori et al., 2019) are papers by the method's developers. "Often reported" implies several independent reports | Medium | Attribute the claim explicitly ("its developers report…") and check it against the full texts of Lou et al. (2013) and Nori et al. (2019). Add independent comparisons if available. Discuss this study's own contrary evidence: tied on Telco, 0.035 PR-AUC behind on KKBox (§5.4). That is a critical comparison the chapter currently omits |
| **L5** | §2.1.1 | "The literature distinguishes non-contractual and contractual settings" | No citation | Medium | Cite a source for the distinction, or rephrase as the author's framing |
| **L6** | §2.1.3 | Calibration "commonly reported alongside ranking metrics" (Brier, calibration curves) | No citation; "commonly" unsupported | Low | Cite a methodological source on calibration and the Brier score, or remove "commonly" |
| **L7** | §2.1.4 | SMOTE, class weighting and threshold tuning "all appear widely in churn studies" | Only the SMOTE method paper is cited; prevalence in *churn studies* is unsupported | Medium | Cite churn studies that use these techniques (from the L1 search), or rephrase to "are common responses to class imbalance (e.g. Chawla et al., 2002)" |
| **L8** | §2.1.4 | Van den Goorbergh et al. (2022) showed that imbalance corrections distort probabilities without improving discrimination | Verified source. The finding comes from clinical risk prediction with logistic regression; the draft correctly says "for clinical risk prediction" | Low | Keep. Add that the study used logistic regression (per its title), so the transfer to boosted churn models is this dissertation's own test (§5.3, §5.5). That is a useful critical point |
| **L9** | §5.6 | "Ascarza (2018) shows that this assumption [constant success rate independent of risk] can fail badly" | **Overstated paraphrase.** The source's title supports "targeting high-risk customers might be ineffective". "Can fail badly" is stronger than the cited claim | Medium | Rephrase to "Ascarza (2018) shows that the customers at highest risk are not necessarily those most responsive to retention offers, so a constant success rate is a strong assumption". Check against full text |
| **L10** | §8.2 (first bullet under "Consistent") | "Risk-based targeting beats random targeting under every value assumption, while profitability depends entirely on assumptions (Verbeke et al., 2012; Ascarza, 2018)" | **Attribution risk.** The first half is this study's own result. Placing the citations at the end implies the sources report it | Medium | Separate the two: state the study's result without citation, then "This is consistent with the argument that churn models should be judged on campaign profit (Verbeke et al., 2012), and with evidence that risk is not responsiveness (Ascarza, 2018)" |
| **L11** | §2.4 | Ustun, Spangher and Liu (2019): "Immutable attributes such as age **or tenure** must be held fixed" | Abstract checked: it contrasts actionable variables (income) with non-actionable ones (age, marital status). **"Tenure" is this study's example, not the source's** | Low | "…such as age or marital status (Ustun, Spangher and Liu, 2019); in this study, tenure is treated the same way" |
| **L12** | §2.2.2 | LIME's explanation "depends on sampling, the kernel width and discretisation"; continuous features are "commonly discretised into quartiles" | No citation for the sensitivity claims; the quartile discretiser is a library default, not a literature finding | Low | Cite Ribeiro, Singh and Guestrin (2016) for the method and the `lime` package documentation for the default. Present the sensitivity as motivated by Alvarez-Melis and Jaakkola (2018), or by this study's own results (§6.5) |
| **L13** | §2.3.2 | Krishna et al. (2022): explainers frequently disagree; they proposed agreement metrics; practitioners resolve disagreements ad hoc | **Supported by the abstract** ("explanation methods often disagree", "practitioners often employ ad hoc heuristics"). The named metrics (feature, rank, sign agreement) need checking against the full text | Low | Keep; check the metric names against the full text |
| **L14** | §2.3.1 | Alvarez-Melis and Jaakkola (2018): explainers produce very different explanations for nearly identical inputs; robustness should be measured | **Supported by the abstract** ("similar inputs should give rise to similar explanations… current methods do not perform well") | — | Keep |
| **L15** | §2.3.3 | Hooker et al. (2019): removal creates out-of-distribution inputs; they proposed retraining (ROAR) | Consistent with the paper's known contribution (title verified), but not checked against its text in this audit | Low | Check against full text |
| **L16** | §2.5 items 2–3 | Faithfulness is "rarely tested… the removal problem seldom controlled"; counterfactuals "seldom tested for feasibility, plausibility and robustness, or compared with simpler search baselines" | **Unsupported as stated.** These are claims about the literature with no citations. Item 3 is also broader than churn: the general counterfactual literature does discuss feasibility and plausibility (e.g. Ustun, Spangher and Liu, 2019, already cited) | **High** | Restrict the claims to *churn* studies and support them from the L1 search. Acknowledge that feasibility and actionability are established concerns in the general recourse literature (Ustun, Spangher and Liu, 2019; Karimi, Schölkopf and Valera, 2021). The contribution is applying and benchmarking them on churn data, not discovering them |
| **L17** | §2.3 overall | — | **Missing critical comparison.** The chapter treats each explanation-evaluation property separately and does not discuss tensions between them (e.g. faithfulness to the model vs plausibility of inputs; interventional vs conditional SHAP). Those are exactly what the results chapters later confront | Medium | Add a short synthesis paragraph comparing the evaluation criteria and stating which choices this study makes and why (link to §3.6) |
| **L18** | §2.4 overall | — | **Missing critical comparison.** DiCE is presented without alternatives or critiques: no comparison with other counterfactual generators or with exhaustive search, although the study benchmarks against enumeration | Medium | Add discussion of why a search baseline matters, with verified sources the author has read. Otherwise, frame the enumeration benchmark as this study's methodological choice |
| **L19** | Chapter 2 overall | — | **Missing topics the results depend on:** (a) temporal validation and concept drift in churn (KKBox December anomaly, §5.3); (b) uplift modelling, mentioned only through Ascarza (2018); (c) fairness in churn or credit-type scoring (ethics, §9.4); (d) label construction for subscription churn (KKBox R30) | Medium | Add short subsections supported by verified sources, or state explicitly that these are out of scope for the review and are handled empirically |
| **L20** | §2.1.2 / §8.2 | Rudin (2019): where interpretable models are competitive, they should be preferred | Accurately summarises the paper's thesis (title verified). The draft later says the KKBox result "qualifies" Rudin's argument, which is a fair critical use | — | Keep. Consider moving part of the §8.2 critique into Chapter 2 as a framed hypothesis |
| **L21** | Chapter 2 drafting note and [AUTHOR] markers | — | Drafting notes and placeholders remain in the text | Low | Remove them once L1 and L16 are resolved |
| **L22** | Chapter 2 structure | — | Mostly bullet points, which suits a draft but not a marked literature review | Medium | Rewrite in continuous academic prose with synthesis across sources (see `evidence_checklist.md` W1–W5) |

## 3. The four claims the brief singled out

1. **"Most churn studies report a single SHAP plot from one trained model"** (L1). **Unsupported.** No churn study is cited. This is the highest-priority literature issue, because the research gap depends on it. Support it with a documented search or soften it.
2. **"Boosted trees being standard for churn prediction"** (L2, L3). **Overgeneralised.** It rests on one telecom study plus algorithm papers. Narrow it or add comparative evidence. This study's own tied results on Telco show the advantage is not large.
3. **"EBM performance relative to black-box models"** (L4). **Needs independent evidence.** The only support comes from the method's developers. This study's mixed result (parity on Telco, a clear gap on KKBox) should be discussed as evidence in its own right.
4. **"The research gap around stability, faithfulness and actionability"** (L1, L16). **Under-evidenced as a claim about the churn literature,** and partly overstated as a claim about the general literature. Restrict it to churn studies, back it with the search, and position the contribution as *applying and benchmarking* established evaluation ideas on two churn datasets.

## 4. What does not need changing

The descriptions of SHAP, LIME, permutation importance, EBM, DiCE, recourse and the disagreement problem are accurate. Their sources are real and correctly identified:
- 24 of the 37 references are fully verified;
- none is fabricated;
- see `reference_verification_report.md`.

The distinction between association, model explanation and causation is consistently maintained (W5).
