# Full-text reading register

**Date:** 2026-11-19

**Purpose:** record, for every source whose content the dissertation characterises beyond its title, what has and has not been checked against the full text.

## How to read this register

**Local availability.** No source PDF was present locally; a filename search was run.

**What was done.**
- Open-access full texts were downloaded from official routes for this check only:
  - proceedings sites (NeurIPS, PMLR);
  - arXiv, the authors' own repository;
  - publisher pages that link a PDF through `citation_pdf_url`.
- Text was extracted with `pypdf`, installed in the session scratch folder, not the project environment.
- Each text was searched for terms tied to the dissertation's claims, and the matching passages were read.
- The PDFs were **not** added to the project (copyright).

**What this is not.** A targeted passage check is not a complete critical reading of each paper. The author should still read the sources they cite, starting with the "Abstract only" rows.

**Page numbers.**
- "PDF p." is the page index in the retrieved PDF.
- For journal articles with printed pagination, the printed page may differ. For example, Alam et al. PDF p. 1 is printed p. 72.
- For arXiv preprints, page numbers refer to the preprint, not the journal version.

**Verdicts:**

| Verdict | Meaning |
|---|---|
| **Supported** | The passage was located and read, and the dissertation wording matches it |
| **Revised** | The full text showed the wording needed changing; it was changed on 2026-11-19 |
| **Cannot be confirmed** | No full text was accessible; the claim currently rests on the abstract |

---

## A. Priority sources

### A1. Hooker et al. (2019): the remove-and-retrain methodology

| Field | Entry |
|---|---|
| Reference | Hooker, S., Erhan, D., Kindermans, P.-J. and Kim, B. (2019) 'A benchmark for interpretability methods in deep neural networks', in *Advances in Neural Information Processing Systems 32*. Curran Associates |
| Access | Official PDF: https://papers.nips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-Paper.pdf (open). Not stored locally |
| Sections to read | §1 Introduction; §3 ROAR (motivation and limitations); §4.3 results |
| Claims in the dissertation | §1.1: many feature-importance methods no better than random in an image-classifier benchmark. §2.6: ROAR retrains after removal because removal causes distribution shift. §3.6.4 and §8.3.1: this study follows the random-assignment comparison, without retraining |
| Supporting passages | **PDF p. 1:** "many popular interpretability methods produce estimates of feature importance that are not better than a random designation". **PDF p. 1:** "Without re-training, it is unclear whether the degradation in model performance comes from the distribution shift or because the features that were removed are truly informative"; "We term this approach ROAR, RemOve And Retrain". **PDF p. 2:** the top-ranked features are replaced "with a fixed uninformative value… for each image in both the training and test set… we separately train new models". **PDF p. 7:** base estimators appear to work without retraining but "are clearly not better than the random baseline when evaluated using ROAR" |
| Verdict | **Supported.** The earlier [AUTHOR] placeholder in §2.6 was replaced with this verified description (**Revised**) |

### A2. Krishna et al. (2024): disagreement metrics and publication status

| Field | Entry |
|---|---|
| Reference | Krishna, S., Han, T., Gu, A., Wu, S., Jabbari, S. and Lakkaraju, H. (2024) 'The disagreement problem in explainable machine learning: a practitioner's perspective', *Transactions on Machine Learning Research* |
| Access | TMLR / OpenReview: https://openreview.net/forum?id=jESY2WTZCe. The arXiv PDF (latest version) is the TMLR version: https://arxiv.org/pdf/2202.01602. Not stored locally |
| Publication status | **Peer-reviewed.** The PDF header reads "Published in Transactions on Machine Learning Research (06/2024)" (PDF p. 1), and the arXiv comments field reads "Published in Transactions on Machine Learning Research (TMLR)". The paper appears in the TMLR listing at jmlr.org/tmlr/papers. Citation updated from 2022 (preprint) to 2024 (TMLR) in all four places |
| Sections to read | §1 contributions; §3 framework and metrics; §4 empirical analysis; §5 user study |
| Claims in the dissertation | §1.1 and §2.6: methods often disagree; practitioners resolve disagreements ad hoc; interviews, metrics, empirical analysis, user study. §2.6: the six metrics. §8.3.3: the churn result is an instance of the disagreement problem |
| Supporting passages | **PDF p. 2:** "semi-structured interviews with 25 data scientists"; "86% of our online user study participants admitted to using ad hoc heuristics or being uncertain". **PDF p. 5:** "we propose six different metrics: feature agreement, rank agreement, sign agreement, signed rank agreement, rank correlation, and pairwise rank agreement. The first four metrics capture disagreement with respect to the top-k features". **PDF p. 6:** rank correlation is "Spearman's rank correlation coefficient". **PDF p. 1–2:** four real-world datasets, six explanation methods, "various predictive models" |
| Verdict | **Supported, after revision.** §2.6 now lists the six metrics and notes that their rank correlation uses Spearman's coefficient, whereas this study uses Kendall's τ (**Revised**: the earlier draft text said "corresponds to") |

---

## B. Method and topic sources added in Chapter 2 (12)

| # | Source and access route | Claims in the dissertation (section) | Sections to read | Verified passages | Verdict |
|---|---|---|---|---|---|
| B1 | **Aas, Jullum and Løland (2021)**, *Artificial Intelligence* 298, 103502, doi 10.1016/j.artint.2021.103502. Open preprint: arXiv:1903.10464 | Methods assuming independent features can give very wrong or misleading explanations, even for a linear model; they extend Kernel SHAP to dependent features (§2.5, §2.6) | §1–2 | **Preprint PDF p. 1:** "assumes that the features are independent, which may give very wrong explanations. This is the case even if a simple linear model is used… we extend the Kernel SHAP method to handle dependent features". PDF p. 2: same point | **Supported** (preprint wording; the journal version was not read) |
| B2 | **Brier (1950)**, *Monthly Weather Review* 78(1), pp. 1–3, doi 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2. Publisher (AMS): blocked to automated access | Defines a measure of probabilistic forecast accuracy (§2.3) | Whole paper (3 pp.) | — | **Cannot be confirmed** (title-level claim only; low risk) |
| B3 | **Caruana et al. (2015)**, KDD '15, pp. 1721–1730, doi 10.1145/2783258.2788613. ACM Digital Library (subscription) | Developer-group report of state-of-the-art accuracy for GA2M models in two healthcare case studies (§2.4, §8.2) | Abstract, §1, results | — | **Cannot be confirmed** (abstract only) |
| B4 | **Devriendt, Moldovan and Verbeke (2018)**, *Big Data* 6(1), pp. 13–41, doi 10.1089/big.2017.0104. Publisher site (subscription; blocked) | Surveys uplift approaches and metrics; experimental evaluation on four datasets (§2.8, §8.4) | Abstract, §1–2, §5 | — | **Cannot be confirmed** (abstract only) |
| B5 | **Fader and Hardie (2009)**, *Journal of Interactive Marketing* 23(1), pp. 61–69, doi 10.1016/j.intmar.2008.11.003. Publisher (Elsevier/SAGE): blocked | Taxonomy separating contractual and non-contractual settings (§2.2) | The taxonomy section | — | **Cannot be confirmed** (abstract only) |
| B6 | **Gama et al. (2014)**, *ACM Computing Surveys* 46(4), pp. 1–37, doi 10.1145/2523813. ACM (subscription) | Definition of concept drift; survey of adaptation strategies and evaluation (§2.9) | §1–2 | — | **Cannot be confirmed** (abstract only) |
| B7 | **Grinsztajn, Oyallon and Varoquaux (2022)**, NeurIPS 35, pp. 507–520, doi 10.52202/068431-0037. Official PDF (open): proceedings.neurips.cc | 45 tabular datasets; tree-based models remain state of the art on medium-sized data of about 10,000 samples (§1.1, §2.4, §8.2) | §1, §3 | **PDF p. 1:** "We define a standard set of 45 datasets…"; "tree-based models remain state-of-the-art on medium-sized data (∼10K samples)". **PDF p. 3:** training sets truncated to 10,000 samples | **Supported** |
| B8 | **Mehrabi et al. (2021)**, *ACM Computing Surveys* 54(6), pp. 1–35, doi 10.1145/3457607. Open preprint: arXiv:1908.09635 | Surveys real-world biased applications, sources of bias and fairness definitions (§2.10) | §1–4 | **Preprint PDF p. 1:** "we investigated different real-world applications that have shown biases… listed different sources of biases… created a taxonomy for fairness definitions". **PDF p. 11:** §4.1 "Definitions of Fairness" | **Supported** |
| B9 | **Neslin et al. (2006)**, *Journal of Marketing Research* 43(2), pp. 204–211, doi 10.1509/jmkr.43.2.204. SAGE (subscription; blocked) | Tournament: methods matter for campaign profitability; little loss of accuracy three months later (§1.1, §2.2, §2.9) | Results and discussion | — | **Cannot be confirmed** (abstract only) |
| B10 | **Niculescu-Mizil and Caruana (2005)**, ICML '05, pp. 625–632, doi 10.1145/1102351.1102430. Author-hosted copy (Cornell) | Boosted trees push probabilities away from 0 and 1; Platt scaling and isotonic regression correct this (§2.3) | §1–3 | **PDF p. 1:** "boosted trees and boosted stumps push probability mass away from 0 and 1 yielding a characteristic sigmoid shaped distortion"; "two ways of correcting… Platt Scaling and Isotonic Regression". **PDF p. 3:** the sigmoid reliability plot is characteristic of max-margin methods | **Supported** |
| B11 | **Poyiadzi et al. (2020)**, AIES '20, pp. 344–350, doi 10.1145/3375627.3375850. Open preprint: arXiv:1909.09369 | Closest counterfactuals may not represent the data distribution or be reachable by a feasible path; FACE uses high-density paths (§2.7) | §1–3 | **Preprint PDF p. 1:** "not necessarily representative of the underlying data distribution"; "may not be based on a 'feasible path'"; FACE uses "shortest path distances defined via density-weighted metrics". **PDF p. 1–2:** low- vs high-density examples | **Supported** |
| B12 | **Visani et al. (2021)**, *Journal of the Operational Research Society* 73(1), pp. 91–101, doi 10.1080/01605682.2020.1865846. Open preprint: arXiv:2001.11757 | Repeated LIME runs under the same conditions can give different explanations; two stability indices proposed (§2.5, §2.6) | §1–3 | **Preprint PDF p. 1:** "employing the method repeated times, under the same conditions, may yield to different explanations. Two complementary indices are proposed, to measure LIME stability". PDF p. 2: same point | **Supported** |

**Also checked (cited in Chapter 2, not in the "12 added" list): Janzing, Minorics and Blöbaum (2020).**
- **Access:** PMLR, open: proceedings.mlr.press/v108/janzing20a.
- **Claim:** unconditional rather than conditional expectations are the right way to drop features, contrary to SHAP's original justification, drawing on Pearl (§2.5).
- **Passages:** PDF p. 1, "We conclude that unconditional rather than conditional expectations provide the right notion of dropping features in contradiction to the theoretical justification of the software package SHAP". PDF p. 4: Pearl's do-operator.
- **Verdict: Supported.**

---

## C. Churn studies screened in §2.11 (13)

**Claims.** For every study, the dissertation attributes only the entries in Table 2.1 (setting, explanation method, evaluation of explanations) plus, for some, the best model or key features (§2.4, §2.11).

**Full-text check.** Each retrieved full text was searched for explanation-evaluation terms (stability, robustness, faithfulness or fidelity, agreement or disagreement, counterfactual, consistency checks, Kendall, Jaccard, top-k, local fit), and every match was read.

| # | Study and access route | Claims (Table 2.1, §2.4) | Full text? | Findings from the full text | Verdict |
|---|---|---|---|---|---|
| C1 | **Abdelhady and Mohamed (2025)**, *Scientific Reports* 15, 43826, doi 10.1038/s41598-025-30108-z. Open access at nature.com (served a bot-check page to automated access) | Telecom, n = 2,668; random forest; feature importance; no explanation evaluation; CRM linkage | No | — | **Cannot be confirmed** (abstract only). Open access: read online |
| C2 | **Alam et al. (2025)**, *Stout in Business and Management* 1(1), pp. 72–79, doi 10.61424/sskd3v95. Open PDF (journal site) | Telecom; SHAP feature importance; contract type, monthly charges and tenure as key factors; no explanation evaluation | Yes (8 pp.) | PDF p. 1 (printed p. 72): the author list prints "Karim **Udddin**" (spelling resolved as published); key factors "contract type, monthly charges, and customer tenure". The only evaluation-term match was "predictive stability" of random forests (PDF p. 4), which concerns model accuracy, not explanations | **Supported** |
| C3 | **Asif, Arif and Mukheimer (2025)**, *Results in Engineering* 26, 104629, doi 10.1016/j.rineng.2025.104629. Elsevier open access (blocked to automated access) | Telecom, > 2 million records; ensemble of three boosted models; LIME and SHAP; no explanation evaluation | No | — | **Cannot be confirmed** (abstract only). Open access: read online |
| C4 | **Boukrouh and Azmani (2025)**, *IAES IJ-AI* 14(1), pp. 286–297, doi 10.11591/ijai.v14.i1.pp286-297. Open PDF | E-commerce; ANN best accuracy; SHAP global (ANN and RF), LIME on ANN only; no explanation evaluation | Yes (12 pp.) | PDF p. 1 confirms the models, accuracies and that LIME was applied to the ANN only. The only evaluation-term match is "revenue stability" (PDF p. 2), which is not about explanations | **Supported** |
| C5 | **Gani Joy et al. (2024)**, *IEEE Access* 12, pp. 69130–69150, doi 10.1109/ACCESS.2024.3401247. Open access (IEEE) | Streaming; SHAP and EBM; *previously* "None reported" | Yes (21 pp.) | **PDF p. 19,** section "Validating explanations": "the agreement of EBM with SHAP's global explanations fosters a degree of belief in the main determinants"; the same four key features are identified by both. Further checks (feature perturbation, cross-validation, domain-expert review, consistency checks) are introduced with "Several approaches can also be employed", i.e. proposed, not reported as performed | **Revised.** Table 2.1 now records a qualitative agreement check. The §2.11–2.12 wording changed from "two" to "three" qualitative evaluations. The no-quantitative-test statement still holds |
| C6 | **Guliyev and Yerdelen Tatoğlu (2021)**, *Journal of Applied Microeconometrics* 1(2), pp. 85–99, doi 10.53753/jame.1.2.03. Open PDF (journal site) | Banking; SHAP; XGBoost best; no explanation evaluation | Yes (15 pp.) | PDF p. 1: "the XgBoost model outperformed other machine learning methods". Evaluation-term matches (PDF pp. 2, 4–5) concern banking or financial "stability" and random-forest model stability, not explanations | **Supported** |
| C7 | **Leung, Pazdor and Souza (2021)**, IEEE DSAA, pp. 1–10, doi 10.1109/DSAA53316.2021.9564166. IEEE Xplore (subscription) | XAI solution, random-forest churn case study; usefulness shown through a case study | No | — | **Cannot be confirmed** (abstract only). Requires library access |
| C8 | **Özkurt (2025a)**, *Türk Doğa ve Fen Dergisi* 14(2), pp. 11–25, doi 10.46810/tdfd.1529139. Open PDF (DergiPark) | Telecom; SHAP vs partial dependence; qualitative comparison | Yes (15 pp.) | PDF p. 9: a partial-dependence-based importance measure (the spread of PD estimates) described as useful "in assessing the stability and reliability of the partial dependence estimates". This is a feature-importance score, not a test of explanation stability across runs. PDF p. 13: counterfactual explanations are named as *future* work | **Supported** ("qualitative comparison" stands) |
| C9 | **Özkurt (2025b)**, *Information Technology in Economics and Business* 2(1), pp. 1–11, doi 10.69882/adba.iteb.2025011. Open PDF | LightGBM best (accuracy 73.085%) explained with XAI; no explanation evaluation | Yes (11 pp.) | PDF p. 1: "the LightGBM model, which gave the highest accuracy value (73.085%), was explained using… (XAI) algorithms". The only evaluation-term match, "fidelity" (PDF p. 7), is in the textbook definition of LIME's objective, not an evaluation | **Supported** |
| C10 | **Poudel, Pokharel and Timilsina (2024)**, *Machine Learning with Applications* 17, 100567, doi 10.1016/j.mlwa.2024.100567. Elsevier open access (blocked to automated access) | Telecom; GBM best (81% accuracy; Wilcoxon test on models); SHAP plots; no explanation evaluation | No | — | **Cannot be confirmed** (abstract only). Open access: read online |
| C11 | **Prashanthan, Roshan and Maduranga (2025)**, *Journal of Future Artificial Intelligence and Technologies* 2(2), pp. 182–201, doi 10.62411/faith.3048-3719-110. Journal site (returned 403 to automated access) | Telecom (IBM Telco); SVM best; SHAP waterfall and LLM recommendations; prescriptive optimisation; no explanation evaluation | No | — | **Cannot be confirmed** (abstract only) |
| C12 | **Qi (2025)**, *Highlights in Business, Economics and Management* 65, pp. 455–459, doi 10.54097/055y1366. Open PDF | Banking; SHAP; LightGBM; intervention derivation; no explanation evaluation | Yes (5 pp.) | The only evaluation-term match concerns bank "stability" (PDF p. 1). No explanation evaluation was found | **Supported** |
| C13 | **Tam, Vi and Tuan (2025)**, *Cybernetics and Information Technologies* 25(3), pp. 68–87, doi 10.2478/cait-2025-0023. Open PDF (Sciendo) | Banking and e-commerce; SHAP for feature selection; ensembles outperform single models; no explanation evaluation | Yes (20 pp.) | Evaluation-term matches concern resampling (ENN "disagree", PDF p. 7) and bagging "model stability" (PDF p. 12). No explanation evaluation | **Supported** |

## D. Summary

| Group | Sources | Full text examined | Supported | Revised | Cannot be confirmed (abstract only) |
|---|---|---|---|---|---|
| Priority (Hooker, Krishna) | 2 | 2 | 2 | 2 (wording) | 0 |
| Added method sources | 12 | 6 | 6 | 0 | 6 (Brier, Caruana, Devriendt, Fader, Gama, Neslin) |
| Screened churn studies | 13 | 8 | 7 | 1 (Gani Joy) | 5 (Abdelhady, Asif, Leung, Poudel, Prashanthan) |
| Also checked (Janzing) | 1 | 1 | 1 | 0 | 0 |

**Author actions:**
1. Read the 11 "cannot be confirmed" sources.
   - Three churn studies are open access and readable in a browser: Abdelhady and Mohamed (nature.com), Asif, Arif and Mukheimer, and Poudel, Pokharel and Timilsina (ScienceDirect).
   - Prashanthan et al. is on the journal site.
   - Leung et al., Brier, Caruana et al., Devriendt et al., Fader and Hardie, Gama et al. and Neslin et al. need UWS library access.
2. Re-read the "Supported" sources in full to be able to discuss them at the viva.
