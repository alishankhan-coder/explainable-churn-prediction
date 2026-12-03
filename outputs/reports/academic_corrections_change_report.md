# Academic corrections: change report

**Date:** 2026-11-19

**Inputs:**
- `reference_verification_report.md`;
- `literature_review_audit.md`;
- `outputs/dissertation/evidence_checklist.md`.

**Scope:** dissertation text and references only. No code, data, model, experimental output or numerical result was changed. Nothing was committed or pushed.

## 1. Bibliographic corrections (Part A)

| Issue | Before | After | Evidence |
|---|---|---|---|
| Platt | Platt, J. (1999) 'Probabilistic outputs for support vector machines…' | Platt, J.C. (2000) 'Probabilities for SV machines', in Smola et al. (eds) *Advances in large-margin classifiers*, MIT Press, pp. 61–74, with DOI. §3.4 now cites (Platt, 2000) | MIT Press chapter DOI record; OpenAlex author name |
| GDPR | Entry headed "European Parliament and Council of the European Union"; in-text "(Regulation (EU) 2016/679)" | Entry now begins "Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016 on the protection of natural persons with regard to the processing of personal data and on the free movement of such data", matching the in-text form | legislation.gov.uk. **The title remainder and the OJ reference were not guessed: an [AUTHOR] placeholder points to EUR-Lex** |
| NeurIPS page ranges | Bergstra 2546–2554; Ke 3146–3154; Lundberg & Lee 4765–4774; Hooker 9737–9748 | Ranges removed; official proceedings URLs given | The official NeurIPS BibTeX gives no pages |
| Shapley | pp. 307–317 | pp. 307–318; editors Kuhn and Tucker; book title as in the record; DOI | Princeton University Press chapter and book DOI records |
| Gower; Wilcoxon | pp. 857–871; pp. 80–83 | Page ranges removed; DOI given | Records confirm first pages only; JSTOR not accessible automatically |
| Wachter | pp. 841–887 (unconfirmed end page) | Unchanged range, now confirmed; journal URL added | Journal PDF: Vol. 31, No. 2, Spring 2018; 47 pages from p. 841 |
| Efron and Tibshirani | New York: Chapman & Hall | Boston, MA: Springer US, with DOI | DOI record |
| Telco dataset | Kaggle (2018) *Telco customer churn* | BlastChar (2018) *Telco customer churn* (Version 1) [Data set]. Kaggle. Data attributed on the page to IBM sample data sets. In-text (BlastChar, 2018) | Kaggle dataset record: owner, title, version and date 23 February 2018. Its file size (977,501 bytes) equals the project's raw file |
| KKBox dataset | *WSDM – KKBox's churn prediction challenge* | Title confirmed; year and organiser still unconfirmed (flagged) | Competition page title metadata |
| DOIs | Missing from most entries added earlier | Added wherever a DOI or official URL exists | Crossref, publisher records |

## 2. Chapter 2 rewrite (Parts B–C)

- **Form.** Rewritten from bullet points into continuous prose of about 4,500 words, in 12 sections.
- **Coverage.** All nine requested topics:
  - churn in subscription services;
  - label construction;
  - evaluation;
  - model families;
  - SHAP, LIME and permutation importance;
  - stability, agreement and faithfulness;
  - counterfactuals and recourse;
  - prediction vs uplift;
  - dataset shift;
  - fairness.
- **Critical comparisons added:**
  - Janzing et al. vs Aas et al. on how to represent absent features;
  - developer-reported EBM accuracy vs this study's KKBox gap;
  - Hooker et al.'s image-classifier evidence vs tabular churn models;
  - tensions between stability, faithfulness and plausibility;
  - DiCE vs FACE vs recourse-as-intervention.
- **Research gap reframed (§2.11–2.12).**
  - The unsupported claims are removed: "most churn studies report a single SHAP plot", "rarely tested", "seldom evaluated".
  - In their place is a documented abstract-level screening of 13 churn studies from a Crossref search (7 queries, 2019–2025, 34 records), with the screening table (Table 2.1) and full log (Appendix H).
  - The gap is stated only for that screened set, and its limitations are explicit:
    - one index;
    - one date;
    - abstracts only;
    - 18 records unscreened, including one churn counterfactual study.
  - The contribution is positioned as a comparative empirical evaluation across six models and two datasets. Recourse and feasibility are acknowledged as established topics (Ustun et al., Karimi et al., Mothilal et al., Poyiadzi et al.).
- **New sources (25),** each confirmed against Crossref or publisher metadata, with every claim limited to the abstract:
  - **12 on method and topic:** Aas et al. 2021; Brier 1950; Caruana et al. 2015; Devriendt et al. 2018; Fader and Hardie 2009; Gama et al. 2014; Grinsztajn et al. 2022; Mehrabi et al. 2021; Neslin et al. 2006; Niculescu-Mizil and Caruana 2005; Poyiadzi et al. 2020; Visani et al. 2021.
  - **13 screened churn studies:** Table 2.1.

## 3. Attribution corrections in other chapters (Part D)

| Location | Change |
|---|---|
| Abstract | "these explanations are rarely tested" → "whether these explanations are reliable is seldom examined" (192 words, within the 200 limit) |
| §1.1 | The specification-based claim is replaced by the screening result. "Boosted trees strong on churn (Ahmad)" is replaced by Neslin et al. and Ahmad et al. for churn modelling and Grinsztajn et al. for tabular benchmarks. Hooker et al. is restated per its abstract |
| §2.4 (was §2.1.2) | **Ahmad et al. (2019):** the claim that XGBoost "performed best" (from the specification) is not in the abstract. It is replaced by the abstract's AUC result |
| §2.7 (was §2.4) | "tenure" no longer attributed to Ustun et al.; their own example (age or marital status vs income) is used |
| §3.4 | (Platt, 2000) |
| §3.6.4 | The Hooker relation is restated (random-assignment comparison; donor replacement as this study's choice) |
| §4.1.1, §4.3 | Telco attribution (BlastChar, 2018; IBM sample data). The label is described per its documentation |
| §5.6 | The Ascarza sentence rewritten to the abstract's finding (field experiments; targeting by sensitivity more effective). "Can fail badly" removed |
| §8.2 | The study's own targeting result is separated from the literature. Boosted-tree and EBM claims are set against benchmark and developer evidence. The KKBox gap is discussed |
| §8.3.1 | The Hooker attribution is corrected |
| §8.4 | Ascarza restated from its abstract; uplift literature (Devriendt et al.) added |
| §9.2 | The Telco label is now described as "thinly documented" rather than undocumented |
| Appendix H | New: the screening log |

## 4. Consistency checks

- **Citations:** every reference entry is cited; every in-text citation has an entry (automated cross-check).
- **Statuses:** 62 entries. **57 verified, 5 partially verified, 0 unverified, 0 incorrect.**
- **Leftover phrases:** no remaining instance of "most churn studies", "rarely tested", "single SHAP plot", "(Platt, 1999)", "(Kaggle, 2018)" or "can fail badly" in the chapters.
- **Results:** numerical results unchanged. Edits touched wording, attributions and references only.
- **Rebuild:** `dissertation_draft_full.md` rebuilt (about 26,700 words including references and appendices).

## 5. Unresolved items (for the author)

1. **GDPR:** complete the official title and add the OJ reference from EUR-Lex (placeholder in References).
2. **Kaggle 2017:** confirm the year and organiser of the KKBox competition.
3. **Gower 1971 and Wilcoxon 1945:** confirm the page ranges from JSTOR and restore them if confirmed.
4. **Alam et al. 2025:** the Crossref record spells the fourth author "Udddin". Check the article.
5. **Full-text reading (N1)** of the 13 screened studies and the 12 new sources. Confirm every characterisation, including Hooker et al.'s remove-and-retrain detail ([AUTHOR] note in §2.6) and Krishna et al.'s metric names.
6. **Krishna et al. 2022:** check for a peer-reviewed version.
7. **Conference-entry format:** some entries still carry conference place and dates (from the specification) and others do not. Harmonise.
8. **Screening scope:** a fuller search (more indexes, full texts) would strengthen §2.11–2.12. The current wording is deliberately limited to the screened set.
9. **Before submission:** remove the [V]/[P] tags, the drafting note in Chapter 2 and the remaining [AUTHOR] placeholders.
