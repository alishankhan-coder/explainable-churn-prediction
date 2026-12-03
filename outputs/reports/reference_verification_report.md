# Reference verification report: dissertation draft

**Date:** 2026-11-19

**Scope.**
- All 37 entries in `outputs/dissertation/11_references.md`.
- Every author–date citation in chapters `00`–`12`.
- Note: the earlier "36 entries" count missed the van den Goorbergh entry, which begins with a lower-case "van".

**Style target.** UWS Harvard *Cite Them Right* (https://uws-uk.libguides.com/referencing).

**No dissertation text or reference entry was changed by this audit.** Corrections are recommended below and recorded in `evidence_checklist.md`.

---

## 1. Method

Each entry was checked against an authoritative record, queried on 2026-11-19:

| Source | Used for |
|---|---|
| **Crossref REST API** (DOI registration metadata) | Journal articles, ACM proceedings, book chapters with DOIs |
| **Publisher / proceedings pages** | NeurIPS official BibTeX (papers.nips.cc); PMLR citation metadata (proceedings.mlr.press); JMLR volume 20 index; Springer Open article page (*Journal of Big Data*); the *Harvard Journal of Law & Technology* article PDF |
| **arXiv API** | The three preprints |
| **OpenAlex** | Secondary cross-check of conference papers and books, used only together with a primary record |
| **legislation.gov.uk** | GDPR title and date (EUR-Lex returned an empty page to the automated request) |
| **HTTP check** | The two Kaggle dataset URLs |

dblp and OpenReview could not be used: both returned bot-challenge pages.

**Status rules:**

| Status | Meaning |
|---|---|
| **Verified** | Authors, year, title, venue, volume/issue and pages (where the entry gives them) match an authoritative record |
| **Partially verified** | The work exists and the core elements match, but at least one element in the entry (usually an end page or page range, publisher or place) could not be confirmed from an authoritative record, or two records disagree |
| **Unverified** | The work's existence could not be confirmed |
| **Incorrect or incomplete** | An authoritative record contradicts the entry |

## 2. Summary

| Status | Count | References |
|---|---|---|
| Verified | **24** | Ahmad et al. 2019; Akiba et al. 2019; Alvarez-Melis and Jaakkola 2018; Ascarza 2018; Breiman 2001; Chawla et al. 2002; Chen and Guestrin 2016; Fisher, Rudin and Dominici 2019; Janzing, Minorics and Blöbaum 2020; Karimi, Schölkopf and Valera 2021; Kendall 1938; Krishna et al. 2022; Lou et al. 2013; Lundberg et al. 2020; Mothilal, Sharma and Tan 2020; Nori et al. 2019; Prokhorenkova et al. 2018; Ribeiro, Singh and Guestrin 2016; Rudin 2019; Saito and Rehmsmeier 2015; Slack et al. 2020; Ustun, Spangher and Liu 2019; van den Goorbergh et al. 2022; Verbeke et al. 2012 |
| Partially verified | **12** | Bergstra et al. 2011; Efron and Tibshirani 1993; GDPR 2016; Gower 1971; Hooker et al. 2019; Kaggle 2017; Kaggle 2018; Ke et al. 2017; Lundberg and Lee 2017; Shapley 1953; Wachter, Mittelstadt and Russell 2018; Wilcoxon 1945 |
| Unverified | **0** | — |
| Incorrect or incomplete | **1** | Platt 1999 (year and chapter title) |

**Citation cross-check:**
- Every reference-list entry is cited at least once.
- Every in-text citation has a matching entry.
- **One citation-form mismatch:** GDPR (§5.2).
- **One citation must change if the Platt correction is adopted:** "Platt, 1999" in §3.4.

## 3. Entry-by-entry results

**Key:**
- [S] = from the project specification;
- [A] = added in the draft from memory.

"Record" means the authoritative source consulted.

| # | Entry (as in draft) | Tag | Cited in | Record checked | Status | Findings | Recommended correction |
|---|---|---|---|---|---|---|---|
| 1 | Ahmad, Jafar and Aljoumaa (2019), *Journal of Big Data*, 6, article 28, doi 10.1186/s40537-019-0191-6 | S | §1.1, §2.1.2 | Crossref DOI; Springer Open page (volume 6, issue 1, article number 28) | **Verified** | All elements match | Optional: add issue (1) |
| 2 | Akiba et al. (2019) 'Optuna…', KDD '19, pp. 2623–2631 | A | §3.3 | Crossref DOI 10.1145/3292500.3330701 | **Verified** | Authors, venue and pages match | Add DOI |
| 3 | Alvarez-Melis and Jaakkola (2018), arXiv 1806.08049 | S | §1.1, §2.3.1, §8.3.2 | arXiv API | **Verified** | Matches | None |
| 4 | Ascarza (2018), *JMR*, 55(1), pp. 80–98 | S | §1.1, §2.4, §5.6, §8.2, §8.4, §9.4, §10.3 | Crossref DOI | **Verified** | Matches | None (but see literature audit L9 on how it is used in §5.6) |
| 5 | Bergstra et al. (2011) NeurIPS 24, pp. 2546–2554 | A | §3.3 | NeurIPS official BibTeX; OpenAlex | **Partially verified** | Authors, title, volume 24 and year match; publisher Curran Associates. **The official BibTeX gives no page range**, so pp. 2546–2554 is unconfirmed | Remove the page range, or replace it with the proceedings URL (https://papers.nips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html) and an accessed date |
| 6 | Breiman (2001), *Machine Learning*, 45(1), pp. 5–32 | A | §2.2.3 | Crossref DOI 10.1023/A:1010933404324 | **Verified** | Matches | Add DOI |
| 7 | Chawla et al. (2002), *JAIR*, 16, pp. 321–357 | A | §2.1.4 | Crossref DOI 10.1613/jair.953 | **Verified** | Matches | Add DOI |
| 8 | Chen and Guestrin (2016), KDD '16, pp. 785–794 | A | §2.1.2 | Crossref DOI 10.1145/2939672.2939785 | **Verified** | Matches | Add DOI |
| 9 | Efron and Tibshirani (1993) *An introduction to the bootstrap*. New York: Chapman & Hall | A | §3.5 | Crossref (two records); OpenLibrary | **Partially verified** | Authors, title and 1993 confirmed: a Springer US 1993 DOI record (10.1007/978-1-4899-4541-9) and OpenLibrary's first-publication year. A separate Chapman & Hall/CRC record is dated 1994. **Publisher and place "New York: Chapman & Hall" are not confirmed** by the records retrieved | Check the title page of the edition actually consulted. Cite that edition's publisher and place (and DOI if electronic) |
| 10 | European Parliament and Council of the European Union (2016) Regulation (EU) 2016/679 … *OJ* L 119, 4 May | A | §1.1, §9.4 | legislation.gov.uk (EU-derived text) | **Partially verified** | Title and adoption date (27 April 2016) confirmed. **OJ L 119 of 4 May 2016 not confirmed** (EUR-Lex not reachable by the automated request). **Citation-form mismatch:** in-text "(Regulation (EU) 2016/679)" does not match an entry headed "European Parliament and Council of the European Union" | Confirm OJ details on EUR-Lex manually. Reformat to the *Cite Them Right* pattern for EU legislation, so that the entry begins with the same element as the in-text citation (§5.2) |
| 11 | Fisher, Rudin and Dominici (2019), *JMLR*, 20(177), pp. 1–81 | A | §2.2.3 | JMLR volume 20 index: "(177):1−81, 2019" | **Verified** | Matches | Add URL (jmlr.org) |
| 12 | Gower (1971), *Biometrics*, 27(4), pp. 857–871 | A | §3.7.4 | Crossref DOI 10.2307/2528823 | **Partially verified** | Authors, title, volume, issue and **first page 857** confirmed. **The end page (871) is not in the record** | Confirm the end page on JSTOR; add DOI |
| 13 | Hooker et al. (2019) NeurIPS 32, pp. 9737–9748, Vancouver, 8–14 December | S | §1.1, §2.3.3, §3.6.4, §8.3.1 | NeurIPS official BibTeX | **Partially verified** | Authors, title, volume 32, year and Curran Associates confirmed. **The official BibTeX gives no page range; pp. 9737–9748 unconfirmed.** Conference place and date not checked | Drop the page range or confirm it from the printed proceedings. The URL in the entry is the official abstract page (keep it) |
| 14 | Janzing, Minorics and Blöbaum (2020), AISTATS, PMLR 108, pp. 2907–2916 | A | §2.2.1 | PMLR page citation metadata | **Verified** | Matches (PMLR spells the third author "Bloebaum") | Add URL (https://proceedings.mlr.press/v108/janzing20a.html) |
| 15 | Kaggle (2017) *WSDM – KKBox's churn prediction challenge* [Data set] | S | §2.1.1, §4.2.1 | HTTP check: URL resolves (200) | **Partially verified** | The page exists. **Title wording and year not confirmed** (the page content is script-rendered). The organiser (WSDM / KKBox) may be the more accurate "author" under *Cite Them Right* | Open the page, copy the exact title and year, and consider naming the organiser as author |
| 16 | Kaggle (2018) *Telco customer churn* [Data set] | S | §4.1.1 | HTTP check: URL resolves (200) | **Partially verified** | The page exists. **Title, year and author not confirmed.** The dataset is uploaded by a Kaggle user and is derived from IBM sample data, so "Kaggle" as author may be inaccurate | Open the page. Record the uploader/owner, title and date as shown. Consider acknowledging the IBM origin if the page states it |
| 17 | Karimi, Schölkopf and Valera (2021), FAccT '21, pp. 353–362 | S | §1.1, §2.4, §8.4 | Crossref DOI | **Verified** | Matches (the event place and date in the entry were not checked) | None |
| 18 | Ke et al. (2017) NeurIPS 30, pp. 3146–3154 | A | §2.1.2 | NeurIPS official BibTeX | **Partially verified** | All 8 authors, title, volume 30 and year confirmed. **Page range unconfirmed** (no pages in the official BibTeX) | As #5 (URL: …/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) |
| 19 | Kendall (1938), *Biometrika*, 30(1/2), pp. 81–93 | A | §2.3.1 | Crossref (OUP DOI 10.1093/biomet/30.1-2.81: 81–93) | **Verified** | Matches | Add DOI |
| 20 | Krishna et al. (2022), arXiv 2202.01602 | S | §1.1, §2.3.2, §8.3.3 | arXiv API | **Verified** (as the 2022 preprint) | Authors and order match. A 2023 Research Square version exists (DOI 10.21203/rs.3.rs-2963888/v1). Whether a peer-reviewed journal version exists **could not be checked** (OpenReview blocked) | Check for a peer-reviewed version and cite it if one exists. Otherwise keep the preprint citation |
| 21 | Lou et al. (2013), KDD '13, pp. 623–631 | A | §2.1.2 | Crossref DOI 10.1145/2487575.2487579 | **Verified** | Matches | Add DOI |
| 22 | Lundberg and Lee (2017) NeurIPS 30, pp. 4765–4774 | S | §1.1, §2.2.1 | NeurIPS official BibTeX | **Partially verified** | Authors, title, volume and year confirmed. **Page range unconfirmed** (no pages in the official BibTeX) | As #13 |
| 23 | Lundberg et al. (2020), *Nature Machine Intelligence*, 2(1), pp. 56–67 | A | §2.2.1 | Crossref DOI 10.1038/s42256-019-0138-9 (all 10 authors) | **Verified** | Matches | Add DOI |
| 24 | Mothilal, Sharma and Tan (2020), FAT* '20, pp. 607–617 | S | §1.1, §2.4 | Crossref DOI | **Verified** | Matches | None |
| 25 | Nori et al. (2019), arXiv 1909.09223 | S | §2.1.2 | arXiv API | **Verified** | Matches | None |
| 26 | **Platt, J. (1999)** 'Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods', in Smola et al. (eds) *Advances in large margin classifiers*. MIT Press, pp. 61–74 | A | §3.4 | Crossref chapter DOI 10.7551/mitpress/1113.003.0008; book DOI 10.7551/mitpress/1113.001.0001; OpenLibrary | **Incorrect or incomplete** | In the MIT Press record, the chapter on pp. 61–74 is titled **"Probabilities for SV Machines"**, and the book *Advances in Large-Margin Classifiers* (eds Smola, Bartlett, Schölkopf, Schuurmans) is dated **2000** (OpenLibrary: first published 2000). Editors, publisher and pages agree. The draft's title belongs to Platt's widely circulated 1999 manuscript, not to this chapter record | Choose one version and cite it exactly. **Book chapter:** Platt, J.C. (2000) 'Probabilities for SV machines', in Smola, A.J., Bartlett, P., Schölkopf, B. and Schuurmans, D. (eds) *Advances in large-margin classifiers*. Cambridge, MA: MIT Press, pp. 61–74. Available at: https://doi.org/10.7551/mitpress/1113.003.0008. Change the in-text citation in §3.4 to (Platt, 2000). Confirm against the chapter itself |
| 27 | Prokhorenkova et al. (2018) NeurIPS 31 | A | §2.1.2 | NeurIPS official BibTeX | **Verified** | Matches (the entry gives no pages) | Add URL |
| 28 | Ribeiro, Singh and Guestrin (2016), KDD '16, pp. 1135–1144 | S | §1.1, §2.2.2 | Crossref DOI | **Verified** | Matches | None |
| 29 | Rudin (2019), *Nature Machine Intelligence*, 1(5), pp. 206–215 | A | §2.1.2, §8.2 | Crossref DOI 10.1038/s42256-019-0048-x | **Verified** | Matches | Add DOI |
| 30 | Saito and Rehmsmeier (2015), *PLoS ONE*, 10(3), e0118432 | A | §2.1.3 | Crossref DOI 10.1371/journal.pone.0118432 | **Verified** | Matches | Add DOI |
| 31 | Shapley (1953) 'A value for n-person games', in Kuhn and Tucker (eds) *Contributions to the theory of games II*, pp. 307–317 | A | §2.2.1 | Crossref chapter DOI 10.1515/9781400881970-018 (Princeton UP); OpenAlex | **Partially verified** | Author, title, year, book and publisher confirmed. **Page range disagrees between records:** the Princeton chapter record gives **307–318**, while the title of a 1997 reprint record quotes 307–317. The editors (Kuhn and Tucker) are not stated in the records retrieved | Confirm the page range and editors from the volume. Cite the DOI |
| 32 | Slack et al. (2020), AIES '20, pp. 180–186 | A | §2.2.2 | Crossref DOI 10.1145/3375627.3375830 | **Verified** | Matches | Add DOI |
| 33 | Ustun, Spangher and Liu (2019), FAT* '19, pp. 10–19 | A | §2.4 | Crossref DOI 10.1145/3287560.3287566 | **Verified** | Matches | Add DOI |
| 34 | van den Goorbergh et al. (2022), *JAMIA*, 29(9), pp. 1525–1534 | A | §2.1.4, §5.5, §8.2 | Crossref DOI 10.1093/jamia/ocac093 | **Verified** | Matches | Add DOI |
| 35 | Verbeke et al. (2012), *EJOR*, 218(1), pp. 211–229 | A | §2.1.3, §8.2 | Crossref DOI 10.1016/j.ejor.2011.09.031 | **Verified** | Matches | Add DOI |
| 36 | Wachter, Mittelstadt and Russell (2018), *Harvard Journal of Law & Technology*, 31(2), pp. 841–887 | A | §1.1, §2.4, §9.4 | Journal PDF (jolt.law.harvard.edu): "Volume 31, Number 2, Spring 2018"; OpenAlex (first page 841); Crossref (SSRN 2017 version) | **Partially verified** | Journal, volume, issue, year and first page confirmed. **End page 887 not confirmed** (the article's contents list shows Appendix 2 beginning at p. 887) | Confirm the last page from the journal PDF. Add the journal URL |
| 37 | Wilcoxon (1945), *Biometrics Bulletin*, 1(6), pp. 80–83 | A | §3.6.4 | Crossref DOI 10.2307/3001968 | **Partially verified** | Author, title, volume, issue and **first page 80** confirmed. **End page 83 not in the record** | Confirm on JSTOR; add DOI |

## 4. References previously added from memory ([A])

All 25 [A] entries correspond to real publications or legislation. Of these:
- **16 verified:** Akiba, Breiman, Chawla, Chen, Fisher, Janzing, Kendall, Lou, Lundberg et al. 2020, Prokhorenkova, Rudin, Saito, Slack, Ustun, van den Goorbergh, Verbeke.
- **7 partially verified.**
  - Unconfirmed page ranges or end pages:
    - Bergstra and Ke (no pages in the official NeurIPS records);
    - Gower and Wilcoxon (end pages not in Crossref);
    - Wachter (end page);
    - Shapley (conflicting page ranges).
  - Publisher and place not confirmed: Efron and Tibshirani.
- **GDPR partially verified** (Official Journal citation and citation form).
- **Platt incorrect** (year 2000 and chapter title in the authoritative record).

No [A] reference was found to be fabricated. The van den Goorbergh et al. (2022) entry, previously flagged separately (R4), is verified.

Of the 12 [S] entries from the specification:
- **8 verified:** Ahmad, Alvarez-Melis, Ascarza, Karimi, Krishna, Mothilal, Nori, Ribeiro.
- **4 partially verified:** Hooker and Lundberg and Lee (page ranges); Kaggle 2017 and Kaggle 2018 (title, year and owner).

## 5. Consistency with UWS Harvard *Cite Them Right*

1. **DOIs are applied unevenly.** The [S] entries give DOIs or URLs; most [A] entries do not, although DOIs exist (listed in §3). Add "Available at: https://doi.org/…" to every entry that has a DOI, for consistency.
2. **EU legislation.** The in-text citation "(Regulation (EU) 2016/679)" does not match the entry's first element ("European Parliament and Council of the European Union"). Under *Cite Them Right*, the reference-list entry and the in-text citation should begin with the same element. For EU legislation, that is normally the legislation title and number. Reformat the entry accordingly and confirm the exact pattern in the UWS guide.
3. **Datasets.** "Kaggle" as author is a platform name. *Cite Them Right* asks for the author or owner of the dataset where identifiable (§3, #15–16).
4. **Conference papers are formatted inconsistently.** Some entries give the place and dates ([S]: Hooker, Lundberg and Lee, Ribeiro, Karimi, Mothilal); most [A] entries do not. Choose one pattern and apply it to all.
5. **Page ranges for NeurIPS papers.** The current official proceedings records give no page numbers. Either omit page ranges for all NeurIPS entries or confirm each from the printed proceedings. Do not keep unconfirmed ranges.
6. **Preprints.** The three arXiv entries already follow the "[Preprint]. Available at: … (Accessed: …)" pattern.
7. **Ordering.** The list is alphabetical. "van den Goorbergh" is filed under *v*, before "Verbeke", which is acceptable. Keep the chosen convention for name prefixes consistent.
8. **Verification tags** (**[S]**, **[A]** and notes in square brackets) are drafting aids. **Remove them before submission.**

## 6. Highest-priority actions

1. **Correct Platt** (#26): year 2000, chapter title "Probabilities for SV machines", initials J.C., DOI; change the in-text citation in §3.4.
2. **Resolve the GDPR citation form** and confirm the Official Journal details (#10).
3. **Confirm or remove the unconfirmed page ranges:** Bergstra, Ke, Lundberg and Lee, Hooker, Shapley; end pages for Gower, Wilcoxon and Wachter.
4. **Fix the dataset references** (#15–16): exact titles, years and owners.
5. **Confirm the publisher of the Efron and Tibshirani edition** consulted (#9).
6. **Add DOIs** to all [A] entries (§3 lists them).
7. **Check whether Krishna et al. has a peer-reviewed version** (#20).

Each of these is also logged in `evidence_checklist.md` (R9–R18).

---

## 7. Update (2026-11-19, final verification stage)

This section supersedes the statuses in §2–§6 where they differ. Since the corrections of the same day, the list has **62 entries**: the original 37, plus 25 added and verified sources.

### 7.1 Issues resolved in this stage

| Issue | Resolution | Evidence |
|---|---|---|
| **GDPR full title and Official Journal citation** | Full title: "…and repealing Directive 95/46/EC (General Data Protection Regulation) (Text with EEA relevance)". *Official Journal of the European Union* L 119, 4 May 2016, pp. 1–88. Entry completed; [P] removed | EU Publications Office Cellar metadata (SPARQL endpoint): expression title; OJ class R (L series), number 119, publication date 2016-05-04, pages 0001–0088. EUR-Lex itself returned an empty challenge page |
| **KKBox competition year and organiser** | Year 2017 confirmed. The competition was Task 2 of the **WSDM Cup 2018**, run 15 September–17 December 2017 and hosted on Kaggle. Entry annotated; [P] removed. The author element remains "Kaggle", the hosting platform; KKBox is not named as organiser on the official WSDM page | Official WSDM 2018 call for participants (wsdm-conference.org/2018/call-for-participants.html): task definition, Kaggle link, dates |
| **Alam et al., fourth author's spelling** | "Udddin" is printed this way on the published article (PDF p. 1 / printed p. 72), so it is retained as published; [P] removed | Publisher PDF (stoutjournals.org) |
| **Krishna et al., peer-reviewed version** | **Exists:** *Transactions on Machine Learning Research*, published 06/2024, OpenReview id jESY2WTZCe. Reference and all four in-text citations changed to **Krishna et al. (2024)** | PDF header "Published in Transactions on Machine Learning Research (06/2024)"; arXiv comments field; TMLR listing (jmlr.org/tmlr/papers) |
| **Gower and Wilcoxon page ranges** | **Not confirmable.** JSTOR serves a script-only page to automated access; Crossref and OpenAlex give first pages only (857, 80). The DOI is retained and no end page invented; [P] kept | Crossref, OpenAlex, JSTOR attempt |
| **Conference-reference format** | Standardised: Author (Year) 'Title', in *Proceedings title*. Place: Publisher, pp. Available at: DOI/URL. Event locations and dates are removed from all entries. A place of publication is given only where the DOI record states one: "New York: ACM" for ACM records; "San Diego, CA" for the NeurIPS 2022 DOI record. None for NeurIPS 2011–2019, IEEE DSAA or PMLR | Crossref `publisher-location` fields |
| **Hooker et al., remove-and-retrain** | Confirmed from the full text (PDF pp. 1–2, 7). The §2.6 [AUTHOR] note was replaced with a verified description | `full_text_reading_register.md` A1 |

### 7.2 Status now

| Status | Count | Entries |
|---|---|---|
| Verified | **60** | All others |
| Partially verified | **2** | Gower (1971) and Wilcoxon (1945): page ranges unconfirmable; DOI given |
| Unverified | 0 | — |
| Incorrect or incomplete | 0 | — |

**Cross-check (automated, 2026-11-19):** every one of the 62 entries is cited, and every in-text citation has an entry.

**Bibliographic verification is not full-text verification.** Content checks are recorded separately in `full_text_reading_register.md`. Eleven sources cited for their content have been assessed from abstracts only.
