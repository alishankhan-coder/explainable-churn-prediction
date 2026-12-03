# Phase 0 — Project, Environment and Data Audit

- **Date:** 2026-11-11
- **Status:** COMPLETE
- **Supersedes:** the preliminary `docs/PHASE0_AUDIT.md`.

Companion reports:
- `telco_dataset_audit.md`
- `kkbox_dataset_audit.md`
- `phase_1_implementation_plan.md`

Machine-readable evidence is in `outputs/reports/audit_data/`.

## 1. Specification

| Item | Value |
|---|---|
| File | `../MSc_Project_Specification_Churn_XAI.docx` (69,206 bytes, modified 2026-10-19), in the folder *above* the project |
| `_revised` version | **does not exist** anywhere under `XAI Churn prediction/`. The file above was used and read in full |
| Ethics | No approval required (public anonymised data) |
| Timeline (from spec) | M1 data splits fixed: Thu 5 Nov (**passed**) · M2 models tuned: Thu 12 Nov · M3/M4 XAI evaluation and counterfactuals: Thu 26 Nov · M5 dashboard: Tue 1 Dec · submission: **Fri 4 Dec 2026** |

Points from the specification that differ from or add to the master instructions:
- The churn definition is "a user not renewing within 30 days of their subscription ending", and a KKBox *sample* is expected.
- Faithfulness must acknowledge the removal-shift problem (Hooker et al., 2019).
- Recommendations must be framed as hypotheses that need A/B testing or uplift modelling.

## 2. Existing project structure (before Phase 0)

```
Churn Prediction/
├── .gitignore            (ignores data/raw/*, data/processed/*, outputs/*)
├── README.md, app.py, requirements.txt
├── data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv      977,501 B
├── data/processed/telco_train.csv (713,870 B), telco_test.csv (178,939 B)   [2026-11-08 09:40]
├── docs/IMPLEMENTATION_PLAN.md
├── outputs/  6 × *_telco.joblib, telco_model_metrics.csv, profit_assumptions.json   [2026-11-08 09:41–09:42]
└── src/  prepare_telco.py, train_models.py, explain.py, evaluate_explanations.py, counterfactuals.py
```

- The folder is **not a git repository**, although the specification promises Git-based reproducibility.
- There are no notebooks and no `tests/` folder.
- The following were added in this phase, all as **new files** with no existing file overwritten:
  - `src/utils/paths.py`, which handles paths relatively and accepts a `KKBOX_DIR` override;
  - `src/audit/{env_smoke_test, telco_audit, kkbox_audit}.py`;
  - `tests/test_kkbox_label_logic.py`;
  - `outputs/reports/`.

## 3. Python environment

| Item | Value |
|---|---|
| Interpreter | CPython **3.14.0**, venv at `../myenv` (created from `C:\Python314`) |
| Hardware | 15.8 GB RAM, 8 logical CPUs, no GPU · free disk: D: 153 GB, C: 69 GB |
| Key packages | pandas 3.1.1 · numpy 2.5.4 · scikit-learn 1.9.1 · xgboost 3.4.1 · lightgbm 4.7.0 · catboost 1.2.10 · interpret 0.7.8 · shap 0.54.1 · lime 0.2.0.1 · dice-ml 0.12 · imbalanced-learn 0.14.2 · optuna 5.0.0 · streamlit 1.67.0 · scipy 1.18.1 · pyarrow 26.0.1 |
| Full freeze | `audit_data/environment_pip_freeze.txt` |

### Compatibility smoke test

Run with `python -m src.audit.env_smoke_test`. Result: **15 / 15 PASS**, see `audit_data/env_smoke_test.json`. It used synthetic data with numeric columns, *string* categorical columns and an imbalanced target.

- LR and DT inside an sklearn `Pipeline`, plus XGBoost, LightGBM, CatBoost (native categoricals) and EBM (string categoricals, global and local explanations).
- SMOTE and SMOTENC inside imblearn CV pipelines.
- Optuna TPE with 5 trials.
- SHAP `TreeExplainer` for XGBoost, LightGBM and CatBoost. The additivity error is ≤ 1.4e-6. `LinearExplainer` and `summary_plot` also ran.
- LIME tabular explanations.
- **DiCE** on an sklearn `Pipeline` with string categoricals and `features_to_vary`: the immutable feature `tenure` was respected.
- scipy `kendalltau`, a headless Streamlit `AppTest`, and joblib round-trips.

Warnings observed (not failures):
- dice-ml calls pandas `inplace=` keywords that are deprecated in pandas 3 (`Pandas4Warning`).
- pandas 3 now uses a dedicated `str` dtype, so code that checks `dtype == object` must use `select_dtypes(include=["object", "string"])`.

**Conclusion: Python 3.14 is usable. A separate 3.11 environment is not currently needed.** It remains a fallback if a later phase hits a real incompatibility, for example DiCE's genetic or KD-tree methods, which were not tested.

### Package decisions

- **pytest:** installed (9.2.0), because unit tests are required by rule 19. 10 tests already pass.
- **python-docx:** *not* installed. It isn't needed, because the specification was read with the standard library's `zipfile` and `xml` modules.
- **py7zr:** installed into a temporary scratch folder only, to read `.7z` headers. It is not in the project environment.
- The README's statement "Python 3.10/3.11 recommended" is outdated and is corrected in the README.

## 4. Existing Telco outputs

All confirmed present and loadable. Details are in `telco_dataset_audit.md`.

- Processed split: train 5,634 / test 1,409 rows, 19 features. It is **exactly reproducible** from the raw file.
- Six models: logistic_regression, decision_tree, xgboost, lightgbm, catboost, ebm. They reload and reproduce the metrics in `telco_model_metrics.csv` exactly.
- **The metrics are provisional** (no tuning, no validation split) and contain the profit bug.

## 5. KKBox files

Full details are in `kkbox_dataset_audit.md`. KKBox root: `../kkbox-churn-prediction-challenge/`

| Path (relative to KKBox root) | Bytes | Expected (7z header) | Complete |
|---|---|---|---|
| `train.csv/train.csv` | 46,667,771 | 46,667,771 | ✔ |
| `train_v2.csv/data/churn_comp_refresh/train_v2.csv` | 45,635,134 | 45,635,134 | ✔ |
| `sample_submission_zero.csv/sample_submission_zero.csv` | 45,635,134 | 45,635,134 | ✔ |
| `sample_submission_v2.csv/data/churn_comp_refresh/sample_submission_v2.csv` | 42,651,151 | 42,651,151 | ✔ |
| `members_v3.csv/members_v3.csv` | 427,921,437 | 427,921,437 | ✔ |
| `transactions.csv/transactions.csv` | 1,729,298,376 | 1,729,298,376 | ✔ |
| `transactions_v2.csv/data/churn_comp_refresh/transactions_v2.csv` | 115,394,513 | 115,394,513 | ✔ |
| `user_logs.csv/user_logs.csv` | 30,514,081,415 | 30,514,081,415 | ✔ |
| `user_logs_v2.csv/data/churn_comp_refresh/user_logs_v2.csv` | 1,431,465,728 | 1,431,465,728 | ✔ |
| `WSDMChurnLabeller.scala` | 7,050 | 7,050 (zip entry) | ✔ |

How completeness was verified, without loading any CSV:
1. The uncompressed sizes recorded in each `.7z` header were read from inside the original `.zip` and compared with the extracted files: all are byte-identical in size.
2. Every file ends with a newline, and its last line has the correct number of fields.

CRC checksums were *not* verified, because that would require fully decompressing the 7 GB archive. Size equality plus clean tails is strong but not cryptographic evidence.

## 6. Leftover archives and downloads (workspace housekeeping)

| Item | Status at 11:29 | Status at 11:50 |
|---|---|---|
| `../kkbox-churn-prediction-challenge.zip` (8,953,290,156 B) | present | **present**. This is the only remaining source copy |
| `../kkbox-churn-prediction-challenge/user_logs.csv.7z` (7.1 GB) | present | **absent** |
| `../kkbox-churn-prediction-challenge/user_logs_v2.csv.7z` (0.69 GB) | present | **absent** |
| `../Unconfirmed 742491.crdownload` (2.57 GB, incomplete browser download) | present | **absent** |
| `../archive (2)/` | empty folder | empty folder |

These three items were removed from the workspace between the two listings; this is harmless because the `.zip` still contains them. **Keep the `.zip`**: it is the only way to re-extract or CRC-verify the raw data.

## 7. Unresolved issues

1. The project is not under version control (`git init` is recommended before Phase 2).
2. The provisional Telco metrics must be replaced in Phase 3 and must not be reported.
3. Python 3.14 is untested with DiCE's `genetic` and `kdtree` methods.
4. `.gitignore` ignores all of `outputs/*`, which would exclude these reports from version control. An exception for `outputs/reports/` is proposed.
5. KKBox target and population questions: see `kkbox_dataset_audit.md` §7.
6. Timeline: M1 is overdue and M2 is due tomorrow, so the compute budget must stay modest.
