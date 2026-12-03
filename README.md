# Explainable Machine Learning for Customer Churn Prediction

**How stable, consistent and actionable are model explanations for churn?**

This repository is the code and saved results of an MSc research project (University of the West of Scotland, 2026). The project:
1. builds churn models for two subscription datasets;
2. tests how far SHAP, LIME and related explanations of those models can be trusted;
3. tests whether counterfactual explanations can support realistic retention actions.

> **Reviewers and examiners:** a step-by-step guide covering everything from downloading the data to checking that the results match is in [`docs/Reproduction_Guide.docx`](docs/Reproduction_Guide.docx).

---

## 1. Overview and objectives

**Research question.** How reliably and consistently do post-hoc explainability methods (SHAP and LIME) explain customer churn predictions across different machine learning models and subscription datasets? To what extent can these explanations support actionable and realistic retention strategies?

**Objectives:**
1. Prepare two churn datasets with leakage-safe splits, so that no information from evaluation data reaches training.
2. Train and compare baseline, black-box and interpretable models on predictive performance, calibration and estimated retention value.
3. Generate SHAP, LIME, permutation and EBM explanations, and measure their stability, agreement and faithfulness.
4. Generate DiCE counterfactuals under feasibility constraints, and check them against an exact enumeration of the permitted actions.
5. Present the frozen results in a Streamlit dashboard.

| | IBM Telco Customer Churn | KKBox (WSDM Cup 2018) |
|---|---|---|
| Type | Telecom snapshot, 7,043 customers | Music-streaming subscription panel |
| Churn label | Supplied with the data | Reconstructed: no renewal within 30 days of expiry (R30) |
| Split | Stratified 64 / 16 / 20 (train / validation / test) | Time-ordered monthly cohorts. Tuning Aug–Oct 2016, validation Dec 2016, test Feb 2017 (85,663 users) |

**Models** (six per dataset): logistic regression, decision tree, XGBoost, LightGBM, CatBoost (the reference model) and an Explainable Boosting Machine (EBM). Each model is tuned and calibrated, has its decision threshold fixed, and is then **frozen before a single test evaluation**.

**Explanations:**
- interventional SHAP;
- LIME;
- permutation importance;
- EBM shape functions and native explainers.

These are evaluated for **stability** (repeated runs), **agreement** (SHAP against LIME, and across models) and **faithfulness**. Faithfulness is measured by replacing top-ranked features with real values and comparing against size-matched random feature sets.

**Counterfactuals:** DiCE under immutable-feature and feasibility rules, benchmarked against **exhaustive enumeration** of the permitted actions. They are assessed for validity, proximity, sparsity, plausibility, robustness, stability and actionability.

**Main findings:**

| Finding | Telco | KKBox |
|---|---|---|
| Best models | Boosted trees | Boosted trees |
| Best test PR-AUC | 0.668 | 0.448 |
| EBM matched the boosted trees | Yes | No |
| SHAP top-5 features: faithful, and stable to the explainer's own randomness | Yes | Yes |
| SHAP–LIME top-5 overlap | 0.71–0.85 | 0.42–0.52 |
| Valid counterfactual exists (share of flagged customers) | 96% | 73.9% |

- The low KKBox agreement is mostly due to LIME inflating rare binary states, and to logistic regression splitting credit between correlated features.
- Valid counterfactuals almost always worked through one commitment lever.
- On KKBox, auto-renewal is partly built into the churn label.

Details are in `outputs/reports/` (section 7).

> **Scope.** The data are historical and observational. Explanations describe *model behaviour*, not causes. A valid counterfactual means the frozen model's score falls below its threshold; it is **not** evidence that a retention action would make a customer stay.

---

## 2. Methodology and workflow

```
raw data ──► data preparation & labels ──► features ──► tuning (CV) ──► calibration & thresholds
   │                                                                          │
   │                                                       freeze configuration + SHA-256 hashes
   │                                                                          │
   └─ audits / EDA                                        one-time test scoring (guarded)
                                                                              │
                        ┌─────────────────────────────────────────────────────┤
                        ▼                                                     ▼
          explanations (SHAP, LIME, permutation, EBM)        counterfactuals (DiCE vs exact enumeration)
          stability · agreement · faithfulness              validity · feasibility · robustness · actionability
                        └──────────────► cross-dataset comparison ◄───────────┘
                                                  │
                                         Streamlit dashboard (reads saved results only)
```

**Integrity safeguards built into the code:**
- **Fixed in advance.** Decision rules and settings are written in each phase's `config.py` before results are produced.
- **Leakage checks.** Features use only data available at the prediction date, with ten automated checks (L1–L10) for KKBox.
- **Resampling inside training only.** SMOTE and SMOTENC are applied only within the training folds.
- **Frozen models.** The model configurations are frozen and hashed, and the frozen files are verified before scoring.
- **One-time test scoring.** The test stages refuse to score a test set twice.

---

## 3. Repository structure

The code resolves every path from the repository root (`src/utils/paths.py`), so the layout below must be kept. `outputs/` holds the results, artefacts, figures and reports.

```
.
├── README.md                  this file
├── requirements.txt           dependencies (minimum versions)
├── requirements-lock.txt      exact versions of the environment that produced the results
├── app.py                     Streamlit dashboard (user interface)
├── dashboard/                 read-only data loaders for the dashboard
├── src/
│   ├── utils/                 path configuration, figure style
│   ├── audit/                 environment and dataset audits (read-only)
│   ├── eda/                   exploratory analysis and notebook builder
│   ├── prepare_telco.py       Telco train/test split (writes data/processed/)
│   ├── data/                  KKBox sampling, 30.5 GB log streaming, R30 labels
│   ├── features/              KKBox feature table and leakage checks
│   ├── telco_corrected/       Telco modelling: tuning, calibration, thresholds, value analysis, one-time test
│   ├── kkbox_model/           KKBox modelling: grouped-CV tuning, calibration, freeze, one-time test, sensitivity
│   ├── xai_telco/, xai_kkbox/ explanation computations and stability/agreement/faithfulness analyses
│   └── cf_telco/, cf_kkbox/   counterfactuals: action spaces, exact enumeration, DiCE, evaluation
├── tests/                     264 pytest tests (pipeline and dashboard)
├── notebooks/                 EDA notebooks (executed, with outputs)
├── data/                      empty placeholders: datasets are not redistributed (data/README.md)
├── docs/                      code and results map, dataset sources, data dictionary, splits and labels, environment
└── outputs/
    ├── metrics/               model performance, CIs, calibration, value analysis, tuning and sensitivity results
    ├── xai/                   SHAP/LIME/permutation/native explanation arrays and analysis tables
    ├── cf/                    counterfactual designs, enumeration and DiCE results, summary tables
    ├── models/                frozen final models and calibrators (+ validation-stage fits), with SHA-256 manifests
    ├── figures/               all research figures (79 PNG)
    └── reports/               detailed phase reports, audits, progress log, run logs
```

**Where to look:**
- **Which module does what, and where each result lives:** `docs/CODE_AND_RESULTS_MAP.md`.
- **The figures used in the dissertation:** section 4 of that file.

---

## 4. Prerequisites and installation

**Requirements:**
- **Python 3.14.** The results were produced with Python 3.14.0 on Windows 11.
- **Memory and disk for KKBox.** The KKBox log stream peaked at about 5 GB of RAM in the original run. The raw KKBox data take about 35 GB of disk and the derived samples about 1.1 GB.
- **Datasets** for any re-run (section 5.1). They are not needed to inspect the results, browse the dashboard or run most tests.

```bash
git clone <this repository>
cd explainable-churn-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt   # exact versions (recommended)
# or: pip install -r requirements.txt  # minimum versions
```

**Why exact versions matter.** Loading the saved models (`*.joblib`) needs the same scikit-learn, XGBoost, LightGBM, CatBoost and interpret versions, so use the lock file to reuse the frozen models.

**Lock-file caveat.** The lock file has not been tested in a clean install on other platforms. See `docs/ENVIRONMENT.md` for details, including two small DiCE workarounds that live in the project code.

---

## 5. Running the project

**Run every command from the repository root.**

### 5.0 Without any data

```bash
streamlit run app.py              # dashboard at http://localhost:8501 (reads saved results only)
python -m pytest tests -q         # test suite
```

**Dashboard without data:**
- **Works:** model metrics and thresholds, global SHAP importance, and local SHAP/LIME explanations for the common explanation sets. Checked for this repository.
- **Shows "Saved artefact not found":** the customer explorer and the counterfactual panels. They need the per-customer prediction tables, which are not distributed because they contain dataset IDs and labels.
  - **To fill these panels,** add the data and run the test-scoring stages (5.2, 5.3), which write the prediction tables.
  - **The KKBox counterfactual panel** also needs `outputs/cf/kkbox/sample_manifest.csv`, which lists user IDs. `cf_kkbox.run --stage design` writes it only when `outputs/cf/kkbox/design.json` is absent, so run that stage on a copy without `design.json`. The design is seed-fixed, but this rebuild was not re-run for this repository.

**Test suite without any data:** 153 passed, 57 failed, 48 errors and 6 skipped, out of 264 tests (checked for this repository).
- **Why tests fail or error:** each one needs a dataset file (`data/raw/…`, `data/samples/…`) or a per-customer table that is not distributed.
- **Why tests are skipped:** they report "not produced yet" or "not scored yet".
- **With the data in place** and the test stages re-run, the original project passed all 264 tests.

### 5.1 Get the data

| Dataset | Where to get it | Where to put it |
|---|---|---|
| IBM Telco | https://www.kaggle.com/datasets/blastchar/telco-customer-churn | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| KKBox | https://www.kaggle.com/c/kkbox-churn-prediction-challenge (accept the competition rules) | Extract to a folder `kkbox-churn-prediction-challenge/` **next to** this repository, or set `KKBOX_DIR` to its location |

The expected KKBox file layout and the data dictionaries are in `docs/dataset_sources.md` and `docs/telco_data_dictionary.md`.

### 5.2 Telco

```bash
python -m src.prepare_telco                                   # held-out train/test split -> data/processed/
python -m src.audit.telco_audit                               # optional: dataset audit
python -m src.eda.telco_eda                                   # EDA figures and tables

# Reproduce the test results from the frozen models (about 1.5 min):
python -m src.telco_corrected.run_test --stage test           # one-time scoring of the test set with the frozen models
python -m src.telco_corrected.run_test --stage report         # metrics, paired bootstrap CIs, value analysis, calibration
python -m src.telco_corrected.figures_test

# Full re-run from scratch (hours; needs a copy without the frozen outputs, see 5.6):
python -m src.telco_corrected.run_validation --stage tune1    # then: eval1, variant, tune2, eval2, final, timing
python -m src.telco_corrected.figures
python -m src.telco_corrected.run_test --stage freeze         # refuses if already frozen
python -m src.telco_corrected.run_test --stage refit          # refuses to overwrite final models

# Explanations and counterfactuals:
python -m src.xai_telco.run --stage design                    # then: compute, analyse, figures
python -m src.cf_telco.run --stage design                     # then: pilot --workers 6, validate-pilot, full --confirm-full
python -m src.cf_telco.summarise
python -m src.cf_telco.support_sensitivity
```

### 5.3 KKBox

```bash
python -m src.audit.kkbox_audit                               # optional: inventory, schemas, label reconstruction (~10 min)
python -m src.data.kkbox_sampling                             # deterministic 10% user sample (~2 min)
python -u -m src.data.build_kkbox_logs --confirm-full         # stream the 30.5 GB user_logs.csv (~7 min, ~5 GB RAM)
python -m src.data.validate_kkbox_logs
python -m src.data.build_kkbox_labels                         # R30 labels
python -m src.features.build_kkbox_features                   # feature table + leakage checks L1–L10 (~7 min)
python -m src.eda.kkbox_eda

# Reproduce the February 2017 test results from the frozen models (about 15 min):
python -m src.kkbox_model.run test                            # one-time scoring (refuses if predictions exist)
python -m src.kkbox_model.diagnostics --with-test
python -m src.kkbox_model.summarise

# Full re-run (hours):
python -m src.kkbox_model.tune logistic_regression decision_tree xgboost lightgbm catboost ebm
python -m src.kkbox_model.run calibrate                       # then: validate, freeze, test, sensitivity

# Explanations and counterfactuals:
python -c "from src.xai_kkbox import run; run.compute_all()"  # per-model computations (resumable)
python -m src.xai_kkbox.run --stage december                  # then: analyse, figures, verify
python -m src.cf_kkbox.run --stage manifest                   # then: design, enumerate
python -c "from src.cf_kkbox import run; run.dice('full')"
python -m src.cf_kkbox.run --stage evaluate                   # then: summarise, verify
```

**On Windows**, the two `python -c` commands are the documented way to start stages that use worker processes.

### 5.4 Notebooks

```bash
python -m src.eda.build_notebooks                             # re-executes notebooks/01_telco_eda.ipynb and 02_kkbox_eda.ipynb
```

### 5.5 Tests

```bash
python -m pytest tests -q
```

The suite has 264 tests:
- 235 cover the pipeline: data and label construction, leakage checks, split integrity, calibration and thresholds, one-time scoring guards, explanation calculations and counterfactual feasibility rules;
- 29 cover the dashboard.

### 5.6 One-time guards

The freeze, refit, test-scoring and full-counterfactual stages **refuse to run** if their outputs already exist, so that a test set is never scored twice and frozen artefacts are never overwritten.
- **Re-using the frozen models.** This repository contains no prediction tables, so the test-scoring stages run once after you add the data.
- **Re-running from scratch.** Work on a copy, and remove the frozen configuration and model files from it first. A full re-run produces **new** results; it is not the frozen record.

---

## 6. Reproducing the main results

| Result | How |
|---|---|
| Telco test metrics, CIs, value analysis | Section 5.2, "Reproduce the test results": `prepare_telco`, then `run_test --stage test` and `--stage report`. Compare with the saved `outputs/metrics/telco_corrected/test/*.csv` |
| KKBox February test metrics | Section 5.3: build the KKBox model table, then `kkbox_model.run test`. Compare with `outputs/metrics/kkbox/test/*.csv` |
| Explanation and counterfactual analyses | Section 5.2 and 5.3 explanation and counterfactual stages. These take hours (one process per model) |
| Cross-dataset comparison | No script. `outputs/reports/telco_kkbox_comparative_analysis.md` is a written synthesis that cites the source report for every number |

**Reproduction check run for this repository.** Each test set was re-scored once with the frozen models in a scratch copy of this repository, and the regenerated tables were compared with the saved ones:
- **Telco:** after adding the CSV, `prepare_telco`, `run_test --stage test` and `--stage report` took about 1.5 minutes. All metric, CI, calibration, profit and validation-against-test tables were **identical** to the saved ones.
- **KKBox:** with the derived input tables (whose SHA-256 hashes are checked by the stage), `kkbox_model.run test` took about 15 minutes. All 11 February metric, bootstrap, calibration and value tables were **identical**.

Only the timing files differ.

---

## 7. Important outputs

| Output | Location |
|---|---|
| Final test metrics | `outputs/metrics/telco_corrected/test/test_final_metrics.csv`, `outputs/metrics/kkbox/test/metrics_february_*.csv` |
| Model comparison, tuning, sensitivity | `outputs/metrics/kkbox/tables/`, `outputs/metrics/telco_corrected/validation_*.csv` |
| Frozen configurations and hashes | `outputs/metrics/*/frozen_configuration.json`, `.sha256`, `outputs/metrics/kkbox/final_artifacts_sha256.txt` |
| Explanation stability, agreement, faithfulness | `outputs/xai/{telco,kkbox}/tables/` |
| Counterfactual results | `outputs/cf/telco/full/tables/`, `outputs/cf/kkbox/tables/` |
| Frozen models | `outputs/models/telco_corrected/final/`, `outputs/models/kkbox/final/` |
| Figures | `outputs/figures/` (the seven dissertation figures are listed in `docs/CODE_AND_RESULTS_MAP.md`) |
| Phase reports | `outputs/reports/`. Start with `telco_corrected_test_report.md`, `kkbox_modelling_report.md`, `telco_xai_report.md`, `kkbox_xai_report.md`, `telco_counterfactual_report.md`, `kkbox_counterfactual_report.md` and `telco_kkbox_comparative_analysis.md` |

---

## 8. Limitations and known issues

**Data and compute:**
- **Datasets not included.** Telco ("Data files © Original Authors") and KKBox (Kaggle competition rules, about 35 GB) must be downloaded separately. For the same reason, files that pair dataset identifiers with labels, and the raw DiCE logs holding full customer feature vectors, are not in this repository: the per-customer prediction tables, the Telco split manifest, the KKBox tuning index, the KKBox counterfactual sample manifest and `records.jsonl`. The pipeline writes them again from the data.
- **Compute.** Tuning, explanation and DiCE runs each take hours on a desktop machine.
- **Excluded intermediates.** Intermediate tuning arrays (non-selected trials, out-of-fold tables) are not included. The selected trials' out-of-fold arrays are included, so `kkbox_model.run calibrate` can be re-run.

**Reproducibility:**
- **Tuning.** After an interrupted run is resumed, Optuna's TPE proposals differ from those of an uninterrupted run, so re-tuning may select slightly different hyperparameters.
- **Missing intermediate files.** `src/audit/telco_audit.py` (an optional audit) also inspects model and metric files from an earlier, superseded Telco baseline that are not part of this repository. It stops with a `FileNotFoundError` at that step. Its saved outputs are in `outputs/reports/audit_data/` and `outputs/reports/telco_dataset_audit.md`. Several verify stages (`xai_kkbox.run --stage verify`, `cf_kkbox.run --stage verify`) compare hashes of files that include the excluded prediction tables. They report those files as missing until the test stages have been re-run.
- **Local paths in logs.** In the execution logs (`outputs/reports/run_logs/`, `outputs/reports/audit_data/`), absolute local paths were replaced by placeholders such as `<PROJECT_ROOT>` and `<KKBOX_DIR>`.

**Research limitations.** The full list (observational data, label reconstruction, frozen-model stability only, fairness not evaluated) is in the dissertation and `outputs/reports/telco_kkbox_comparative_analysis.md`.

---

## 9. Data sources

- BlastChar (2018), *Telco customer churn* (Version 1), Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn. Kaggle's dataset page attributes it to IBM sample data sets.
- Kaggle (2017), *WSDM – KKBox's churn prediction challenge*. https://www.kaggle.com/c/kkbox-churn-prediction-challenge
