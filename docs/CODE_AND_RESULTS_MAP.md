# Code and results map

The repository keeps the project's **original layout**, because the code imports `src.…` and resolves every path from the repository root (`src/utils/paths.py`). This map gives the categorical view: which module does what, and where each saved result lives.

**All commands run from the repository root.** They are listed with their stages in the main `README.md`.

## 1. Source code by research activity

| Activity | Modules | Dissertation |
|---|---|---|
| Path configuration and figure style | `src/utils/paths.py`, `src/utils/plotting.py` | — |
| Environment and dataset audits (read-only) | `src/audit/env_smoke_test.py`, `telco_audit.py`, `kkbox_audit.py`, `kkbox_label_gap_diagnostics.py` | Sections 3.8, 4.1–4.2 |
| Exploratory data analysis | `src/eda/telco_eda.py`, `kkbox_eda.py`, `build_notebooks.py` (builds and executes the notebooks) | Chapter 4 |
| **Data preparation: KKBox** | `src/data/kkbox_sampling.py` (deterministic 10% user sample), `kkbox_stream.py` and `build_kkbox_logs.py` (streaming filter for the 30.5 GB log), `validate_kkbox_logs.py` | Section 4.2.2 |
| **Label generation: KKBox R30** | `src/data/kkbox_labels.py` (target definition), `build_kkbox_labels.py` | Section 4.2.3 |
| **Feature engineering: KKBox** | `src/features/kkbox_features.py` (feature table and leakage checks L1–L10), `kkbox_log_features.py`, `build_kkbox_features.py` | Sections 4.2.4–4.2.5 |
| **Data preparation and features: Telco** | `src/telco_corrected/data.py` (split reproduction, validation split, `ChargesDeviation`) | Section 4.1 |
| **Modelling: Telco** (training, tuning, calibration, thresholds, value analysis, one-time test) | `src/telco_corrected/config.py`, `pipelines.py`, `metrics.py`, `run_validation.py`, `run_test.py`, `figures.py`, `figures_test.py` | Chapter 5 |
| **Modelling: KKBox** | `src/kkbox_model/config.py`, `data.py`, `models.py`, `tune.py` (Optuna, grouped CV), `evaluate.py`, `run.py` (calibrate, validate, freeze, test, sensitivity), `diagnostics.py`, `summarise.py` | Chapter 5 |
| **Explainability: Telco** (SHAP, LIME, permutation importance, EBM and native checks; stability, agreement, faithfulness) | `src/xai_telco/config.py`, `core.py`, `compute.py`, `analysis.py`, `figures.py`, `run.py` | Chapter 6 |
| **Explainability: KKBox** (as above, plus the December diagnostic) | `src/xai_kkbox/config.py`, `core.py`, `compute.py`, `lime_kk.py`, `analysis.py`, `december.py`, `figures.py`, `run.py` | Chapter 6 |
| **Counterfactuals: Telco** (DiCE, exact enumeration, feasibility, robustness) | `src/cf_telco/config.py`, `design.py`, `features.py`, `models.py`, `enumeration.py`, `generate.py`, `dice_patch.py`, `evaluate.py`, `summarise.py`, `support_sensitivity.py`, `run.py` | Chapter 7 |
| **Counterfactuals: KKBox** | `src/cf_kkbox/config.py`, `design.py`, `features.py`, `models.py`, `enumeration.py`, `generate.py`, `dice_fix.py`, `evaluate.py`, `summarise.py`, `run.py` | Chapter 7 |
| **Cross-dataset comparison** | No separate code. It is a written synthesis of the saved results: `outputs/reports/telco_kkbox_comparative_analysis.md` | Chapter 8 |
| **Streamlit dashboard** | `app.py` (interface) and `dashboard/data.py` (read-only loaders) | Appendix C |
| **Automated tests** | `tests/` (13 test modules) | Section 3.8 |

**Hyperparameter optimisation** is in `src/telco_corrected/run_validation.py` (stages `tune1` and `tune2`) and `src/kkbox_model/tune.py`. Search spaces and budgets are in each `config.py`.

## 2. Saved results by type

| Type | Telco | KKBox |
|---|---|---|
| Final test metrics (PR-AUC, ROC-AUC, F1, Brier, top-10% precision and recall) | `outputs/metrics/telco_corrected/test/test_final_metrics.csv` | `outputs/metrics/kkbox/test/metrics_february_all.csv` (plus `_seen`, `_unseen`) |
| Confidence intervals and paired comparisons | `test/test_paired_vs_reference.csv` | `test/bootstrap_february_*.csv`; `tables/model_comparison.csv` |
| Per-customer predictions (from which confusion matrices and ROC and PR curves are computed) | `test/test_predictions.parquet`: **not in the public repository** (contains `customerID` and labels; written by `run_test --stage test`) | `test/test_predictions.parquet`, `validation/validation_predictions.parquet`: **not in the public repository** (contain `msno` and labels) |
| Calibration | `test/test_calibration_curves.csv` | `test/calibration_curves_february_*.csv`; `calibration_curves_oof.csv`; `calibration_threshold_oof.csv` |
| Value (retention profit) analysis | `test/test_profit_sensitivity.csv`; validation equivalent | `test/value_grid_february_all.csv`, `value_reference_february_all.csv` |
| Validation stage and model selection | `outputs/metrics/telco_corrected/validation_*.csv`, `decision_*.json` | `outputs/metrics/kkbox/validation/`, `cv_vs_december.csv`, `reference_model.json` |
| Hyperparameter tuning | `outputs/metrics/telco_corrected/studies/` (per-study JSON) | `outputs/metrics/kkbox/studies/*_trials.csv`, `*_best.json`, `optuna_kkbox.db`; `tables/tuning_summary_best_params.csv` |
| Frozen configuration and hashes | `telco_corrected/frozen_configuration.json` (+ `.sha256`), `frozen_calibrators.joblib` | `kkbox/frozen_configuration.json` (+ `.sha256`), `final_artifacts_sha256.txt` |
| Sensitivity analyses | `validation_profit_sensitivity.csv` | `outputs/metrics/kkbox/sensitivity/A_…`–`E_…` (JSON and CSV) and `tables/sensitivity_summary.csv` |
| Segment diagnostics | — | `outputs/metrics/kkbox/diagnostics/` |
| SHAP and LIME raw values | `outputs/xai/telco/<model>/shap_test.npz`, `lime_common.npz` | `outputs/xai/kkbox/<model>/shap_main.npz`, `lime_common.npz` |
| Global importance (SHAP, permutation, EBM) | `outputs/xai/telco/tables/global_importance.csv`; `<model>/permutation_importance.csv` | `outputs/xai/kkbox/tables/global_importance.csv`, `group_permutation_importance.csv`, `ebm_term_importance.csv` |
| **Stability** | `xai/telco/tables/stability_*.csv` | `xai/kkbox/tables/stability_*.csv` |
| **Agreement** (SHAP–LIME, cross-model, cross-method) | `xai/telco/tables/agreement_*.csv`, `disagreement_*.csv` | `xai/kkbox/tables/agreement_*.csv`, `disagreement_*.csv` |
| **Faithfulness** | `xai/telco/tables/faithfulness_*_summary.csv`; `<model>/faithfulness_*.csv` | `xai/kkbox/tables/faithfulness_*_summary.csv`; `<model>/faithfulness_*.csv` |
| LIME local fit and native cross-checks | `lime_local_fit_r2.csv`, `native_explainer_check.csv` | `lime_local_fit.csv`, `correctness_checks.csv` |
| December diagnostic | — | `outputs/xai/kkbox/december/` |
| **Counterfactual samples** | `outputs/cf/telco/design.json` | `outputs/cf/kkbox/design.json` (`sample_manifest.csv`, which lists user ids, is not in the public repository) |
| Exact enumeration | `outputs/cf/telco/full/enumeration_summary.csv`, `enumeration_scenarios.parquet` | `outputs/cf/kkbox/enumeration/` |
| DiCE outputs and evaluation | `outputs/cf/telco/full/counterfactuals.csv`, `queries.csv`, `benchmark_*`, `robustness_seed_method.csv` | `outputs/cf/kkbox/full/` (the raw DiCE `records.jsonl` logs, which hold full customer feature vectors, are not in the public repository) |
| Counterfactual summary tables | `outputs/cf/telco/full/tables/` | `outputs/cf/kkbox/tables/` |
| Stricter-support sensitivity | `outputs/cf/telco/full/support_sensitivity/` | — |
| Pilot runs (pre-registered pilots before the full run) | `outputs/cf/telco/pilot/` | `outputs/cf/kkbox/pilot/` |
| Cross-dataset comparison | `outputs/reports/telco_kkbox_comparative_analysis.md` | (same) |

## 3. Frozen models

- **Telco:** `outputs/models/telco_corrected/final/`. These are the six final pipelines, refitted on train + validation.
  - `outputs/models/telco_corrected/` holds the validation-stage fits (variant A/B × imbalance strategy). They are kept because they support the variant and strategy selection.
- **KKBox:** `outputs/models/kkbox/final/` (models plus calibrators, fitted Aug–Dec 2016).
  - `outputs/models/kkbox/validation/` holds the Aug–Oct fits used for December validation and for the December diagnostic (Figure 6.4).
  - `outputs/models/kkbox/dev/` holds small development fits.
  - Each final set has a SHA-256 manifest.

These are `joblib` files. Load them only with the library versions in `requirements-lock.txt`, and only from a trusted source, because joblib and pickle files can run code when loaded.

## 4. Figures

All research figures are in `outputs/figures/<area>/`. The seven figures used in the dissertation are:

| Dissertation | File |
|---|---|
| Figure 5.1 | `outputs/figures/kkbox_model/kkbox_pr_auc_cv_dec_feb.png` |
| Figure 6.1 | `outputs/figures/xai_telco/shap_global_all_models.png` |
| Figure 6.2 | `outputs/figures/xai_kkbox/global_shap.png` |
| Figure 6.3 | `outputs/figures/xai_kkbox/faithfulness_local.png` |
| Figure 6.4 | `outputs/figures/xai_kkbox/december_diagnostic_cells.png` |
| Figure 7.1 | `outputs/figures/cf_telco/support_sensitivity.png` |
| Figure 7.2 | `outputs/figures/cf_kkbox/risk_before_after.png` |

The other 72 figures are supplementary outputs of the same experiments, cited in the phase reports.

## 5. Phase reports (`outputs/reports/`)

These are the detailed write-ups behind each chapter: audits, implementation plans, the validation and test reports, the XAI and counterfactual reports, the comparative analysis and the progress log.

**Execution records** are in `outputs/reports/run_logs/`: run logs and the pre-run and post-run SHA-256 files for the one-time test and explanation runs. **Audit data** are in `outputs/reports/audit_data/`. In these logs, absolute local paths were replaced by placeholders (`<PROJECT_ROOT>`, `<KKBOX_DIR>`, `<VENV>`, `<WORKSPACE>`, `<TEMP>`); nothing else was changed.

