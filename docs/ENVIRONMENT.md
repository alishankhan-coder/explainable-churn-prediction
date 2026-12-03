# Environment notes

## The environment the results were produced in

These details are recorded in `outputs/reports/audit_data/env_smoke_test.json` and `requirements-lock.txt` (a copy of `outputs/reports/audit_data/environment_pip_freeze.txt`).

| Item | Value |
|---|---|
| Python | 3.14.0 (64-bit, Windows) |
| Operating system | Windows 11 |
| Virtual environment | Not included in the repository; recreate it as below |
| Full package list with exact versions | `requirements-lock.txt` (131 packages) |

**Key versions** (from the freeze file):

| Area | Packages |
|---|---|
| Data handling | pandas 3.1.1, numpy 2.5.4, pyarrow 26.0.1, scipy 1.18.1 |
| Modelling and tuning | scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, interpret 0.7.8 (EBM), imbalanced-learn 0.14.2, optuna 5.0.0 |
| Explanations and counterfactuals | shap 0.54.1, lime 0.2.0.1, dice_ml 0.12 |
| Figures and dashboard | matplotlib 3.11.2, plotly 7.1.0, streamlit 1.67.0 |
| Tests | pytest 9.2.0 |

## `requirements.txt` and what it misses

`requirements.txt` lists minimum versions only.

The code also imports these packages, which the original `requirements.txt` did **not** list. They have now been appended to `requirements.txt` (unpinned), and all of them are in the lock file:

| Package | Used by |
|---|---|
| `pyarrow` 26.0.1 | Reading and writing every `.parquet` file, including the dashboard and the saved predictions |
| `psutil` 7.2.2 | `src/data/build_kkbox_logs.py`, `src/xai_telco/compute.py` |
| `nbformat` 5.11.1, `nbclient` 0.11.0 | `src/eda/build_notebooks.py` |
| `pytest` 9.2.0 | `tests/` |

**To recreate the environment closely,** install from the freeze file:

```bash
python -m venv myenv
myenv\Scripts\activate
pip install -r requirements-lock.txt
```

Two cautions apply:
- **The lock file has not been tested in a clean install.** If a pinned version is unavailable for your platform or Python version, install `requirements.txt` instead.
- **Use exact versions for saved models.** Loading the saved `joblib` models and calibrators needs the same scikit-learn, xgboost, lightgbm, catboost and interpret versions, because pickled models are not guaranteed to load across versions.

## Library patches

The counterfactual phases use two small DiCE workarounds that are part of the project code. The `dice_ml` installation itself was not modified.

| Patch | What it does |
|---|---|
| `src/cf_telco/dice_patch.py` | A performance-only replacement for `DiceGenetic.label_decode` |
| `src/cf_kkbox/dice_fix.py` | A crash fix for `DiceGenetic.find_counterfactuals` with very small discrete action spaces |

Both are described in dissertation Section 7.5 and in the counterfactual reports.
