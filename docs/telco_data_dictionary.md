# IBM Telco Customer Churn: data dictionary

**Source file:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (not included; see `dataset_sources.md`). It has 7,043 rows (one per customer) and 21 columns.

The value ranges and level counts below were profiled from the source file. The handling rules come from `src/telco_corrected/data.py` and `config.py`.

| Column | Raw type | Distinct values | Values or range | Role in the final models |
|---|---|---:|---|---|
| `customerID` | string | 7,043 | e.g. `0002-ORFBO` | Identifier only. It is used to check that the splits are disjoint and to join results; it is never a feature |
| `gender` | string | 2 | Female, Male | Feature |
| `SeniorCitizen` | integer | 2 | 0, 1 | Feature |
| `Partner` | string | 2 | No, Yes | Feature |
| `Dependents` | string | 2 | No, Yes | Feature |
| `tenure` | integer | 73 | 0–72 (months) | Feature |
| `PhoneService` | string | 2 | No, Yes | Feature |
| `MultipleLines` | string | 3 | No, No phone service, Yes | Feature |
| `InternetService` | string | 3 | DSL, Fiber optic, No | Feature |
| `OnlineSecurity` | string | 3 | No, No internet service, Yes | Feature |
| `OnlineBackup` | string | 3 | No, No internet service, Yes | Feature |
| `DeviceProtection` | string | 3 | No, No internet service, Yes | Feature |
| `TechSupport` | string | 3 | No, No internet service, Yes | Feature |
| `StreamingTV` | string | 3 | No, No internet service, Yes | Feature |
| `StreamingMovies` | string | 3 | No, No internet service, Yes | Feature |
| `Contract` | string | 3 | Month-to-month, One year, Two year | Feature |
| `PaperlessBilling` | string | 2 | No, Yes | Feature |
| `PaymentMethod` | string | 4 | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check | Feature |
| `MonthlyCharges` | float | 1,585 | 18.25–118.75 | Feature |
| `TotalCharges` | string in the raw file | 6,531 | 11 rows are blank (all with `tenure` = 0) | Converted to numeric, with blank set to 0.0. It is replaced by `ChargesDeviation` in the selected variant (below) |
| `Churn` | string | 2 | No, Yes | **Target** (Yes = 1). It is supplied with the data; its definition is not documented by the source |

## Engineered feature

**`ChargesDeviation`** = `TotalCharges − tenure × MonthlyCharges`. It is computed row by row and uses no fitted statistic.
- Variant A keeps `TotalCharges`; variant B replaces it with `ChargesDeviation`.
- The pre-registered decision rule in `config.py` selected **variant B** for all six final models: the final model files are named `*__B_ChargesDeviation__*`.
- The final models therefore use **19 features**: the 18 feature columns above plus `ChargesDeviation`, with `TotalCharges` dropped.

## Preprocessing

Category encoding, and SMOTENC where a strategy used it, are fitted **inside** the training folds only (`src/telco_corrected/pipelines.py`).

The data-quality profile is in `outputs/metrics/telco_eda_data_quality.csv` and `telco_eda_numeric_summary.csv`.

**Checked against the source file:**
- The 11 blank `TotalCharges` rows are exactly the 11 customers with `tenure` = 0.
- `Churn` is Yes for 1,869 customers and No for 5,174, a churn rate of 26.5%.
