# Data (not included)

The datasets are **not redistributed** in this repository:
- the IBM Telco CSV, whose Kaggle listing states "Data files © Original Authors";
- the KKBox WSDM Cup 2018 data, which is subject to the Kaggle competition rules and is about 35 GB.

The three sub-folders keep the layout the code expects:

| Folder | Expected content | How it is produced |
|---|---|---|
| `raw/` | `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Download from https://www.kaggle.com/datasets/blastchar/telco-customer-churn |
| `processed/` | `telco_train.csv`, `telco_test.csv` (the held-out Telco split) | `src/telco_corrected/data.py` reproduces the split with customer IDs; see `docs/split_and_label_documentation.md` |
| `samples/` | KKBox 10% user sample, filtered user logs, R30 labels, feature and model tables (about 1.1 GB) | The KKBox data-preparation commands in the main `README.md` |

**Where the raw KKBox data go.** The code reads the KKBox competition files from a folder named `kkbox-churn-prediction-challenge/`. That folder is expected **next to** the repository folder, or wherever the environment variable `KKBOX_DIR` points. The expected file layout is in `docs/dataset_sources.md` and `src/utils/paths.py`.
