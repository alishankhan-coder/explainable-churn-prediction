"""Central path configuration. No absolute paths are hardcoded.

PROJECT_ROOT is derived from this file's location. The KKBox raw data lives
outside the project (it is ~35 GB) and defaults to the sibling folder
``../kkbox-churn-prediction-challenge``; override it with the KKBOX_DIR
environment variable if the data is moved.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"
AUDIT_DIR = REPORTS_DIR / "audit_data"  # machine-readable audit outputs

TELCO_RAW = RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

KKBOX_DIR = Path(os.environ.get("KKBOX_DIR", PROJECT_ROOT.parent / "kkbox-churn-prediction-challenge"))
SPEC_DOCX = PROJECT_ROOT.parent / "MSc_Project_Specification_Churn_XAI.docx"

# Actual extracted layout: each CSV sits inside a folder of the same name;
# the "refresh" (v2) files sit under data/churn_comp_refresh/.
_REFRESH = Path("data") / "churn_comp_refresh"
KKBOX_FILES: dict[str, Path] = {
    "train": KKBOX_DIR / "train.csv" / "train.csv",
    "train_v2": KKBOX_DIR / "train_v2.csv" / _REFRESH / "train_v2.csv",
    "sample_submission_zero": KKBOX_DIR / "sample_submission_zero.csv" / "sample_submission_zero.csv",
    "sample_submission_v2": KKBOX_DIR / "sample_submission_v2.csv" / _REFRESH / "sample_submission_v2.csv",
    "members_v3": KKBOX_DIR / "members_v3.csv" / "members_v3.csv",
    "transactions": KKBOX_DIR / "transactions.csv" / "transactions.csv",
    "transactions_v2": KKBOX_DIR / "transactions_v2.csv" / _REFRESH / "transactions_v2.csv",
    "user_logs": KKBOX_DIR / "user_logs.csv" / "user_logs.csv",
    "user_logs_v2": KKBOX_DIR / "user_logs_v2.csv" / _REFRESH / "user_logs_v2.csv",
}
KKBOX_LABELLER = KKBOX_DIR / "WSDMChurnLabeller.scala"


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, SAMPLES_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR, REPORTS_DIR, AUDIT_DIR):
        d.mkdir(parents=True, exist_ok=True)
