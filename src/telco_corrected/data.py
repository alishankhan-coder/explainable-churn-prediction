"""Telco data: reproduce the legacy split WITH customerID, add a stratified validation split,
and build the two TotalCharges feature variants.

The legacy files data/processed/telco_{train,test}.csv are only READ (and compared for equality);
nothing in data/processed is written.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.telco_corrected.config import SEED, VAL_SIZE
from src.utils.paths import PROCESSED_DIR, TELCO_RAW

TARGET = "Churn"
ID = "customerID"
# SeniorCitizen is a 0/1 flag; treated as categorical so SMOTENC never interpolates it.
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
NUM_BASE = ["tenure", "MonthlyCharges"]
VARIANT_NUM = {"A_TotalCharges": "TotalCharges", "B_ChargesDeviation": "ChargesDeviation"}


def _legacy_clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Exactly the cleaning of src/prepare_telco.py, but keeping customerID."""
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df = df.drop_duplicates(subset=[ID])
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return df


def load_splits(verify_legacy: bool = True) -> dict[str, pd.DataFrame]:
    """Return {'train', 'val', 'test'} frames (with customerID). ``test`` is the untouched legacy test set."""
    df = _legacy_clean(pd.read_csv(TELCO_RAW))
    train_full, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    if verify_legacy:
        for name, part in (("telco_train.csv", train_full), ("telco_test.csv", test)):
            legacy = pd.read_csv(PROCESSED_DIR / name)
            mine = part.drop(columns=ID).reset_index(drop=True)
            if not mine.equals(legacy):
                raise AssertionError(f"reproduced split differs from legacy {name}")
    train, val = train_test_split(train_full, test_size=VAL_SIZE, random_state=SEED,
                                  stratify=train_full[TARGET])
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def split_manifest(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({ID: s[ID], "split": k, TARGET: s[TARGET]}) for k, s in splits.items()],
                     ignore_index=True)


def feature_columns(variant: str) -> tuple[list[str], list[str]]:
    return CAT_COLS, NUM_BASE + [VARIANT_NUM[variant]]


def make_xy(df: pd.DataFrame, variant: str) -> tuple[pd.DataFrame, pd.Series]:
    """Variant A: TotalCharges as is. Variant B: TotalCharges replaced by
    ChargesDeviation = TotalCharges - tenure * MonthlyCharges (row-wise; no fitted statistic)."""
    if variant not in VARIANT_NUM:
        raise ValueError(variant)
    X = df.copy()
    if variant == "B_ChargesDeviation":
        X["ChargesDeviation"] = X["TotalCharges"] - X["tenure"] * X["MonthlyCharges"]
    X["SeniorCitizen"] = X["SeniorCitizen"].astype(str)
    cats, nums = feature_columns(variant)
    return X[cats + nums].reset_index(drop=True), df[TARGET].reset_index(drop=True)


def category_levels(X_train: pd.DataFrame) -> list[list[str]]:
    """Category vocabulary from the TRAINING data only (sorted, deterministic)."""
    return [sorted(X_train[c].astype(str).unique().tolist()) for c in CAT_COLS]
