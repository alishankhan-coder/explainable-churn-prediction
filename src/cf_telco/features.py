"""Feature roles, per-customer allowed transitions, the price-consistency layer and an independent feasibility checker.

All functions operate on RAW feature frames (the 19 model inputs with category strings, SeniorCitizen as "0"/"1"),
which is what the frozen pipelines accept.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

from src.cf_telco import config as C
from src.xai_telco import core

SERVICES = ["PhoneService", "MultipleLines", "InternetService"] + C.ADDONS


def feature_names() -> list[str]:
    return core.feature_names()


def categorical_names() -> list[str]:
    return [f for f in feature_names() if f not in C.CONTINUOUS]


@lru_cache(maxsize=1)
def train_frame() -> pd.DataFrame:
    """Train+val raw features (the frozen models' fit data) - the reference population for DiCE and plausibility."""
    return core.datasets()["X_trv"].reset_index(drop=True)


@lru_cache(maxsize=1)
def levels() -> dict[str, list[str]]:
    X = train_frame()
    return {c: sorted(X[c].astype(str).unique().tolist()) for c in categorical_names()}


# --------------------------------------------------------------------------- price model
def price_design(X: pd.DataFrame) -> pd.DataFrame:
    """Explicit service dummies. Reference levels: no phone, DSL, add-on 'No'. 'No internet service' add-on levels
    are collinear with InternetService_No and therefore not separate columns."""
    s = lambda c, v: (X[c].astype(str) == v).astype(float)  # noqa: E731
    cols = {"PhoneService_Yes": s("PhoneService", "Yes"), "MultipleLines_Yes": s("MultipleLines", "Yes"),
            "InternetService_Fiber optic": s("InternetService", "Fiber optic"),
            "InternetService_No": s("InternetService", "No")}
    cols.update({f"{a}_Yes": s(a, "Yes") for a in C.ADDONS})
    return pd.DataFrame(cols, index=X.index)


@lru_cache(maxsize=1)
def price_model() -> dict:
    """Linear list-price model of MonthlyCharges on the service dummies (train+val). Returns the add-on 'Yes' prices
    (relative to 'No') used to recompute MonthlyCharges, plus cross-validated fit statistics."""
    X = train_frame()
    D = price_design(X)
    y = X["MonthlyCharges"].to_numpy()
    lr = LinearRegression().fit(D, y)
    resid = y - cross_val_predict(LinearRegression(), D, y, cv=5)
    coef = dict(zip(D.columns, lr.coef_))
    return {"addon_price": {a: float(coef[f"{a}_Yes"]) for a in C.ADDONS},
            "cv_r2": float(1 - resid.var() / y.var()), "cv_mae": float(np.abs(resid).mean()),
            "cv_abs_resid_p95": float(np.quantile(np.abs(resid), 0.95)),
            "mc_range": (float(X.MonthlyCharges.min()), float(X.MonthlyCharges.max()))}


def price_delta(rows: pd.DataFrame, x0: pd.Series) -> np.ndarray:
    """List-price change of each row relative to the original customer x0 (add-on changes only; other services
    are immutable)."""
    p = price_model()["addon_price"]
    d = np.zeros(len(rows))
    for a in C.ADDONS:
        d += p[a] * ((rows[a].astype(str).to_numpy() == "Yes").astype(float) - float(str(x0[a]) == "Yes"))
    return d


def rebuild(rows: pd.DataFrame, x0: pd.Series, cd_rule: str, price_offset: float = 0.0) -> pd.DataFrame:
    """Recompute the derived features of candidate rows from the original customer x0.
    MonthlyCharges = x0.MonthlyCharges + list-price delta (+ price_offset, used only for price-error robustness).
    ChargesDeviation: 'fixed' keeps x0's value; 'recompute' keeps TotalCharges and re-derives the deviation."""
    out = rows.copy()
    mc = float(x0["MonthlyCharges"]) + price_delta(rows, x0) + price_offset
    out["MonthlyCharges"] = mc
    if cd_rule == "fixed":
        out["ChargesDeviation"] = float(x0["ChargesDeviation"])
    elif cd_rule == "recompute":
        total = float(x0["ChargesDeviation"]) + float(x0["tenure"]) * float(x0["MonthlyCharges"])
        out["ChargesDeviation"] = total - out["tenure"].astype(float).to_numpy() * mc
    else:
        raise ValueError(cd_rule)
    return out


# --------------------------------------------------------------------------- per-customer allowed transitions
def allowed_values(x0: pd.Series, config: str) -> dict[str, list[str]]:
    """For every feature DiCE may vary for this customer: the list of allowed values (always including the current
    one). Features with a single allowed value are omitted (nothing to vary)."""
    mut = C.CONFIGS[config]["mutable"]
    out = {}
    if "Contract" in mut:
        out["Contract"] = C.CONTRACT_ORDER[C.CONTRACT_ORDER.index(x0["Contract"]):]
    if "PaymentMethod" in mut:
        out["PaymentMethod"] = [x0["PaymentMethod"]] + C.AUTOMATIC if x0["PaymentMethod"] in C.CHEQUE \
            else [x0["PaymentMethod"]]
    for a in C.ADDONS:
        if a in mut:
            out[a] = ["No", "Yes"] if (x0["InternetService"] != "No" and x0[a] == "No") else [x0[a]]
    return {f: v for f, v in out.items() if len(v) > 1}


# --------------------------------------------------------------------------- independent feasibility check
def check(cf: pd.Series, x0: pd.Series, config: str) -> dict[str, bool]:
    """Every approved rule, evaluated on a (rebuilt) counterfactual row. Independent of how the row was generated."""
    cd_rule = C.CONFIGS[config]["cd_rule"]
    mut = set(C.CONFIGS[config]["mutable"])
    lv = levels()
    r = {}
    r["immutable_unchanged"] = all(str(cf[f]) == str(x0[f]) if f not in C.CONTINUOUS else float(cf[f]) == float(x0[f])
                                   for f in C.IMMUTABLE)
    r["non_mutable_unchanged"] = all(str(cf[f]) == str(x0[f]) for f in categorical_names()
                                     if f not in mut and f not in C.IMMUTABLE)
    r["known_levels"] = all(str(cf[f]) in lv[f] for f in categorical_names())
    r["contract_upgrade_only"] = C.CONTRACT_ORDER.index(cf["Contract"]) >= C.CONTRACT_ORDER.index(x0["Contract"])
    r["payment_cheque_to_auto_only"] = (cf["PaymentMethod"] == x0["PaymentMethod"]) or \
        (x0["PaymentMethod"] in C.CHEQUE and cf["PaymentMethod"] in C.AUTOMATIC)
    r["addons_no_to_yes_only"] = all(cf[a] == x0[a] or (x0[a] == "No" and cf[a] == "Yes") for a in C.ADDONS)
    r["addons_internet_eligible"] = all((cf[a] == "No internet service") == (cf["InternetService"] == "No")
                                        for a in C.ADDONS)
    r["phone_consistent"] = (cf["MultipleLines"] == "No phone service") == (cf["PhoneService"] == "No")
    expect = rebuild(pd.DataFrame([cf]), x0, cd_rule).iloc[0]
    r["monthly_charges_derived"] = bool(np.isclose(float(cf["MonthlyCharges"]), float(expect["MonthlyCharges"]),
                                                   rtol=0, atol=1e-9))
    r["charges_deviation_rule"] = bool(np.isclose(float(cf["ChargesDeviation"]), float(expect["ChargesDeviation"]),
                                                  rtol=0, atol=1e-6))
    return r


def changed_features(cf: pd.Series, x0: pd.Series) -> list[str]:
    """Actionable (non-derived) features that differ from the original."""
    return [f for f in categorical_names() if str(cf[f]) != str(x0[f])]
