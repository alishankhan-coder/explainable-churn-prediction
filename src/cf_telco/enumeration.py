"""Exact enumeration of the approved action space (approved 2026-11-15, P5.1-P5.3).

For a customer and configuration, the action space is the Cartesian product of the per-customer allowed values
(features.allowed_values): at most 3 contracts x 3 payment options x 2^6 add-on combinations = 576 scenarios.
Every scenario is rebuilt with the price-consistency layer and scored by the ORIGINAL frozen pipelines.

Minimality (approved definition): a valid scenario is minimal iff reverting any ONE of its changes to the original
value (derived features recalculated) makes it fail the frozen threshold. Because the action space is a product set,
every one-change reversion is itself a scenario in the space, so minimality is a table lookup here; evaluate.py also
computes it directly for DiCE output, and the tests check that both agree.

A finding of "no valid scenario" holds ONLY for the approved action space, not for unrestricted feature space.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.cf_telco import config as C
from src.cf_telco import features as F
from src.cf_telco import models as M

NO_SOLUTION = "No valid counterfactual exists within the approved action space."
NO_SOLUTION_STATUS = "no_valid_cf_in_action_space"


def scenario_key(changes: dict[str, str]) -> str:
    """Canonical text of a set of changes, in model feature order (same format as evaluate.new_values)."""
    return "; ".join(f"{f}={changes[f]}" for f in F.categorical_names() if f in changes)


def space(x0: pd.Series, config: str) -> pd.DataFrame:
    """All scenarios of the approved action space (including the unchanged original), rebuilt."""
    allowed = F.allowed_values(x0, config)
    keys = sorted(allowed, key=F.categorical_names().index)
    rows, meta = [], []
    for combo in itertools.product(*[allowed[k] for k in keys]):
        c = x0.copy()
        ch = {}
        for k, v in zip(keys, combo):
            c[k] = v
            if v != x0[k]:
                ch[k] = v
        rows.append(c)
        meta.append({"key": scenario_key(ch), "changed": "|".join(f for f in F.categorical_names() if f in ch),
                     "n_changed": len(ch), "changes": ch})
    S = F.rebuild(pd.DataFrame(rows).reset_index(drop=True), x0, C.CONFIGS[config]["cd_rule"])
    return pd.concat([S, pd.DataFrame(meta)], axis=1)


def score_space(S: pd.DataFrame, x0: pd.Series, model: str) -> pd.DataFrame:
    f = M.load(model)
    out = S[["key", "changed", "n_changed", "MonthlyCharges", "ChargesDeviation"]].copy()
    out["p"] = f.p_dec(S[F.feature_names()])
    out["valid"] = (out.p < f.threshold) & (out.n_changed > 0)
    valid_keys = set(out.key[out.valid])
    mins = []
    for ch, v in zip(S.changes, out.valid):
        if not v:
            mins.append(False)
            continue
        mins.append(all(scenario_key({k: w for k, w in ch.items() if k != drop}) not in valid_keys for drop in ch))
    out["minimal"] = mins
    lo, hi = F.price_model()["mc_range"]
    clo, chi = cd_range()
    out["in_train_range"] = out.MonthlyCharges.between(lo, hi) & out.ChargesDeviation.between(clo, chi)
    return out


def cd_range() -> tuple[float, float]:
    X = F.train_frame()
    return float(X.ChargesDeviation.min()), float(X.ChargesDeviation.max())


def oracle(row: int, config: str, x0: pd.Series | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Scenario-level table for all three models and one summary record per model."""
    from src.cf_telco import evaluate as E
    from src.cf_telco.generate import query_frame
    x0 = query_frame(row) if x0 is None else x0
    S = space(x0, config)
    support = np.array([E.support_contract_tenure(S.iloc[i]) for i in range(len(S))])
    gow = E.gower(S[F.feature_names()], x0)
    tables, summ = [], []
    for m in C.MODELS:
        T = score_space(S, x0, m)
        T["support_contract_tenure"] = support
        T["gower_to_orig"] = gow
        T["realistic"] = T.valid & T.in_train_range & (T.support_contract_tenure >= C.MIN_SUPPORT) & T.minimal
        T.insert(0, "model", m)
        T.insert(0, "config", config)
        T.insert(0, "row", row)
        tables.append(T)
        v = T[T.valid]
        summ.append({"row": row, "config": config, "model": m, "n_space": int(len(T) - 1),   # excl. the original
                     "n_valid": int(len(v)), "n_minimal": int(v.minimal.sum()), "n_realistic": int(v.realistic.sum()),
                     "min_changes": int(v.n_changed.min()) if len(v) else np.nan,
                     "best_p": float(T.p.min()), "p_orig": float(T.p[T.n_changed == 0].iloc[0]),
                     "min_gower_valid": float(v.gower_to_orig.min()) if len(v) else np.nan,
                     "valid_only_with_contract": bool(len(v) and v.changed.str.contains("Contract").all()),
                     "solution_exists": bool(len(v)), "message": None if len(v) else NO_SOLUTION})
    return pd.concat(tables, ignore_index=True), summ
