"""Exact enumeration of the approved action space for EVERY eligible user (the oracle and the baseline for DiCE).

For a user and configuration the space is every feasible (auto-renew, payment method, amount paid) set-up
(features.scenarios): at most 2 x 24 x (1 + observed discounts) combinations, filtered by the support rules. Each
scenario is rebuilt (derived features recomputed) and scored by the three frozen models.

Minimality: a valid scenario is minimal iff no OTHER valid scenario changes a strict subset of its action features to
the same values. (Reverting one action can produce an unsupported set-up, e.g. auto-renew off with an auto-renew-only
method; such reversions are not in the space, so the subset definition is used and stated.)

Robustness per scenario (all on the frozen models):
  valid_all_three      valid under all three primary models;
  valid_n_methods_alt  valid under every admissible n_payment_methods value (derived-rule uncertainty);
  valid_timing_shift   valid when the timing features are shifted by -3 and +3 days (prediction date perturbation);
  margin_ge_robust     p <= t - 0.05.

A finding of "no valid scenario" holds ONLY for the approved action space, never for unrestricted feature space.
The forbidden-method diagnostic (allow_forbidden=True) is reported separately and labelled; it is never a proposal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cf_kkbox import config as C
from src.cf_kkbox import features as F
from src.cf_kkbox import models as M
from src.xai_kkbox import core

NO_SOLUTION = "No valid counterfactual exists within the approved action space."


def timing_shift(Z: np.ndarray, s: int) -> np.ndarray:
    """Move the prediction date by s days: elapsed-time features +s, time-to-expiry -s (kept in its valid range)."""
    Z = np.array(Z, dtype=float, copy=True)
    for f, hi in (("days_since_last_txn", 364), ("days_since_first_txn_365", 364), ("days_since_last_listen", 179)):
        j = F.IX[f]
        Z[:, j] = np.where(np.isnan(Z[:, j]), np.nan, np.clip(Z[:, j] + s, 0, hi))
    j = F.IX["days_to_expiry"]
    Z[:, j] = np.clip(Z[:, j] - s, 1, 31)
    return Z


def key_of(ar, m, amt, z0) -> str:
    ch = {f: v for f, v in zip(F.ACTIONABLE, (ar, m, amt)) if float(v) != float(z0[F.IX[f]])}
    return "; ".join(f"{f}={M.fmt(v)}" for f, v in ch.items())


def score_user(row: int, z0: np.ndarray, config: str, allow_forbidden: bool = False) -> pd.DataFrame:
    S = F.scenarios(z0, config, allow_forbidden=allow_forbidden)
    Z = F.rebuild_many(z0, S)
    out = S.copy()
    out.insert(0, "config", config)
    out.insert(0, "feb_row", row)
    out["key"] = [key_of(r.ar, r.m, r.amt, z0) for r in S.itertuples()]
    out["groups"] = ["|".join(F.changed_groups(z, z0)) for z in Z]
    out["n_groups"] = [len(F.changed_groups(z, z0)) for z in Z]
    out["proposes_forbidden"] = (S.m == C.FORBIDDEN_METHOD) & (S.m != float(z0[F.IX["last_payment_method"]]))
    # alternatives for the n_payment_methods rule (one row per scenario x alternative)
    alt_rows, alt_idx = [], []
    for i, r in enumerate(S.itertuples()):
        for n in F.n_methods_options(z0, r.m)[1:]:
            alt_rows.append(F.rebuild(z0, r.ar, r.m, r.amt, n_methods=n))
            alt_idx.append(i)
    A = np.vstack(alt_rows) if alt_rows else np.empty((0, Z.shape[1]))
    shifts = {s: timing_shift(Z, s) for s in C.DATE_SHIFTS}
    for m in C.MODELS:
        t = M.load(m).threshold
        p = M.p_rows(m, Z)
        out[f"p__{m}"] = p
        out[f"valid__{m}"] = (p < t) & (out.n_groups > 0)
        ok_alt = np.ones(len(S), dtype=bool)
        if len(A):
            pa = M.p_rows(m, A)
            for i, v in zip(alt_idx, pa < t):
                ok_alt[i] &= v
        out[f"valid_n_methods_alt__{m}"] = out[f"valid__{m}"] & ok_alt
        ok_s = np.ones(len(S), dtype=bool)
        for s, Zs in shifts.items():
            ok_s &= M.p_rows(m, Zs) < t
        out[f"valid_timing_shift__{m}"] = out[f"valid__{m}"] & ok_s
        out[f"margin_ge_robust__{m}"] = out[f"valid__{m}"] & (p <= t - C.MARGIN_ROBUST)
    out["valid_all_three"] = np.logical_and.reduce([out[f"valid__{m}"] for m in C.MODELS])
    for m in C.MODELS:
        v = out[f"valid__{m}"].to_numpy()
        chg = [{f: x for f, x in zip(F.ACTIONABLE, (r.ar, r.m, r.amt)) if float(x) != float(z0[F.IX[f]])}
               for r in S.itertuples()]
        valid_sets = [set(c.items()) for c, vv in zip(chg, v) if vv]
        out[f"minimal__{m}"] = [bool(vv) and not any(o < set(c.items()) for o in valid_sets) for c, vv in zip(chg, v)]
    return out


def summarise_user(T: pd.DataFrame, z0: np.ndarray) -> list[dict]:
    recs = []
    base = T[T.n_groups == 0].iloc[0]
    for m in C.MODELS:
        v = T[T[f"valid__{m}"]]
        recs.append({
            "feb_row": int(base.feb_row), "config": base.config, "model": m,
            "cancelled": F.is_canceller(z0), "n_space": int(len(T) - 1), "n_valid": int(len(v)),
            "n_minimal": int(T[f"minimal__{m}"].sum()), "p_orig": float(base[f"p__{m}"]),
            "best_p": float(T[f"p__{m}"].min()), "solution_exists": bool(len(v)),
            "min_groups": int(v.n_groups.min()) if len(v) else np.nan,
            "valid_renewal_only": bool((v.groups == "renewal").any() | (v.groups == "renewal|payment").any()),
            "valid_payment_only": bool((v.groups == "payment").any()),
            "valid_needs_price": bool(len(v) and v.groups.str.contains("price").all()),
            "valid_all_three": bool(v.valid_all_three.any()),
            "valid_n_methods_alt": bool(v[f"valid_n_methods_alt__{m}"].any()),
            "valid_timing_shift": bool(v[f"valid_timing_shift__{m}"].any()),
            "margin_ge_robust": bool(v[f"margin_ge_robust__{m}"].any()),
            "robust_all": bool((v.valid_all_three & v[f"valid_n_methods_alt__{m}"] & v[f"valid_timing_shift__{m}"]
                                & v[f"margin_ge_robust__{m}"]).any()),
            "message": None if len(v) else NO_SOLUTION})
    return recs


def run_all(log=print):
    from src.cf_kkbox import design as D
    des = D.design()
    Zf = core.datasets()["Z_feb"]
    rows = des["eligible_feb_rows"]
    out_dir = C.OUT / "enumeration"
    out_dir.mkdir(parents=True, exist_ok=True)
    for diag in (False, True):
        tag = "diagnostic_method41_allowed" if diag else "approved"
        if (out_dir / f"summary_{tag}.csv").exists():
            log(f"enumeration {tag}: exists, skipped")
            continue
        tabs, summ = [], []
        for config in C.CONFIGS:
            for k, r in enumerate(rows):
                T = score_user(r, Zf[r], config, allow_forbidden=diag)
                summ += summarise_user(T, Zf[r])
                if not diag:
                    tabs.append(T)
            log(f"enumeration {tag} {config}: {len(rows)} users")
        pd.DataFrame(summ).to_csv(out_dir / f"summary_{tag}.csv", index=False)
        if tabs:
            pd.concat(tabs, ignore_index=True).to_parquet(out_dir / "scenarios_approved.parquet", index=False)
