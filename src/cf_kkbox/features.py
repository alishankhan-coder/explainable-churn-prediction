"""Feature classification, supported set-ups, the per-user action space, exact recomputation of derived features and an
independent feasibility checker.

Rows are 49-float vectors in the XAI phase's common matrix (src.xai_kkbox.core.NAMES order; last_payment_method as its
integer code; NaN = missing), which the frozen models score through core.FrozenModel.p.

Derived-feature identities (verified exactly on all 414,095 development rows; tests repeat the check):
  total_amount_paid = mean_amount_paid * renewal_count_365          (non-cancel transactions, 365-day window)
  mean_discount     = mean_list_price - mean_amount_paid
  paid_per_plan_day = total_amount_paid / subscription_days_total
  last_discount     = last_list_price - last_amount_paid
  share_free_txn * renewal_count_365 and auto_renew_share * txn_count_365 are integers
so a change to the current (last, non-cancel) transaction propagates exactly into every aggregate that contains it.
The one exception is n_payment_methods (distinct methods over all transactions): whether the old method was used
earlier and the new one never was is not recorded, so it is recomputed by a stated primary rule and the alternatives are
used as a robustness check.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.cf_kkbox import config as C
from src.xai_kkbox import core

NAMES = core.NAMES
IX = {f: i for i, f in enumerate(NAMES)}

LISTENING = ["active_days_30", "total_secs_30", "num_unq_30", "num_songs_30", "active_days_90", "total_secs_90",
             "num_unq_90", "num_songs_90", "active_days_180", "total_secs_180", "num_unq_180", "num_songs_180",
             "completion_ratio_90", "skip_ratio_90", "secs_per_active_day_30", "listening_trend",
             "days_since_last_listen", "active_months_180", "has_logs_180"]
TIMING = ["days_since_last_txn", "days_since_first_txn_365", "days_to_expiry", "prior_lapses", "mean_renewal_gap"]
COUNTS = ["txn_count_365", "txn_count_180", "txn_count_90", "renewal_count_365", "cancel_count_365", "cancel_count_180"]
PLAN_HISTORY = ["mean_plan_days", "mean_list_price", "subscription_days_total", "n_distinct_plans"]
EXCLUDED = ["last_plan_days", "last_list_price"]
ACTIONABLE = C.ACTION_FEATURES
DERIVED = {"renewal": ["auto_renew_share"], "payment": ["n_payment_methods"],
           "price": ["last_discount", "mean_amount_paid", "std_amount_paid", "total_amount_paid", "mean_discount",
                     "share_free_txn", "paid_per_plan_day"]}
DERIVED_ALL = [f for v in DERIVED.values() for f in v]
IMMUTABLE = TIMING + COUNTS + ["last_txn_is_cancel"] + LISTENING + PLAN_HISTORY + EXCLUDED

ROLE_REASON = {
    **{f: ("immutable_history", "historical timing of past transactions (approval constraint 1)") for f in TIMING},
    **{f: ("immutable_history", "count of past transactions; history cannot be edited") for f in COUNTS},
    "last_txn_is_cancel": ("immutable_history", "previous cancellation status (approval constraint 2)"),
    **{f: ("immutable_history", "historical listening activity (approval constraint 5)") for f in LISTENING},
    **{f: ("immutable_history", "aggregate of past plans; unaffected because plan length and list price are not "
                                "changed") for f in PLAN_HISTORY},
    "last_plan_days": ("excluded", "a plan-length change would move the expiry date, contradicting the immutable "
                                   "days_to_expiry; auto-renew occurs only on 30-day plans in the data"),
    "last_list_price": ("excluded", "catalogue price of the plan; changing it is a plan change (see last_plan_days); "
                                    "discounts are modelled through the amount paid instead"),
    "last_is_auto_renew": ("actionable", "customer can enable auto-renew (0 -> 1 only; never disabled)"),
    "last_payment_method": ("actionable", "customer can switch payment channel; only to set-ups observed in >= "
                                          f"{C.MIN_SUPPORT} development users; method {C.FORBIDDEN_METHOD} never "
                                          "proposed (approval constraint 3)"),
    "last_amount_paid": ("actionable (C2 only)", "service discount on the current period: only price points observed "
                                                 f"for the same plan in >= {C.MIN_SUPPORT} development users, below "
                                                 "the current price; not for cancellation transactions"),
    "auto_renew_share": ("derived", "recomputed exactly: share + (new - old) / txn_count_365"),
    "n_payment_methods": ("derived", "recomputed by rule: 1 if txn_count_365 = 1, else +1 when the method changes "
                                     "(primary); n-1 and n used as robustness alternatives"),
    **{f: ("derived", "recomputed exactly from the changed amount paid (non-cancel aggregates over "
                      "renewal_count_365 transactions)") for f in DERIVED["price"]},
}
assert sorted(ROLE_REASON) == sorted(NAMES) and len(IMMUTABLE) + len(ACTIONABLE) + len(DERIVED_ALL) == len(NAMES)


def classification() -> pd.DataFrame:
    rows = []
    for f in NAMES:
        role, why = ROLE_REASON[f]
        grp = next((g for g, v in DERIVED.items() if f in v), C.GROUP_OF.get(f))
        rows.append({"feature": f, "role": role, "action_group": grp, "reason": why})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- reference data
@lru_cache(maxsize=1)
def dev() -> np.ndarray:
    return core.datasets()["Z_dev"]


@lru_cache(maxsize=1)
def dev_noncancel() -> pd.DataFrame:
    Z = dev()
    D = pd.DataFrame({"m": Z[:, IX["last_payment_method"]], "ar": Z[:, IX["last_is_auto_renew"]],
                      "plan": Z[:, IX["last_plan_days"]], "lp": Z[:, IX["last_list_price"]],
                      "amt": Z[:, IX["last_amount_paid"]]})
    return D[Z[:, IX["last_txn_is_cancel"]] == 0].reset_index(drop=True)


@lru_cache(maxsize=1)
def support_tables() -> dict:
    D = dev_noncancel()
    return {"setup": D.groupby(["m", "ar", "plan", "lp"]).size().to_dict(),
            "price": D.groupby(["plan", "lp", "amt"]).size().to_dict(),
            "full": D.groupby(["m", "ar", "plan", "lp", "amt"]).size().to_dict()}


def support_setup(m, ar, plan, lp) -> int:
    return int(support_tables()["setup"].get((float(m), float(ar), float(plan), float(lp)), 0))


def support_price(plan, lp, amt) -> int:
    return int(support_tables()["price"].get((float(plan), float(lp), float(amt)), 0))


def support_full(m, ar, plan, lp, amt) -> int:
    return int(support_tables()["full"].get((float(m), float(ar), float(plan), float(lp), float(amt)), 0))


@lru_cache(maxsize=1)
def method_levels() -> list[float]:
    return sorted(float(v) for v in np.unique(dev()[:, IX["last_payment_method"]]))


# --------------------------------------------------------------------------- action space
def is_canceller(z0) -> bool:
    return bool(z0[IX["last_txn_is_cancel"]] == 1)


def scenarios(z0: np.ndarray, config: str, allow_forbidden: bool = False) -> pd.DataFrame:
    """All feasible (ar, m, amt) set-ups for this user under `config`, including the unchanged original (first row).
    allow_forbidden=True is used ONLY for the labelled diagnostic in enumeration.py; never for counterfactuals."""
    groups = C.CONFIGS[config]["groups"]
    ar0, m0, a0 = (float(z0[IX[f]]) for f in ACTIONABLE)
    plan, lp = float(z0[IX["last_plan_days"]]), float(z0[IX["last_list_price"]])
    rows = [(ar0, m0, a0)]
    if not is_canceller(z0):
        ars = [ar0] + ([1.0] if ("renewal" in groups and ar0 == 0) else [])
        ms = [m0] + ([m for m in method_levels() if m != m0] if "payment" in groups else [])
        amts = [a0]
        if "price" in groups:
            amts += sorted({a for (p_, l_, a) in support_tables()["price"] if p_ == plan and l_ == lp and a < a0
                            and support_price(plan, lp, a) >= C.MIN_SUPPORT})
        for ar in ars:
            for m in ms:
                if m == C.FORBIDDEN_METHOD and m != m0 and not allow_forbidden:
                    continue
                if (ar, m) != (ar0, m0) and support_setup(m, ar, plan, lp) < C.MIN_SUPPORT:
                    continue
                for a in amts:
                    if (ar, m, a) != (ar0, m0, a0):
                        rows.append((ar, m, a))
    return pd.DataFrame(rows, columns=["ar", "m", "amt"])


def allowed_values(z0: np.ndarray, config: str) -> dict[str, list[float]]:
    """Per action feature, the values used by any feasible scenario (for DiCE permitted_range). Joint feasibility is
    enforced in the DiCE wrapper and checked independently afterwards. Features with one value are omitted."""
    S = scenarios(z0, config)
    out = {"last_is_auto_renew": sorted(S.ar.unique()), "last_payment_method": sorted(S.m.unique()),
           "last_amount_paid": sorted(S.amt.unique())}
    return {f: [float(v) for v in vals] for f, vals in out.items() if len(vals) > 1}


# --------------------------------------------------------------------------- recomputation
def n_methods_options(z0, m_new) -> list[float]:
    """Possible n_payment_methods after replacing the last transaction's method; first entry = primary rule."""
    n0 = float(z0[IX["n_payment_methods"]])
    if float(m_new) == float(z0[IX["last_payment_method"]]):
        return [n0]
    if z0[IX["txn_count_365"]] == 1:
        return [1.0]
    return [n0 + 1, n0, max(1.0, n0 - 1)]


def rebuild(z0: np.ndarray, ar, m, amt, n_methods: float | None = None) -> np.ndarray:
    """The user's full feature vector with the current transaction set to (ar, m, amt); derived features recomputed."""
    z = np.array(z0, dtype=float, copy=True)
    ar0, m0, a0 = (float(z0[IX[f]]) for f in ACTIONABLE)
    ar, m, amt = float(ar), float(m), float(amt)
    z[IX["last_is_auto_renew"]] = ar
    z[IX["auto_renew_share"]] = z0[IX["auto_renew_share"]] + (ar - ar0) / z0[IX["txn_count_365"]]
    z[IX["last_payment_method"]] = m
    z[IX["n_payment_methods"]] = n_methods_options(z0, m)[0] if n_methods is None else float(n_methods)
    if amt != a0:
        if is_canceller(z0):
            raise ValueError("price change on a cancellation transaction")
        n = z0[IX["renewal_count_365"]]
        d = amt - a0
        tot = z0[IX["total_amount_paid"]] + d
        mean0, std0 = z0[IX["mean_amount_paid"]], z0[IX["std_amount_paid"]]
        sumsq = n * (std0 ** 2 + mean0 ** 2) - a0 ** 2 + amt ** 2
        mean = tot / n
        z[IX["last_amount_paid"]] = amt
        z[IX["last_discount"]] = z0[IX["last_list_price"]] - amt
        z[IX["total_amount_paid"]] = tot
        z[IX["mean_amount_paid"]] = mean
        z[IX["std_amount_paid"]] = np.sqrt(max(sumsq / n - mean ** 2, 0.0))
        z[IX["mean_discount"]] = z0[IX["mean_discount"]] - d / n
        z[IX["share_free_txn"]] = z0[IX["share_free_txn"]] + (float(amt == 0) - float(a0 == 0)) / n
        sd = z0[IX["subscription_days_total"]]
        z[IX["paid_per_plan_day"]] = tot / sd if sd > 0 else z0[IX["paid_per_plan_day"]]
    return z


def rebuild_many(z0, S: pd.DataFrame) -> np.ndarray:
    return np.vstack([rebuild(z0, r.ar, r.m, r.amt) for r in S.itertuples()]) if len(S) else np.empty((0, len(NAMES)))


def changed_groups(z, z0) -> list[str]:
    return [C.GROUP_OF[f] for f in ACTIONABLE if float(z[IX[f]]) != float(z0[IX[f]])]


def setup_of(z) -> tuple[float, float, float]:
    return tuple(float(z[IX[f]]) for f in ACTIONABLE)


# --------------------------------------------------------------------------- independent feasibility check
def _eq(a, b) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


def check(z: np.ndarray, z0: np.ndarray, config: str) -> dict[str, bool]:
    """Every approved rule evaluated on a counterfactual vector, independently of how it was generated."""
    ar0, m0, a0 = setup_of(z0)
    ar, m, a = setup_of(z)
    plan, lp = float(z0[IX["last_plan_days"]]), float(z0[IX["last_list_price"]])
    groups = changed_groups(z, z0)
    r = {}
    r["immutable_unchanged"] = all(_eq(float(z[IX[f]]), float(z0[IX[f]])) for f in IMMUTABLE)
    r["cancellation_no_action"] = (not is_canceller(z0)) or not groups
    r["only_config_groups"] = set(groups) <= set(C.CONFIGS[config]["groups"])
    r["auto_renew_not_disabled"] = ar >= ar0
    r["no_forbidden_method_proposed"] = (m == m0) or (m != C.FORBIDDEN_METHOD)
    r["known_method"] = m in method_levels()
    r["setup_supported"] = ((ar, m) == (ar0, m0)) or support_setup(m, ar, plan, lp) >= C.MIN_SUPPORT
    r["price_discount_observed"] = (a == a0) or (a < a0 and support_price(plan, lp, a) >= C.MIN_SUPPORT)
    try:
        expect = rebuild(z0, ar, m, a, n_methods=float(z[IX["n_payment_methods"]]))
        r["derived_consistent"] = all(np.isclose(z[IX[f]], expect[IX[f]], rtol=0, atol=1e-9, equal_nan=True)
                                      for f in DERIVED_ALL)
        r["n_methods_rule"] = float(z[IX["n_payment_methods"]]) in n_methods_options(z0, m)
    except ValueError:
        r["derived_consistent"] = r["n_methods_rule"] = False
    return r
