"""Supplementary stricter-support sensitivity analysis (approved 2026-11-16).

This is a SUPPLEMENTARY analysis. It does not change the primary analysis: the five approved realistic-candidate
criteria, the primary support rule (>= 10 training customers with the same Contract and tenure within +/-3 months),
and every stored classification and percentage stay exactly as they are. Nothing is regenerated: this module reads
only the saved full-run outputs (counterfactuals.csv, enumeration files, design.json) and writes to a separate
folder, outputs/cf/telco/full/support_sensitivity/.

Strict (profile) support: exact-match count
-------------------------------------------
Reference population: the train+validation raw features (features.train_frame(), n = 5,634), which is the data the
frozen models were fitted on and the same population used by the primary support rule. Test data are never used.

For a profile x (an original customer, a DiCE counterfactual or an enumerated scenario), the strict support is the
number of reference customers r with
    r.Contract        == x.Contract          (exact category match; the value AFTER the counterfactual change)
    r.InternetService == x.InternetService   (exact category match; immutable, so equal to the original's)
    r.PaymentMethod   == x.PaymentMethod     (exact category match; the value AFTER the change)
    |r.tenure - x.tenure| <= 6               (tenure is NOT binned: a symmetric window of +/-6 months, inclusive,
                                              on the integer tenure in months; tenure is immutable)
The approved request lists tenure, internet service and payment method. Contract is also matched because the
supplementary definition reported in telco_counterfactual_report.md (section 6) includes it, and because without it
the measure could not register the Contract change that most counterfactuals make. For transparency the same count
WITHOUT the Contract match is reported alongside (`strict_support_no_contract`).

A profile passes strict support if the count is >= 10 (the same threshold as the primary rule).

Sensitivity realistic candidate = primary realistic candidate (all five approved criteria) AND strict support >= 10.
Because the primary support criterion passes for every counterfactual in this run, this is identical to replacing
the primary support criterion with the strict one; both versions are computed and checked to agree.

Interpretation: this is an exact-match count of similar training customers. It is not a nearest-neighbour or
local-density measure (those are knn_dist / knn_ratio, Gower 5-NN, reported alongside for contrast). A count of
zero means only that no training customer has exactly this combination within the tenure window; it does not show
that the counterfactual is invalid or incorrect. It indicates that the frozen model's score there is supported by
little or no directly comparable training data.

Usage: python -m src.cf_telco.support_sensitivity
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.cf_telco import config as C
from src.cf_telco import features as F

RUN = C.OUT / "full"
OUT = RUN / "support_sensitivity"
STRICT_KEYS = ("Contract", "InternetService", "PaymentMethod")
STRICT_TENURE_WINDOW = C.PROFILE_TENURE_WINDOW      # 6 months, inclusive
STRICT_MIN = C.MIN_SUPPORT                          # 10, same threshold as the primary rule
BANDS = [-1, 6, 12, 24, 72]
BAND_LABELS = ["0-6", "7-12", "13-24", "25-72"]


# --------------------------------------------------------------------------- core count
def strict_counts(profiles: pd.DataFrame, ref: pd.DataFrame | None = None,
                  keys=STRICT_KEYS, window: int = STRICT_TENURE_WINDOW) -> np.ndarray:
    """Exact-match count, per profile row, of reference customers with equal `keys` and |tenure diff| <= window.
    Vectorised: per key combination, a sorted tenure array and two binary searches."""
    ref = F.train_frame() if ref is None else ref
    keys = list(keys)
    rk = [tuple(v) for v in ref[keys].astype(str).to_numpy()] if keys else [()] * len(ref)
    rt = ref.tenure.to_numpy(dtype=float)
    groups: dict[tuple, list] = {}
    for k, ti in zip(rk, rt):
        groups.setdefault(k, []).append(ti)
    groups = {k: np.sort(np.asarray(v)) for k, v in groups.items()}
    out = np.zeros(len(profiles), dtype=int)
    t = profiles.tenure.to_numpy(dtype=float)
    combos = [tuple(v) for v in profiles[keys].astype(str).to_numpy()] if keys else [()] * len(profiles)
    for i, (k, ti) in enumerate(zip(combos, t)):
        arr = groups.get(k)
        if arr is None:
            continue
        out[i] = np.searchsorted(arr, ti + window, side="right") - np.searchsorted(arr, ti - window, side="left")
    return out


def parse_changes(text) -> dict[str, str]:
    """'TechSupport=Yes; Contract=Two year' -> {'TechSupport': 'Yes', 'Contract': 'Two year'}."""
    if not isinstance(text, str) or not text.strip():
        return {}
    return dict(p.split("=", 1) for p in text.split("; "))


def originals(rows) -> pd.DataFrame:
    from src.cf_telco.generate import query_frame
    return pd.DataFrame([query_frame(int(r)) for r in rows], index=list(rows))


def profiles_from_changes(rows, change_texts, X0: pd.DataFrame) -> pd.DataFrame:
    """Contract / InternetService / PaymentMethod / tenure of each changed profile (original values where unchanged)."""
    recs = []
    for r, txt in zip(rows, change_texts):
        ch = parse_changes(txt)
        x0 = X0.loc[r]
        recs.append({"tenure": float(x0.tenure), "InternetService": x0.InternetService,
                     "Contract": ch.get("Contract", x0.Contract),
                     "PaymentMethod": ch.get("PaymentMethod", x0.PaymentMethod)})
    return pd.DataFrame(recs)


def band(t):
    return pd.cut(t, BANDS, labels=BAND_LABELS)


# --------------------------------------------------------------------------- per counterfactual
def cf_table(Cf: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per distinct valid feasible DiCE counterfactual (the denominator of the primary criteria table)."""
    Cf = pd.read_csv(RUN / "counterfactuals.csv") if Cf is None else Cf
    v = Cf[Cf.valid & Cf.feasible].reset_index(drop=True)
    X0 = originals(sorted(v.row.unique()))
    P = profiles_from_changes(v.row, v.new_values, X0)
    t = v[["model", "config", "method", "seed", "row", "cf_idx", "changed", "contract_changed", "payment_changed",
           "support_contract_tenure", "support_contract_tenure_orig", "support_profile", "knn_ratio",
           "crit_valid", "crit_feasible", "crit_in_train_range", "crit_support", "crit_minimal",
           "realistic_candidate"]].copy()
    t["tenure"] = P.tenure.to_numpy()
    t["tenure_band"] = band(t.tenure)
    t["Contract_cf"] = P.Contract.to_numpy()
    t["PaymentMethod_cf"] = P.PaymentMethod.to_numpy()
    t["InternetService"] = P.InternetService.to_numpy()
    t["strict_support"] = strict_counts(P)
    t["strict_support_no_contract"] = strict_counts(P, keys=("InternetService", "PaymentMethod"))
    O = originals_strict(X0)
    t["strict_support_orig"] = t.row.map(O)
    t["crit_strict_support"] = t.strict_support >= STRICT_MIN
    t["realistic_strict"] = t.realistic_candidate & t.crit_strict_support
    t["realistic_strict_replace"] = (t.crit_valid & t.crit_feasible & t.crit_in_train_range & t.crit_minimal
                                     & t.crit_strict_support)
    return t


def originals_strict(X0: pd.DataFrame) -> pd.Series:
    return pd.Series(strict_counts(X0.reset_index(drop=True)), index=X0.index)


# --------------------------------------------------------------------------- summaries
def _summ(g: pd.DataFrame) -> dict:
    n = len(g)
    s = g.strict_support
    return {"cfs": n, "customers": g.row.nunique(),
            "strict_support_min": int(s.min()), "strict_support_q25": float(s.quantile(.25)),
            "strict_support_median": float(s.median()), "strict_support_q75": float(s.quantile(.75)),
            "strict_support_max": int(s.max()),
            "n_zero_matches": int((s == 0).sum()), "pct_zero_matches": (s == 0).mean(),
            "n_lt10_matches": int((s < STRICT_MIN).sum()), "pct_lt10_matches": (s < STRICT_MIN).mean(),
            "strict_support_pass_rate": g.crit_strict_support.mean(),
            "primary_support_median": float(g.support_contract_tenure.median()),
            "primary_support_pass_rate": g.crit_support.mean(),
            "realistic_rate_primary": g.realistic_candidate.mean(),
            "realistic_rate_strict": g.realistic_strict.mean(),
            "realistic_rate_change_pp": 100 * (g.realistic_strict.mean() - g.realistic_candidate.mean()),
            "strict_support_no_contract_median": float(g.strict_support_no_contract.median()),
            "knn_ratio_median": float(g.knn_ratio.median())}


def summary_by_model(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, cfg), g in T.groupby(["model", "config"]):
        rows.append({"model": m, "config": cfg, "method": "all", **_summ(g)})
        for meth, gm in g.groupby("method"):
            rows.append({"model": m, "config": cfg, "method": meth, **_summ(gm)})
    return pd.DataFrame(rows)


def summary_by_tenure(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cfg, m, cc, b), g in T.groupby(["config", "model", "contract_changed", "tenure_band"], observed=True):
        rows.append({"config": cfg, "model": m, "contract_changed": bool(cc), "tenure_band": b, **_summ(g)})
    return pd.DataFrame(rows)


def originals_table(T: pd.DataFrame) -> pd.DataFrame:
    """Strict support of the 100 original customers (reference point)."""
    from src.cf_telco import design as D
    rows = D.design()["sample_test_rows"]
    X0 = originals(rows)
    s = originals_strict(X0)
    return pd.DataFrame({"row": list(rows), "tenure": X0.tenure.to_numpy(), "Contract": X0.Contract.to_numpy(),
                         "InternetService": X0.InternetService.to_numpy(),
                         "PaymentMethod": X0.PaymentMethod.to_numpy(), "strict_support_orig": s.to_numpy()})


def customer_level(O: pd.DataFrame | None = None, S: pd.DataFrame | None = None) -> pd.DataFrame:
    """From the exact enumeration: does each customer x config x model have at least one scenario that is a primary
    realistic candidate, and at least one that is also strict-support realistic?"""
    O = pd.read_csv(RUN / "enumeration_summary.csv") if O is None else O
    S = pd.read_parquet(RUN / "enumeration_scenarios.parquet") if S is None else S
    S = S[S.realistic].reset_index(drop=True)
    X0 = originals(sorted(S.row.unique()))
    P = profiles_from_changes(S.row, S.key, X0)
    S = S.assign(strict_support=strict_counts(P))
    S["realistic_strict"] = S.strict_support >= STRICT_MIN
    agg = S.groupby(["row", "config", "model"]).agg(n_realistic_primary=("realistic", "sum"),
                                                     n_realistic_strict=("realistic_strict", "sum"),
                                                     best_strict_support=("strict_support", "max")).reset_index()
    base = O[["row", "config", "model", "solution_exists"]]
    d = base.merge(agg, on=["row", "config", "model"], how="left").fillna(
        {"n_realistic_primary": 0, "n_realistic_strict": 0})
    d["has_realistic_primary"] = d.n_realistic_primary > 0
    d["has_realistic_strict"] = d.n_realistic_strict > 0
    return d


def customer_summary(d: pd.DataFrame) -> pd.DataFrame:
    from src.cf_telco.summarise import boot_share
    rows = []
    for (m, cfg), g in d.groupby(["model", "config"]):
        lo, hi = boot_share(g.has_realistic_strict.astype(float))
        rows.append({"model": m, "config": cfg, "customers": len(g),
                     "share_valid_scenario": g.solution_exists.mean(),
                     "share_realistic_primary": g.has_realistic_primary.mean(),
                     "share_realistic_strict": g.has_realistic_strict.mean(),
                     "share_realistic_strict_lo": lo, "share_realistic_strict_hi": hi,
                     "n_lose_realistic_under_strict": int((g.has_realistic_primary & ~g.has_realistic_strict).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figure
def fig_strict(Sm: pd.DataFrame):
    import matplotlib.pyplot as plt
    from src.utils import plotting as PL
    from src.xai_telco import core
    PL.apply_style()
    s = Sm[Sm.method == "all"]
    cfgs = ["C1", "C2", "S1"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), sharey=True)
    w = 0.26
    for ax, cfg in zip(axes, cfgs):
        for k, m in enumerate(C.MODELS):
            g = s[(s.model == m) & (s.config == cfg)]
            vals = [float(g.primary_support_pass_rate.iloc[0]), float(g.strict_support_pass_rate.iloc[0]),
                    float(g.realistic_rate_primary.iloc[0]), float(g.realistic_rate_strict.iloc[0])]
            xs = np.arange(4) + (k - 1) * w
            bars = ax.bar(xs, vals, w - 0.03, color=PL.CATEGORICAL[k], label=core.LABEL[m],
                          edgecolor=PL.SURFACE, linewidth=1.5)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{100 * v:.0f}", ha="center", va="bottom",
                        fontsize=6.8)   # axis is in %, so labels omit the sign to avoid collisions
        ax.set_xticks(range(4), ["Primary\nsupport", "Strict\nsupport", "Realistic\n(primary)",
                                 "Realistic\n(strict)"], fontsize=8)
        ax.axvline(1.5, color=PL.MUTED, lw=0.8, ls=":")
        ax.set_title(cfg, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="x", visible=False)
    axes[0].set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    axes[0].set_ylabel("Share of valid DiCE counterfactuals")
    axes[2].legend(loc="upper right", fontsize=7.5)
    fig.suptitle("Supplementary sensitivity: stricter exact-match support (Contract + internet + payment, "
                 "tenure ±6)", x=0.01, y=1.02, ha="left", fontsize=10.5, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, C.FIG / "support_sensitivity.png")


# --------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T = cf_table()
    # integrity: the recomputed count must equal the support_profile column stored by the primary run
    assert (T.strict_support == T.support_profile).all(), "strict support disagrees with stored support_profile"
    assert (T.realistic_strict == T.realistic_strict_replace).all() or not T.crit_support.all()
    Sm = summary_by_model(T)
    Tb = summary_by_tenure(T)
    Og = originals_table(T)
    d = customer_level()
    Cs = customer_summary(d)
    T.to_csv(OUT / "cf_strict_support.csv", index=False)
    Sm.to_csv(OUT / "strict_support_by_model.csv", index=False)
    Tb.to_csv(OUT / "strict_support_by_tenure.csv", index=False)
    Og.to_csv(OUT / "strict_support_originals.csv", index=False)
    d.to_csv(OUT / "customer_level_strict.csv", index=False)
    Cs.to_csv(OUT / "customer_level_strict_summary.csv", index=False)
    meta = {"definition": "exact match on Contract, InternetService, PaymentMethod; |tenure diff| <= "
                          f"{STRICT_TENURE_WINDOW} months (inclusive, not binned); reference = train+val "
                          f"(n={len(F.train_frame())}); pass if >= {STRICT_MIN}",
            "sensitivity_realistic": "primary realistic candidate AND strict support >= 10",
            "replace_equals_add": bool((T.realistic_strict == T.realistic_strict_replace).all()),
            "recomputed_equals_stored_support_profile": True, "cfs": len(T)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    f = fig_strict(Sm)
    print(json.dumps(meta, indent=2))
    print("figure:", f)


if __name__ == "__main__":
    main()
