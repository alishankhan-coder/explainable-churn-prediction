"""Phase 5 summary tables and figures from the saved full-run outputs (no model access).

Denominators: every query (outcome tables) or every customer (enumeration tables); nothing is dropped.
Scope: all statements apply to the approved action space and to the 100-customer high-risk sample.
Usage: python -m src.cf_telco.summarise
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cf_telco import config as C
from src.cf_telco import evaluate as E
from src.utils import plotting as PL
from src.xai_telco import core

RUN = C.OUT / "full"
TAB = RUN / "tables"
LABEL = core.LABEL
MCOL = {m: PL.CATEGORICAL[i] for i, m in enumerate(C.MODELS)}
CFG_LABEL = {"C1": "C1: Contract may be upgraded", "C2": "C2: Contract fixed",
             "S1": "S1: as C1, ChargesDeviation recomputed"}


def boot_share(x, n=C.N_BOOT, seed=C.SEED):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load():
    Q = pd.read_csv(RUN / "queries.csv")
    Cf = pd.read_csv(RUN / "counterfactuals.csv")
    O = pd.read_csv(RUN / "enumeration_summary.csv")
    S = pd.read_parquet(RUN / "enumeration_scenarios.parquet")
    B = pd.read_csv(RUN / "benchmark_dice_vs_enumeration.csv")
    return Q, Cf, O, S, B


# --------------------------------------------------------------------------- tables
def outcome_rates(Q):
    t = E.outcome_table(Q)
    for o in E.OUTCOMES:
        t[f"rate_{o}"] = t[o] / t["queries"]
    return t


def feasibility(O, S):
    """Customer-level, from the exact enumeration (approved action space only)."""
    rows = []
    for (m, cfg), g in O.groupby(["model", "config"]):
        r = {"model": m, "config": cfg, "customers": len(g)}
        for col, name in [("solution_exists", "share_with_valid_scenario"),
                          ("n_realistic", "share_with_realistic_scenario")]:
            v = (g[col] > 0).astype(float) if col == "n_realistic" else g[col].astype(float)
            r[name] = v.mean()
            r[name + "_lo"], r[name + "_hi"] = boot_share(v)
        r["share_no_solution"] = 1 - r["share_with_valid_scenario"]
        r["median_valid_scenarios"] = g.n_valid.median()
        r["median_space"] = g.n_space.median()
        r["min_changes_mean"] = g.min_changes.mean()
        for k in [1, 2, 3]:
            r[f"share_min_changes_{k}"] = (g.min_changes == k).mean()
        r["share_min_changes_4plus"] = (g.min_changes >= 4).mean()
        r["share_valid_only_with_contract"] = g.valid_only_with_contract.mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    # all three models at once
    for cfg, g in O.groupby("config"):
        w = g.pivot(index="row", columns="model", values="solution_exists").all(axis=1)
        rr = g.pivot(index="row", columns="model", values="n_realistic").gt(0).all(axis=1)
        lo, hi = boot_share(w.astype(float))
        out = pd.concat([out, pd.DataFrame([{"model": "all three", "config": cfg, "customers": len(w),
                                             "share_with_valid_scenario": w.mean(),
                                             "share_with_valid_scenario_lo": lo, "share_with_valid_scenario_hi": hi,
                                             "share_with_realistic_scenario": rr.mean(),
                                             "share_no_solution": 1 - w.mean()}])], ignore_index=True)
    return out


def contract_dependence(O):
    """Customers solvable in C1 but not in C2 = no valid scenario without a Contract change."""
    c1 = O[O.config == "C1"].set_index(["row", "model"]).solution_exists
    c2 = O[O.config == "C2"].set_index(["row", "model"]).solution_exists
    d = pd.DataFrame({"C1": c1, "C2": c2}).reset_index()
    d["needs_contract"] = d.C1 & ~d.C2
    return d.groupby("model").agg(customers=("row", "size"), solvable_C1=("C1", "mean"), solvable_C2=("C2", "mean"),
                                  needs_contract=("needs_contract", "mean"),
                                  unsolvable_both=("C1", lambda s: (~s & ~d.loc[s.index, "C2"]).mean())).reset_index()


def tenure_bands(O):
    from src.cf_telco.generate import query_frame
    ten = {r: float(query_frame(int(r)).tenure) for r in O.row.unique()}
    o = O.assign(tenure=O.row.map(ten))
    o["tenure_band"] = pd.cut(o.tenure, [-1, 6, 12, 24, 72], labels=["0-6", "7-12", "13-24", "25-72"])
    return (o.groupby(["config", "model", "tenure_band"], observed=True)
            .agg(customers=("row", "size"), share_with_valid=("solution_exists", "mean"),
                 min_changes_mean=("min_changes", "mean"), best_p_mean=("best_p", "mean")).reset_index())


def cf_quality(Cf, Q):
    v = Cf[Cf.valid & Cf.feasible]
    g = v.groupby(["model", "config", "method"])
    t = g.agg(cfs=("valid", "size"), customers=("row", "nunique"),
              margin_mean=("margin", "mean"), share_margin_ge_005=("margin_ge_robust", "mean"),
              gower_mean=("gower_to_orig", "mean"), d_monthly_charges_mean=("d_monthly_charges", "mean"),
              n_changed_mean=("n_changed", "mean"), share_single_change=("n_changed", lambda s: (s == 1).mean()),
              share_contract=("contract_changed", "mean"), share_payment=("payment_changed", "mean"),
              addons_added_mean=("n_addons_added", "mean"), knn_ratio_mean=("knn_ratio", "mean"),
              knn_ratio_median=("knn_ratio", "median"), knn_ratio_p90=("knn_ratio", lambda s: s.quantile(.9)),
              support_profile_median=("support_profile", "median"),
              share_support_profile_lt10=("support_profile", lambda s: (s < C.MIN_SUPPORT).mean()),
              support_ct_median=("support_contract_tenure", "median"),
              share_valid_all_three=("valid_all_three", "mean"), share_price_robust=("valid_price_robust", "mean"),
              **{f"share_{c}": (c, "mean") for c in E.CRITERIA}, share_realistic=("realistic_candidate", "mean"))
    allrows = Cf.groupby(["model", "config", "method"]).agg(returned_unique=("valid", "size"),
                                                           validity_all_returned=("valid", "mean"),
                                                           feasibility_all_returned=("feasible", "mean"))
    div = Q[Q.outcome.isin(["success", "partial"])].groupby(["model", "config", "method"]).agg(
        diversity_gower_mean=("diversity_gower", "mean"), distinct_change_sets_mean=("n_distinct_change_sets", "mean"))
    return t.join(allrows).join(div).reset_index()


def support_detail(Cf):
    """Supplementary plausibility detail: how strongly the (approved, >= 10) Contract x tenure support binds, by
    tenure band, for valid feasible counterfactuals. Not an additional criterion."""
    from src.cf_telco.generate import query_frame
    v = Cf[Cf.valid & Cf.feasible].copy()
    ten = {r: float(query_frame(int(r)).tenure) for r in v.row.unique()}
    v["tenure_band"] = pd.cut(v.row.map(ten), [-1, 6, 12, 24, 72], labels=["0-6", "7-12", "13-24", "25-72"])
    v["support_ratio"] = v.support_contract_tenure / v.support_contract_tenure_orig
    return (v.groupby(["config", "contract_changed", "tenure_band"], observed=True)
            .agg(cfs=("valid", "size"), support_ct_min=("support_contract_tenure", "min"),
                 support_ct_median=("support_contract_tenure", "median"),
                 support_ct_orig_median=("support_contract_tenure_orig", "median"),
                 support_ratio_median=("support_ratio", "median"),
                 support_profile_median=("support_profile", "median"),
                 share_support_profile_lt10=("support_profile", lambda s: (s < C.MIN_SUPPORT).mean()),
                 knn_ratio_median=("knn_ratio", "median")).reset_index())


def benchmark_summary(B):
    b = B[B.solution_exists == True]  # noqa: E712  (cells where a valid scenario exists)
    return b.groupby(["model", "config", "method"]).agg(
        queries=("row", "size"), dice_found_valid=("dice_found_valid", "mean"),
        dice_found_minimal=("dice_found_minimal", "mean"), enum_fewer_changes=("enum_fewer_changes", "mean"),
        enum_lower_p=("enum_lower_p", "mean"), dice_min_changes_mean=("dice_min_changes", "mean"),
        enum_min_changes_mean=("min_changes", "mean"), valid_available_median=("n_valid", "median"),
        minimal_available_mean=("n_minimal", "mean"),
        share_of_minimal_found_mean=("dice_share_of_minimal_found", "mean")).reset_index()


def robustness_summary():
    R = pd.read_csv(RUN / "robustness_seed_method.csv")
    return R.groupby(["model", "config", "kind"]).agg(pairs=("row", "size"), both_valid=("both_valid", "mean"),
                                                      one_sided=("one_sided", "mean"),
                                                      jaccard_mean=("jaccard_changed_features", "mean")).reset_index()


def cross_model_summary():
    X = pd.read_csv(RUN / "cross_model_consistency.csv")
    jc = [c for c in X.columns if c.startswith("jaccard__")]
    nc = [c for c in X.columns if c.startswith("all_need_contract__")]
    out = X.groupby("config").agg(customers=("row", "size"),
                                  all_three_models_valid=("models_with_valid", lambda s: (s == 3).mean()),
                                  **{c.replace("jaccard__", "jaccard_"): (c, "mean") for c in jc},
                                  **{c: (c, "mean") for c in nc}).reset_index()
    return out


def sensitivity_s1(Cf, O):
    c = Cf[Cf.valid & Cf.feasible]
    s = c.groupby(["config", "model"]).agg(cfs=("valid", "size"), share_cd_out_of_range=("cd_in_train_range",
                                                                                       lambda x: 1 - x.mean()),
                                           d_cd_mean=("d_charges_deviation", "mean"),
                                           d_cd_min=("d_charges_deviation", "min"),
                                           share_realistic=("realistic_candidate", "mean")).reset_index()
    sol = O.pivot_table(index=["row", "model"], columns="config", values="solution_exists").reset_index()
    flips = sol.groupby("model").apply(lambda g: pd.Series({
        "solvable_C1_only": int((g.C1.astype(bool) & ~g.S1.astype(bool)).sum()),
        "solvable_S1_only": int((~g.C1.astype(bool) & g.S1.astype(bool)).sum())}), include_groups=False).reset_index()
    return s, flips


# --------------------------------------------------------------------------- figures
def fig_feasibility(F_):
    PL.apply_style()
    f = F_[F_.config.isin(["C1", "C2"])]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    groups = C.MODELS + ["all three"]
    w = 0.36
    x = np.arange(len(groups))
    for k, (cfg, hatch) in enumerate([("C1", None), ("C2", "//")]):
        g = f[f.config == cfg].set_index("model").reindex(groups)
        vals = g.share_with_valid_scenario.to_numpy()
        cols = [MCOL.get(m, PL.MUTED) for m in groups]
        bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.03, color=cols, alpha=1.0 if cfg == "C1" else 0.45,
                      hatch=hatch, edgecolor=PL.SURFACE, linewidth=1.5)
        if "share_with_valid_scenario_lo" in g:
            ax.errorbar(x + (k - 0.5) * w, vals, yerr=[vals - g.share_with_valid_scenario_lo.to_numpy(),
                                                       g.share_with_valid_scenario_hi.to_numpy() - vals],
                        fmt="none", ecolor=PL.INK_2, elinewidth=0.9, capsize=0)
        tops = g.share_with_valid_scenario_hi.fillna(g.share_with_valid_scenario).to_numpy()
        for b, v, top in zip(bars, vals, tops):      # label above the CI whisker, never on it
            ax.text(b.get_x() + b.get_width() / 2, max(v, top) + 0.02, f"{v:.0%}", ha="center", va="bottom",
                    fontsize=8.5, color=PL.INK)
    ax.set_xticks(x, [LABEL.get(m, m.capitalize()) for m in groups])
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Customers with ≥ 1 valid scenario")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=PL.MUTED, label="C1: Contract may be upgraded"),
                       Patch(facecolor=PL.MUTED, alpha=0.45, hatch="//", label="C2: Contract fixed")],
              loc="upper right", ncol=2)
    PL.titled(ax, "Exact feasibility within the approved action space (100 high-risk customers)",
              "Exhaustive enumeration scored by the frozen pipelines; bars = 95% bootstrap CI over customers")
    return PL.save(fig, C.FIG / "feasibility_c1_vs_c2.png")


def fig_min_changes(O):
    PL.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.3), sharey=True)
    cats = ["1", "2", "3", "4+", "none"]
    for ax, m in zip(axes, C.MODELS):
        for k, cfg in enumerate(["C1", "C2"]):
            g = O[(O.model == m) & (O.config == cfg)]
            mc = g.min_changes
            cnt = [(mc == 1).sum(), (mc == 2).sum(), (mc == 3).sum(), (mc >= 4).sum(), mc.isna().sum()]
            xs = np.arange(len(cats)) + (k - 0.5) * 0.38
            bars = ax.bar(xs, cnt, 0.35, color=MCOL[m], alpha=1.0 if cfg == "C1" else 0.45,
                          hatch=None if cfg == "C1" else "//", edgecolor=PL.SURFACE, linewidth=1.5,
                          label=CFG_LABEL[cfg].split(":")[0] + (" (Contract upgradable)" if cfg == "C1" else
                                                                " (Contract fixed)"))
            for b, v in zip(bars, cnt):
                if v:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1, str(v), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(cats)), cats)
        ax.set_xlabel("Fewest changes needed")
        ax.set_title(LABEL[m], fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Customers")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Smallest valid intervention per customer (exact enumeration)", x=0.01, y=1.02, ha="left",
                 fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, C.FIG / "min_changes_distribution.png")


def fig_criteria(Q_):
    PL.apply_style()
    q = Q_[(Q_.config == "C1") & (Q_.method == "genetic")]
    crit = ["share_crit_valid", "share_crit_feasible", "share_crit_in_train_range", "share_crit_support",
            "share_crit_minimal", "share_realistic"]
    names = ["Valid", "Feasible", "In training range", "Support ≥ 10", "Minimal", "All five (realistic)"]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    w = 0.26
    for k, m in enumerate(C.MODELS):
        g = q[q.model == m]
        vals = [float(g[c].iloc[0]) if len(g) else np.nan for c in crit]
        xs = np.arange(len(crit)) + (k - 1) * w
        bars = ax.bar(xs, vals, w - 0.03, color=MCOL[m], label=LABEL[m], edgecolor=PL.SURFACE, linewidth=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(range(len(crit)), names)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    ax.set_ylabel("Share of DiCE counterfactuals")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    PL.titled(ax, "Realistic-candidate criteria, each reported separately (C1, genetic search)",
              "Distinct valid DiCE counterfactuals; 'realistic' requires all five; no causal claim")
    return PL.save(fig, C.FIG / "realistic_criteria.png")


def fig_benchmark(Bs):
    PL.apply_style()
    b = Bs[Bs.config == "C1"]
    metrics = [("dice_found_valid", "DiCE found\na valid scenario"),
               ("dice_found_minimal", "DiCE found\na minimal scenario"),
               ("enum_fewer_changes", "Enumeration found\nfewer changes")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
    for ax, meth in zip(axes, ["genetic", "random"]):
        w = 0.26
        for k, m in enumerate(C.MODELS):
            g = b[(b.model == m) & (b.method == meth)]
            vals = [float(g[c].iloc[0]) if len(g) else np.nan for c, _ in metrics]
            xs = np.arange(len(metrics)) + (k - 1) * w
            bars = ax.bar(xs, vals, w - 0.03, color=MCOL[m], label=LABEL[m], edgecolor=PL.SURFACE, linewidth=1.5)
            for bb, v in zip(bars, vals):
                ax.text(bb.get_x() + bb.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(range(len(metrics)), [n for _, n in metrics], fontsize=8.5)
        ax.set_title(f"DiCE {meth} search" + (" (3 seeds)" if meth == "genetic" else ""), fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="x", visible=False)
    axes[0].set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    axes[0].set_ylabel("Share of queries (solvable cells)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("DiCE vs exhaustive enumeration of the approved action space (C1)", x=0.01, y=1.02, ha="left",
                 fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, C.FIG / "benchmark_dice_vs_enumeration.png")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    Q, Cf, O, S, B = load()
    t = {"outcome_rates": outcome_rates(Q), "feasibility_enumeration": feasibility(O, S),
         "contract_dependence": contract_dependence(O), "feasibility_by_tenure": tenure_bands(O),
         "cf_quality": cf_quality(Cf, Q), "support_detail": support_detail(Cf), "benchmark_summary": benchmark_summary(B),
         "robustness_summary": robustness_summary(), "cross_model_summary": cross_model_summary()}
    t["s1_sensitivity"], t["s1_solution_flips"] = sensitivity_s1(Cf, O)
    for k, v in t.items():
        v.to_csv(TAB / f"{k}.csv", index=False)
    figs = [fig_feasibility(t["feasibility_enumeration"]), fig_min_changes(O), fig_criteria(t["cf_quality"]),
            fig_benchmark(t["benchmark_summary"])]
    print("tables:", sorted(p.name for p in TAB.glob("*.csv")))
    print("figures:", [p.name for p in figs])


if __name__ == "__main__":
    main()
