"""Tables and figures for the KKBox counterfactual phase (reads saved outputs only).
Tables -> outputs/cf/kkbox/tables/, figures -> outputs/figures/cf_kkbox/."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cf_kkbox import config as C
from src.cf_kkbox import features as F
from src.utils import plotting as PL
from src.xai_kkbox import core
from src.xai_kkbox.figures import _suptitle

TAB = C.OUT / "tables"
LABEL = core.LABEL
MCOL = {"catboost": PL.CATEGORICAL[0], "ebm": PL.CATEGORICAL[1], "logistic_regression": PL.CATEGORICAL[2]}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def user_info() -> pd.DataFrame:
    from src.cf_kkbox import design as D
    des = D.design()
    d = core.datasets()
    rows = np.array(des["eligible_feb_rows"])
    Z = d["Z_feb"][rows]
    return pd.DataFrame({"feb_row": rows, "seen": d["feb_seen"][rows], "status": D.status(Z),
                         "plan_days": Z[:, F.IX["last_plan_days"]], "list_price": Z[:, F.IX["last_list_price"]],
                         "method": Z[:, F.IX["last_payment_method"]], "in_sample": np.isin(rows, des["sample_feb_rows"])})


def enumeration_tables(U):
    S = pd.read_csv(C.OUT / "enumeration" / "summary_approved.csv").merge(U, on="feb_row")
    S["has_actions"] = S.n_space > 0
    recs = []
    for (cfg, m), g in S.groupby(["config", "model"]):
        n = len(g)
        r = {"config": cfg, "model": m, "eligible_users": n}
        for col in ["has_actions", "solution_exists", "valid_renewal_only", "valid_payment_only", "valid_all_three",
                    "valid_n_methods_alt", "valid_timing_shift", "margin_ge_robust", "robust_all"]:
            k = int(g[col].sum())
            lo, hi = wilson(k, n)
            r[col] = k / n
            r[f"{col}_lo"], r[f"{col}_hi"] = lo, hi
        r["single_group_solution"] = float((g.min_groups == 1).mean())
        r["needs_two_groups"] = float((g.min_groups == 2).mean())
        r["price_needed"] = float(g.valid_needs_price.mean())
        recs.append(r)
    pd.DataFrame(recs).to_csv(TAB / "enumeration_feasibility.csv", index=False)
    by = S.groupby(["config", "model", "seen", "status"]).agg(users=("feb_row", "size"),
                                                             has_actions=("has_actions", "mean"),
                                                             solution_exists=("solution_exists", "mean"),
                                                             robust_all=("robust_all", "mean"),
                                                             median_p_orig=("p_orig", "median")).reset_index()
    by.to_csv(TAB / "enumeration_feasibility_by_group.csv", index=False)
    S["reason"] = np.where(S.cancelled, "cancelled: no action allowed",
                           np.where(~S.has_actions, "no supported alternative set-up",
                                    np.where(~S.solution_exists, "alternatives exist, none valid", "solution exists")))
    R = S.groupby(["config", "model", "reason"]).agg(users=("feb_row", "size"), median_p_orig=("p_orig", "median"),
                                                    median_best_p=("best_p", "median")).reset_index()
    R["share"] = R.users / R.groupby(["config", "model"]).users.transform("sum")
    R.to_csv(TAB / "no_solution_reasons.csv", index=False)
    nos = S[(S.reason == "no supported alternative set-up") & (S.config == "C1") & (S.model == "catboost")]
    nos.groupby(["plan_days", "list_price", "method"]).size().rename("users").sort_values(ascending=False) \
        .reset_index().to_csv(TAB / "no_supported_setup_plans.csv", index=False)
    D = pd.read_csv(C.OUT / "enumeration" / "summary_diagnostic_method41_allowed.csv")
    k = ["feb_row", "config", "model"]
    M = S[k + ["solution_exists"]].merge(D[k + ["solution_exists"]], on=k, suffixes=("", "_if41"))
    diag = M.groupby(["config", "model"]).agg(users=("feb_row", "size"), solution=("solution_exists", "mean"),
                                              solution_if_41_allowed=("solution_exists_if41", "mean")).reset_index()
    diag["extra_users_if_41"] = (M.solution_exists_if41 & ~M.solution_exists).groupby([M.config, M.model]).sum().values
    diag.to_csv(TAB / "diagnostic_method41_not_proposed.csv", index=False)
    # which set-ups make users valid (minimal valid scenarios, approved space)
    T = pd.read_parquet(C.OUT / "enumeration" / "scenarios_approved.parquet")
    out = []
    for m in C.MODELS:
        v = T[T[f"minimal__{m}"]]
        for (cfg, grp), g in v.groupby(["config", "groups"]):
            out.append({"model": m, "config": cfg, "groups": grp, "minimal_scenarios": len(g),
                        "users": g.feb_row.nunique()})
    pd.DataFrame(out).to_csv(TAB / "enumeration_minimal_by_action.csv", index=False)
    return S


def dice_tables(U):
    d = C.OUT / "full"
    Q, Cf = pd.read_csv(d / "queries.csv"), pd.read_csv(d / "counterfactuals.csv")
    B, St = pd.read_csv(d / "benchmark_vs_enumeration.csv"), pd.read_csv(d / "stability_runs.csv")
    from src.cf_kkbox.evaluate import OUTCOMES
    t = Q.groupby(["model", "config", "method"]).outcome.value_counts().unstack(fill_value=0) \
        .reindex(columns=OUTCOMES, fill_value=0)
    t["queries"] = t.sum(axis=1)
    t["share_with_valid_cf"] = (t.success + t.partial) / t.queries
    solv = t.queries - t.no_solution - t.no_actionable_features
    t["share_valid_when_solvable"] = (t.success + t.partial) / solv.replace(0, np.nan)
    t.reset_index().to_csv(TAB / "dice_outcomes.csv", index=False)
    cols = ["valid", "feasible", "in_enumerated_space", "minimal", "plausible", "derived_in_dev_range",
            "valid_all_three", "valid_n_methods_alt", "valid_timing_shift", "margin_ge_robust", "robust_all"]
    vf = Cf[Cf.valid & Cf.feasible]
    qual = Cf.groupby(["model", "config", "method"])[cols].mean()
    qual["counterfactuals"] = Cf.groupby(["model", "config", "method"]).size()
    qual["mean_groups_valid"] = vf.groupby(["model", "config", "method"]).n_groups.mean()
    qual["median_gower_valid"] = vf.groupby(["model", "config", "method"]).gower_to_orig.median()
    qual["median_knn_ratio_valid"] = vf.groupby(["model", "config", "method"]).knn_ratio.median()
    qual["median_support_setup_valid"] = vf.groupby(["model", "config", "method"]).support_setup.median()
    qual["median_margin_valid"] = vf.groupby(["model", "config", "method"]).margin.median()
    qual["mean_d_price_valid"] = vf.groupby(["model", "config", "method"]).d_price.mean()
    qual["mean_distinct_setups_per_query"] = Q[Q.outcome.isin(["success", "partial"])] \
        .groupby(["model", "config", "method"]).n_distinct_setups.mean()
    qual["mean_diversity_gower"] = Q.groupby(["model", "config", "method"]).diversity_gower.mean()
    qual["median_seconds"] = Q[Q.gen_status.isin(["returned", "none_returned"])] \
        .groupby(["model", "config", "method"]).seconds.median()
    qual.reset_index().to_csv(TAB / "dice_quality.csv", index=False)
    rules = Cf.groupby(["model", "config", "method"])[[c for c in Cf.columns if c.startswith("rule__")]].mean()
    rules.reset_index().to_csv(TAB / "dice_feasibility_rules.csv", index=False)
    act = vf.groupby(["model", "config", "method"]).actionability.value_counts().unstack(fill_value=0)
    act.reset_index().to_csv(TAB / "dice_actionability.csv", index=False)
    vf.assign(method_proposed=vf.proposal.str.extract(r"last_payment_method=(\d+)")[0]) \
        .groupby(["model", "config", "method"]).method_proposed.value_counts().rename("count").reset_index() \
        .to_csv(TAB / "dice_payment_methods_proposed.csv", index=False)
    bs = B[B.solution_exists == True].groupby(["model", "config", "method"]).agg(  # noqa: E712
        queries=("row", "size"), found_valid=("dice_found_valid", "mean"),
        found_minimal=("dice_found_minimal", "mean"), enum_fewer_groups=("enum_fewer_groups", "mean"),
        enum_lower_p=("enum_lower_p", "mean"), share_of_minimal_found=("dice_share_of_minimal_found", "mean"),
        share_of_valid_found=("dice_share_of_valid_found", "mean")).reset_index()
    bs["dice_valid_in_enumeration"] = Cf[Cf.valid].groupby(["model", "config", "method"]) \
        .in_enumerated_space.mean().values if len(Cf[Cf.valid]) else np.nan
    bs.to_csv(TAB / "dice_vs_enumeration.csv", index=False)
    st = St.groupby(["model", "config", "kind"]).agg(pairs=("row", "size"), both_valid=("both_valid", "mean"),
                                                    one_sided=("one_sided", "mean"),
                                                    mean_jaccard=("jaccard_proposals", "mean")).reset_index()
    st.to_csv(TAB / "dice_run_stability.csv", index=False)
    return Q, Cf, B


# --------------------------------------------------------------------------- figures
def save(fig, name):
    return PL.save(fig, C.FIG / name)


def fig_feasibility(E):
    PL.apply_style()
    cols = [("has_actions", "Has a feasible\nalternative set-up"), ("solution_exists", "Valid counterfactual\nexists"),
            ("valid_all_three", "Valid under all\nthree models"), ("robust_all", "Robust (all checks,\nmargin >= 0.05)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, cfg in zip(axes, C.CONFIGS):
        g = E[E.config == cfg].set_index("model")
        x = np.arange(len(cols))
        w = 0.26
        for i, m in enumerate(C.MODELS):
            vals = [g.loc[m, c] for c, _ in cols]
            err = np.array([[g.loc[m, c] - g.loc[m, f"{c}_lo"], g.loc[m, f"{c}_hi"] - g.loc[m, c]] for c, _ in cols]).T
            ax.bar(x + (i - 1) * w, vals, w * 0.92, color=MCOL[m], label=LABEL[m], yerr=err, ecolor=PL.INK_2,
                   error_kw={"elinewidth": 0.8})
        ax.set_xticks(x, [lbl for _, lbl in cols], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Share of 1,703 flagged users")
        ax.set_title(f"{cfg}: {C.CONFIGS[cfg]['label']}", fontsize=9.5, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8)
    _suptitle(fig, "Exact enumeration: how many flagged February users can be moved below the threshold?",
              "All 1,703 users flagged by all three frozen models; approved action space only; 95% Wilson CIs",
              legend_ax=axes[0])
    return save(fig, "enumeration_feasibility.png")


def fig_reasons(S):
    PL.apply_style()
    g = S[(S.config == "C1")].copy()
    order = ["solution exists", "alternatives exist, none valid", "no supported alternative set-up",
             "cancelled: no action allowed"]
    colors = [PL.CATEGORICAL[2], PL.CATEGORICAL[3], PL.CATEGORICAL[6], PL.CATEGORICAL[7]]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, m in enumerate(C.MODELS):
        left = 0
        sh = g[g.model == m].reason.value_counts(normalize=True)
        for r, c in zip(order, colors):
            v = sh.get(r, 0)
            ax.barh(i, v, left=left, color=c, label=r if i == 0 else None, height=0.6, edgecolor=PL.SURFACE, lw=2)
            if v > 0.04:
                ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
            left += v
    ax.set_yticks(range(len(C.MODELS)), [LABEL[m] for m in C.MODELS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of 1,703 flagged users (C1)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8)
    _suptitle(fig, "Why no counterfactual exists for about a quarter of flagged users",
              "Constraints are never relaxed: cancellations and history are immutable, set-ups must be observed in "
              f">= {C.MIN_SUPPORT} development users, method 41 is never proposed", legend_ax=ax)
    return save(fig, "no_solution_reasons.png")


def fig_risk(S):
    PL.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    thr = json.loads((C.OUT / "design.json").read_text())["thresholds"]
    for ax, m in zip(axes, C.MODELS):
        g = S[(S.config == "C1") & (S.model == m) & S.has_actions]
        ok = g.solution_exists
        ax.scatter(g.p_orig[ok], g.best_p[ok], s=8, alpha=0.5, color=MCOL[m], label="valid counterfactual exists")
        ax.scatter(g.p_orig[~ok], g.best_p[~ok], s=10, alpha=0.7, color=PL.MUTED, marker="x", label="none valid")
        ax.axhline(thr[m], color=PL.INK_2, lw=0.9, ls="--")
        ax.plot([0, 1], [0, 1], color=PL.BASELINE, lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Frozen risk, original set-up")
        ax.set_title(LABEL[m], fontsize=9.5, loc="left")
    axes[0].set_ylabel("Lowest risk over the action space (C1)")
    axes[0].legend(fontsize=8)
    _suptitle(fig, "Original risk vs the best achievable risk within the approved action space (C1)",
              "Users with at least one feasible alternative set-up; dashed line = frozen threshold", legend_ax=axes[0])
    return save(fig, "risk_before_after.png")


def fig_dice(Q, Cf, B):
    PL.apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    run = lambda d: d.method + d.seed.astype(str).where(d.method == "genetic", "")  # noqa: E731
    vf = Cf[Cf.valid & Cf.feasible].assign(run=lambda d: run(d))
    Bs = B[B.solution_exists == True].assign(run=lambda d: run(d))  # noqa: E712
    panels = [
        (Bs.groupby(["model", "run"]).dice_found_valid.mean(), "Found a valid CF\n(solvable queries)"),
        (Bs.groupby(["model", "run"]).dice_share_of_minimal_found.mean(), "Share of the minimal\nset-ups found"),
        (vf.groupby(["model", "run"]).minimal.mean(), "Share of returned CFs\nthat are minimal"),
        (vf.groupby(["model", "run"]).knn_ratio.median(), "Median kNN distance ratio\n(CF / original)")]
    runs = ["genetic0", "genetic1", "genetic2", "random"]
    for ax, (s, title) in zip(axes, panels):
        x = np.arange(len(runs))
        for i, m in enumerate(C.MODELS):
            vals = [s.get((m, r), np.nan) for r in runs]
            ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=MCOL[m], label=LABEL[m])
        ax.set_xticks(x, ["gen. s0", "gen. s1", "gen. s2", "random"], fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8)
    _suptitle(fig, "DiCE genetic vs random search, both configurations pooled (100-user sample)",
              "Every DiCE output re-scored by the frozen models and checked against the exact enumeration",
              legend_ax=axes[0])
    return save(fig, "dice_vs_random_vs_enumeration.png")


def fig_proposals(Cf):
    PL.apply_style()
    vf = Cf[Cf.valid & Cf.feasible & (Cf.config == "C1")]
    mth = vf.proposal.str.extract(r"last_payment_method=(\d+)")[0].fillna("unchanged")
    tab = pd.crosstab(mth, vf.model)
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(tab))
    for i, m in enumerate(C.MODELS):
        ax.bar(x + (i - 1) * 0.26, tab.get(m, 0), 0.24, color=MCOL[m], label=LABEL[m])
    ax.set_xticks(x, [f"method {v}" if v != "unchanged" else v for v in tab.index], rotation=45, ha="right",
                  fontsize=8)
    ax.set_ylabel("Valid counterfactuals (C1, all runs)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    _suptitle(fig, "Payment methods proposed by DiCE (C1); method 41 is excluded by design",
              "Method codes are opaque in the data: a proposal says which channel the frozen model favours, not why",
              legend_ax=ax)
    return save(fig, "dice_payment_methods_proposed.png")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    C.FIG.mkdir(parents=True, exist_ok=True)
    U = user_info()
    S = enumeration_tables(U)
    E = pd.read_csv(TAB / "enumeration_feasibility.csv")
    figs = [fig_feasibility(E), fig_reasons(S), fig_risk(S)]
    if (C.OUT / "full" / "queries.csv").exists():
        Q, Cf, B = dice_tables(U)
        figs += [fig_dice(Q, Cf, B), fig_proposals(Cf)]
    print("tables ->", TAB)
    print("figures:", [f.name for f in figs])
