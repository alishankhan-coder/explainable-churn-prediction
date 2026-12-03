"""KKBox exploratory data analysis (Phase 1).

Sources
* data/samples/kkbox_transactions_sample.parquet (10% md5 user sample; build with
  ``python -m src.data.kkbox_sampling``)
* members_v3.csv restricted to sampled users
* a ~300k-row systematic byte-offset sample of user_logs.csv (never fully loaded)
* full-data audit outputs in outputs/reports/audit_data/

Test-period protection: distributional views use rows dated <= 2016-12-31 only;
churn-by-attribute views use the TRAINING cohorts (expiry Aug-Oct 2016) only.
Cohort churn rates are shown for all mature cohorts (label prevalence), with
the 10% sample compared against the full-data audit as a representativeness check.

Labels are computed with the audit implementation of the official procedure
(src.audit.kkbox_audit.label_cohort, unit-tested); Phase 2 promotes it to its
own module.

Run: python -m src.eda.kkbox_eda
"""
from __future__ import annotations

import io
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audit.kkbox_audit import label_cohort
from src.data.kkbox_stream import LOG_DTYPES, clean_chunk
from src.utils import plotting as P
from src.utils.paths import AUDIT_DIR, FIGURES_DIR, KKBOX_FILES, METRICS_DIR, SAMPLES_DIR

FIG = FIGURES_DIR / "kkbox"
EDA_END = 20161231
COHORTS = [201608, 201609, 201610, 201611, 201612, 201701, 201702, 201703]
ROLE = {201608: "train", 201609: "train", 201610: "train", 201611: "final refit", 201612: "validation",
        201701: "gap (unused)", 201702: "test", 201703: "immature"}


# ----------------------------------------------------------------------------- loading
def load_transactions() -> pd.DataFrame:
    return pd.read_parquet(SAMPLES_DIR / "kkbox_transactions_sample.parquet")


def load_members(users) -> pd.DataFrame:
    m = pd.read_csv(KKBOX_FILES["members_v3"])
    return m[m.msno.isin(set(users))]


def offset_log_sample(n_offsets=300, lines=1000, date_max=EDA_END) -> pd.DataFrame:
    p = KKBOX_FILES["user_logs"]
    size = p.stat().st_size
    frames = []
    with open(p, "rb") as f:
        header = f.readline().decode()
        for k in range(n_offsets):
            f.seek(int(size * k / n_offsets))
            f.readline()  # partial line, or the header when k == 0
            txt = b"".join(f.readline() for _ in range(lines)).decode()
            frames.append(pd.read_csv(io.StringIO(header + txt), dtype=LOG_DTYPES))
    s = pd.concat(frames, ignore_index=True)
    s, _ = clean_chunk(s[s.date <= date_max])
    return s


def cohort_labels(txn: pd.DataFrame) -> pd.DataFrame:
    T = txn.drop(columns="source")
    rows = []
    frames = {}
    for m in COHORTS:
        df = label_cohort(T, m)
        frames[m] = df
        rows.append({"expiry_month": m, "role": ROLE[m], "cohort_size_sample": len(df),
                     "churn_rate_sample": df.is_churn.mean(), "censored_sample": int(df.censored.sum())})
    out = pd.DataFrame(rows)
    full = pd.read_csv(AUDIT_DIR / "kkbox_cohort_feasibility.csv").set_index("expiry_month")
    out["churn_rate_full_audit"] = out.expiry_month.map(full.churn_rate_raw)
    out["cohort_size_full_audit"] = out.expiry_month.map(full.candidates)
    out["sample_share_of_full"] = out.cohort_size_sample / out.cohort_size_full_audit
    return out, frames


# ----------------------------------------------------------------------------- figures
def _month_label(m):
    return pd.Timestamp(year=m // 100, month=m % 100, day=1).strftime("%b %Y")


def fig_cohorts(coh: pd.DataFrame):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    x = np.arange(len(coh))
    mature = coh.censored_sample.eq(0).to_numpy()
    a1.plot(x[mature], coh.churn_rate_sample[mature], marker="o", color=P.CATEGORICAL[0], label="10% sample (reconstructed R30)")
    a1.plot(x, coh.churn_rate_full_audit, marker="s", markersize=5, linestyle="none", markerfacecolor="none",
            markeredgecolor=P.INK_2, markeredgewidth=1.2, label="Full data audit (reconstructed R30)")
    a1.plot(x[~mature], coh.churn_rate_sample[~mature], marker="o", linestyle="none", color=P.MUTED)
    off = {201702: 0.0639, 201703: 0.0899}
    for m, v in off.items():
        i = COHORTS.index(m)
        a1.plot(i, v, marker="D", color=P.CATEGORICAL[3], linestyle="none",
                label="Official label file (train / train_v2)" if m == 201702 else None)
    a1.annotate("immature: 3.8% of outcomes\nnot yet observable", (x[-1], coh.churn_rate_sample.iloc[-1]),
                xytext=(x[-1] - 1.9, 0.105), fontsize=8, color=P.INK_2,
                arrowprops=dict(arrowstyle="-", color=P.MUTED, lw=0.8))
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a1.set_ylim(0, 0.12)
    a1.set_ylabel("Churn rate")
    a1.legend(loc="upper left", fontsize=8)
    P.titled(a1, "KKBox: churn rate and size of monthly expiry cohorts",
             "Each cohort = users whose subscription expires in that month; prediction cutoff = last day of the previous month")
    a2.bar(x, coh.cohort_size_sample, width=0.5, color=P.CATEGORICAL[0])
    for xi, (n, r) in enumerate(zip(coh.cohort_size_sample, coh.role)):
        a2.text(xi, n * 1.02, f"{n:,}\n{r}", ha="center", va="bottom", fontsize=7.5, color=P.INK_2)
    a2.set_ylim(0, coh.cohort_size_sample.max() * 1.45)
    a2.set_ylabel("Users (10% sample)")
    a2.set_xticks(x, [_month_label(m) for m in coh.expiry_month])
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def fig_monthly_volume(txn: pd.DataFrame):
    v = txn.assign(month=txn.transaction_date // 100).groupby(["month", "source"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(v))
    ax.bar(x, v.get("v1", 0), width=0.7, color=P.CATEGORICAL[0], label="transactions.csv (v1)")
    ax.bar(x, v.get("v2", 0), width=0.7, bottom=v.get("v1", 0), color=P.CATEGORICAL[1],
           label="transactions_v2.csv (refresh)", edgecolor=P.SURFACE, linewidth=1)
    ax.set_xticks(x[::3], [_month_label(m) for m in v.index[::3]], rotation=0, fontsize=8)
    ax.set_ylabel("Transactions (10% sample)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: f"{v_/1000:.0f}K"))
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    P.titled(ax, "KKBox: monthly transaction volume by source file",
             "v1 ends 2017-02-28; v2 adds March 2017 plus earlier-dated rows absent from v1 (provenance undocumented - open question)")
    return fig


def fig_data_quality():
    a = json.loads((AUDIT_DIR / "kkbox_audit.json").read_text())
    mem, t1, ul = a["members"], a["transactions"]["transactions"], a["user_logs_v1"]
    n = t1["rows"]
    items = [
        ("members", "gender missing", 1 - (mem["gender"]["male"] + mem["gender"]["female"]) / mem["rows"]),
        ("members", "age (bd) outside 10-80", 1 - mem["bd_plausible_10_80_share"]),
        ("labels", "train.csv users without member record", 1 - a["coverage_row_in_col"]["train"]["members"]),
        ("transactions", "list price = 0", t1["flags"]["list_price_0"] / n),
        ("transactions", "amount paid = 0", t1["flags"]["paid_0"] / n),
        ("transactions", "plan days = 0", t1["flags"]["plan_days_0"] / n),
        ("transactions", "amount paid > list price", t1["flags"]["paid_gt_list"] / n),
        ("transactions", "expiry before transaction date", t1["flags"]["expire_before_txn"] / n),
        ("transactions", "exact duplicate rows", t1["exact_duplicate_rows"] / n),
        ("user_logs", "total_secs > 86,400 (sample)", ul["total_secs_gt_86400_share"]),
        ("user_logs", "total_secs < 0 (sample)", ul["total_secs_lt_0_share"]),
    ]
    d = pd.DataFrame(items, columns=["file", "issue", "share"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(d))
    ax.barh(y, d.share * 100, height=0.5, color=P.MISSING)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yticks(y, [f"{f}: {i}" for f, i in zip(d.file, d.issue)], fontsize=8.5)
    for yi, v in zip(y, d.share):
        ax.text(v * 100 * 1.12 + 0.005, yi, f"{v:.3%}" if v < 0.01 else f"{v:.1%}", va="center", fontsize=8, color=P.INK_2)
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 0.1, 1, 10, 100], ["0", "0.1%", "1%", "10%", "100%"])
    ax.set_xlabel("Share of rows / users affected (symmetric log scale)")
    ax.grid(axis="y", visible=False)
    P.titled(ax, "KKBox: missing values and data-quality issues (full data)",
             "No NaN values outside members.gender; most issues are implausible values, handled as documented")
    return fig


def fig_coverage():
    c = pd.read_csv(AUDIT_DIR / "kkbox_user_coverage_matrix.csv", index_col=0)
    rows = ["train", "train_v2", "sub_v2"]
    cols = ["members", "txn_v1", "txn_v2", "logs_v2"]
    d = c.loc[rows, cols]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    im = ax.imshow(d.values, cmap=P.SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), ["members_v3", "transactions v1", "transactions v2", "user_logs_v2"])
    ax.set_yticks(range(len(rows)), ["train (Feb)", "train_v2 (Mar)", "sample_sub_v2 (Apr)"])
    ax.grid(False)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = d.values[i, j]
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=9, color="#ffffff" if v > 0.6 else P.INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.outline.set_visible(False)
    P.titled(ax, "KKBox: share of each label population present in other files",
             "~11-12% of labelled users have no member record (missing-at-source)")
    return fig


def fig_transactions(txn: pd.DataFrame):
    t = txn[txn.transaction_date <= EDA_END]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    a = axes[0, 0]
    pdays = t.payment_plan_days.value_counts(normalize=True).head(8)
    y = np.arange(len(pdays))[::-1]
    a.barh(y, pdays.values, height=0.5, color=P.CATEGORICAL[0])
    a.set_yticks(y, [f"{d} days" for d in pdays.index])
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a.set_title("payment_plan_days (top 8 values)", fontsize=10)
    a.grid(axis="y", visible=False)
    a = axes[0, 1]
    pm = t.payment_method_id.value_counts(normalize=True).head(10)
    y = np.arange(len(pm))[::-1]
    a.barh(y, pm.values, height=0.5, color=P.CATEGORICAL[0])
    a.set_yticks(y, [f"method {m}" for m in pm.index])
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a.set_title("payment_method_id (top 10; meaning undocumented)", fontsize=10)
    a.grid(axis="y", visible=False)
    a = axes[1, 0]
    bins = np.arange(0, 2050, 25)
    a.hist(t.plan_list_price, bins=bins, histtype="step", linewidth=2, color=P.CATEGORICAL[0], label="plan_list_price")
    a.hist(t.actual_amount_paid, bins=bins, histtype="step", linewidth=2, color=P.CATEGORICAL[1], label="actual_amount_paid")
    a.set_yscale("log")
    a.set_xlabel("Price (local currency, undocumented unit)")
    a.set_ylabel("Transactions (log scale)")
    a.legend()
    a.set_title("List price vs amount paid", fontsize=10)
    a = axes[1, 1]
    fl = t.assign(month=t.transaction_date // 100).groupby("month")[["is_auto_renew", "is_cancel"]].mean()
    xm = pd.to_datetime(fl.index.astype(str), format="%Y%m")
    a.plot(xm, fl.is_auto_renew, color=P.CATEGORICAL[0], label="is_auto_renew")
    a.plot(xm, fl.is_cancel, color=P.CATEGORICAL[1], label="is_cancel")
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a.set_ylim(0, 1)
    a.legend(loc="center right")
    a.set_title("Monthly share of auto-renew and cancel transactions", fontsize=10)
    fig.suptitle("KKBox: transaction attributes (10% sample, transactions dated ≤ 2016-12-31)", x=0.01, ha="left",
                 fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def fig_members(mem: pd.DataFrame, n_users: int):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    a = axes[0]
    city = mem.city.value_counts(normalize=True).head(8)
    y = np.arange(len(city))[::-1]
    a.barh(y, city.values, height=0.5, color=P.CATEGORICAL[0])
    a.set_yticks(y, [f"city {c}" for c in city.index])
    a.set_title("city (top 8 of 21)", fontsize=10)
    a = axes[1]
    rv = mem.registered_via.value_counts(normalize=True).head(6)
    y = np.arange(len(rv))[::-1]
    a.barh(y, rv.values, height=0.5, color=P.CATEGORICAL[0])
    a.set_yticks(y, [f"channel {c}" for c in rv.index])
    a.set_title("registered_via (top 6)", fontsize=10)
    a = axes[2]
    status = pd.Series({"gender missing": mem.gender.isna().mean(),
                        "age outside 10–80": (~mem.bd.between(10, 80)).mean(),
                        "no member record": 1 - len(mem) / n_users})
    y = np.arange(len(status))[::-1]
    a.barh(y, status.values, height=0.5, color=P.MISSING)
    a.set_yticks(y, status.index)
    for yi, v in zip(y, status.values):
        a.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=8.5, color=P.INK_2)
    a.set_xlim(0, 1)
    a.set_title("Missing / implausible (sampled users)", fontsize=10)
    for a in axes:
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        a.grid(axis="y", visible=False)
    fig.suptitle(f"KKBox: member attributes of the 10% user sample ({n_users:,} users; gender and age excluded from models)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def fig_logs(logs: pd.DataFrame):
    songs = logs[["num_25", "num_50", "num_75", "num_985", "num_100"]].sum(axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    a = axes[0]
    a.hist(np.log10(logs.total_secs.dropna().clip(lower=1)), bins=50, color=P.CATEGORICAL[0])
    a.set_xticks([0, 1, 2, 3, 4, 5], ["1 s", "10 s", "100 s", "17 min", "2.8 h", "28 h"])
    a.set_title("Listening time per user-day (log scale)", fontsize=10)
    a = axes[1]
    a.hist(np.log10(logs.num_unq.clip(lower=1)), bins=40, color=P.CATEGORICAL[0])
    a.set_xticks([0, 1, 2, 3], ["1", "10", "100", "1,000"])
    a.set_title("Unique songs per user-day (log scale)", fontsize=10)
    a = axes[2]
    a.hist((logs.num_100 / songs.replace(0, np.nan)).dropna(), bins=40, color=P.CATEGORICAL[0])
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a.set_title("Share of songs played > 98.5%", fontsize=10)
    for a in axes:
        a.set_ylabel("User-days")
        a.grid(axis="x", visible=False)
    fig.suptitle(f"KKBox: daily listening activity (systematic byte-offset sample of user_logs.csv, "
                 f"{len(logs):,} user-days dated ≤ 2016-12-31)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_log_correlation(logs: pd.DataFrame):
    cols = ["num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs"]
    corr = logs[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(corr, cmap=P.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="#ffffff" if abs(v) > 0.6 else P.INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.outline.set_visible(False)
    cb.set_label("Spearman ρ")
    P.titled(ax, "KKBox: correlation of daily log measures", "num_100, num_unq and total_secs are strongly redundant")
    return fig, corr


def churn_by_attribute(frames: dict, txn: pd.DataFrame) -> pd.DataFrame:
    """Training cohorts only. Attributes are taken from each user's last transaction at or before the cutoff."""
    out = []
    for m in (201608, 201609, 201610):
        y, mo = divmod(m, 100)
        cutoff = (pd.Timestamp(year=y, month=mo, day=1) - pd.Timedelta(days=1)).strftime("%Y%m%d")
        lab = frames[m][["is_churn"]]
        hist = txn[(txn.transaction_date <= int(cutoff)) & txn.msno.isin(lab.index)]
        last = hist.sort_values(["msno", "transaction_date"]).groupby("msno").tail(1).set_index("msno")
        d = lab.join(last[["is_auto_renew", "is_cancel", "payment_plan_days", "payment_method_id"]])
        d["cohort"] = m
        out.append(d)
    return pd.concat(out)


def fig_churn_by_attribute(d: pd.DataFrame):
    base = d.is_churn.mean()
    specs = [("is_auto_renew", {0: "manual renewal", 1: "auto-renew"}),
             ("is_cancel", {0: "last txn not a cancel", 1: "last txn is a cancel"}),
             ("plan_group", None), ("method_group", None)]
    d = d.assign(plan_group=np.where(d.payment_plan_days == 30, "30-day plan", "other plan length"),
                 method_group=np.where(d.payment_method_id.isin(d.payment_method_id.value_counts().head(4).index),
                                       "method " + d.payment_method_id.astype("Int64").astype(str), "other methods"))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for a, (col, names) in zip(axes, specs):
        g = d.groupby(col).is_churn.agg(["mean", "size"]).sort_values("mean")
        y = np.arange(len(g))
        a.barh(y, g["mean"], height=0.45, color=P.CHURNED)
        a.axvline(base, color=P.INK_2, lw=1)
        a.set_yticks(y, [f"{(names or {}).get(k, k)} (n={n:,})" for k, n in zip(g.index, g["size"])], fontsize=8)
        xmax = max(0.35, g["mean"].max() * 1.3)
        for yi, v in zip(y, g["mean"]):
            a.text(max(v, base) + xmax * 0.02, yi, f"{v:.1%}", va="center", fontsize=8, color=P.INK_2)
        a.set_xlim(0, xmax)
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        a.set_title(col.replace("_group", ""), fontsize=10)
        a.grid(axis="y", visible=False)
    fig.suptitle("KKBox: churn rate by last-transaction attribute (training cohorts Aug–Oct 2016, 10% sample)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.text(0.01, 0.885, f"Vertical line = pooled churn rate ({base:.1%}). Descriptive association only.",
             fontsize=8.5, color=P.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return fig


def run_all(verbose=True) -> dict:
    P.apply_style()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    txn = load_transactions()
    users = pd.read_parquet(SAMPLES_DIR / "kkbox_sample_users.parquet").msno
    coh, frames = cohort_labels(txn)
    coh.to_csv(METRICS_DIR / "kkbox_eda_cohorts_sample_vs_full.csv", index=False)
    mem = load_members(users)
    logs = offset_log_sample()
    fig_corr, corr = fig_log_correlation(logs)
    corr.round(4).to_csv(METRICS_DIR / "kkbox_eda_log_spearman.csv")
    attr = churn_by_attribute(frames, txn)
    figs = {"kkbox_cohort_temporal.png": fig_cohorts(coh),
            "kkbox_monthly_transactions.png": fig_monthly_volume(txn),
            "kkbox_data_quality.png": fig_data_quality(),
            "kkbox_user_coverage.png": fig_coverage(),
            "kkbox_transaction_distributions.png": fig_transactions(txn),
            "kkbox_member_attributes.png": fig_members(mem, len(users)),
            "kkbox_log_distributions.png": fig_logs(logs),
            "kkbox_log_correlation.png": fig_corr,
            "kkbox_churn_by_attribute_train.png": fig_churn_by_attribute(attr)}
    for k, f in figs.items():
        P.save(f, FIG / k)
    summary = {"cohorts": coh.round(5).to_dict(orient="records"), "log_sample_rows": len(logs),
               "members_sampled": len(mem), "sampled_users": int(len(users)),
               "train_cohort_rows_for_attribute_view": len(attr), "figures": sorted(figs)}
    (METRICS_DIR / "kkbox_eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if verbose:
        print(coh.round(4).to_string(index=False))
    return summary


if __name__ == "__main__":
    run_all()
