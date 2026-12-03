"""IBM Telco exploratory data analysis (Phase 1).

Data-quality views use the full raw file. All *distributional and association*
views use the existing TRAINING split only (data/processed/telco_train.csv) so
that no test-set information informs feature or modelling decisions.

Run: python -m src.eda.telco_eda   (figures -> outputs/figures/telco/,
     tables -> outputs/metrics/telco_eda_*.csv)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from src.utils.paths import FIGURES_DIR, METRICS_DIR, PROCESSED_DIR, TELCO_RAW
from src.utils import plotting as P

FIG = FIGURES_DIR / "telco"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "ChargesDeviation"]


def load():
    raw = pd.read_csv(TELCO_RAW)
    train = pd.read_csv(PROCESSED_DIR / "telco_train.csv")
    train["ChargesDeviation"] = train.TotalCharges - train.tenure * train.MonthlyCharges
    return raw, train


def categorical_cols(df):
    return [c for c in df.columns if c not in NUMERIC + ["Churn", "customerID"]]


# ----------------------------------------------------------------------------- data quality
def data_quality_table(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in raw.columns:
        s = raw[c]
        blank = int((s.astype(str).str.strip() == "").sum()) if s.dtype.kind not in "if" else 0
        rows.append({"column": c, "dtype": str(s.dtype), "n_unique": int(s.nunique()), "nan": int(s.isna().sum()),
                     "blank_strings": blank, "missing_total": int(s.isna().sum()) + blank,
                     "example_values": ", ".join(map(str, s.dropna().unique()[:3]))})
    t = pd.DataFrame(rows)
    t.attrs["duplicate_ids"] = int(raw.customerID.duplicated().sum())
    t.attrs["duplicate_rows_excl_id"] = int(raw.drop(columns="customerID").duplicated().sum())
    return t


def fig_missing(dq: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    d = dq.sort_values("missing_total")
    y = np.arange(len(d))
    ax.barh(y, d.missing_total, height=0.55, color=P.MISSING)
    ax.set_yticks(y, d.column)
    ax.set_xlim(0, max(15, d.missing_total.max() * 1.4))
    for yi, v in zip(y, d.missing_total):
        ax.text(v + 0.2, yi, f"{v}", va="center", fontsize=8.5, color=P.INK_2)
    ax.set_xlabel("Missing values (NaN or blank string)")
    ax.grid(axis="y", visible=False)
    P.titled(ax, "Telco: missing values per column (raw file, n = 7,043)",
             "Only TotalCharges has gaps: 11 blank strings, all customers with tenure = 0 (not yet billed)")
    return fig


# ----------------------------------------------------------------------------- target
def fig_churn_distribution(train: pd.DataFrame):
    vc = train.Churn.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 2.4))
    y = np.arange(2)
    ax.barh(y, vc.values, height=0.5, color=[P.RETAINED, P.CHURNED])
    ax.set_yticks(y, [P.STATUS_LABELS[i] for i in vc.index])
    for yi, v in zip(y, vc.values):
        ax.text(v + 40, yi, f"{v:,}  ({v / vc.sum():.1%})", va="center", fontsize=9, color=P.INK)
    ax.set_xlim(0, vc.max() * 1.28)
    ax.set_xlabel("Customers")
    ax.grid(axis="y", visible=False)
    P.titled(ax, "Telco: churn distribution (training split, n = 5,634)",
             f"Imbalance {vc[0] / vc[1]:.2f} : 1 (retained : churned)")
    return fig


# ----------------------------------------------------------------------------- numeric
def fig_numeric(train: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    units = {"tenure": "months", "MonthlyCharges": "currency / month", "TotalCharges": "currency",
             "ChargesDeviation": "TotalCharges − tenure × MonthlyCharges"}
    for ax, c in zip(axes.ravel(), NUMERIC):
        lo, hi = train[c].quantile([0.0, 1.0])
        if c == "ChargesDeviation":
            lo, hi = train[c].quantile([0.005, 0.995])
        bins = np.linspace(lo, hi, 36)
        for k in (0, 1):
            ax.hist(train.loc[train.Churn == k, c].clip(lo, hi), bins=bins, density=True, histtype="step",
                    linewidth=2, color=P.STATUS_COLORS[k], label=P.STATUS_LABELS[k])
        ax.set_title(c, fontsize=10)
        ax.set_xlabel(units[c])
        ax.set_ylabel("Density")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0, 0].legend(loc="upper center")
    fig.suptitle("Telco: numeric feature distributions by churn status (training split, density-normalised)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.text(0.01, 0.935, "ChargesDeviation clipped to its 0.5–99.5th percentiles for display only",
             fontsize=8.5, color=P.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def numeric_summary(train):
    return train.groupby("Churn")[NUMERIC].describe().T.round(2)


# ----------------------------------------------------------------------------- categorical
def fig_categorical(train: pd.DataFrame):
    cats = categorical_cols(train)
    overall = train.Churn.mean()
    ncol = 4
    nrow = int(np.ceil(len(cats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.15 * nrow + 0.8))
    for ax, c in zip(axes.ravel(), cats):
        g = train.groupby(c).Churn.agg(["mean", "size"]).sort_values("mean")
        y = np.arange(len(g))
        ax.barh(y, g["mean"], height=0.42, color=P.CHURNED)
        ax.set_ylim(-0.6, max(len(g), 3) - 0.4)
        ax.axvline(overall, color=P.INK_2, linewidth=1)
        labels = [f"{str(i).replace(' (automatic)', ' (auto)')}  (n={n:,})" for i, n in zip(g.index, g["size"])]
        ax.set_yticks(y, labels, fontsize=7.5)
        for yi, v in zip(y, g["mean"]):
            ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=7.5, color=P.INK_2)
        ax.set_xlim(0, 0.62)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(c, fontsize=9.5)
        ax.grid(axis="y", visible=False)
    for ax in axes.ravel()[len(cats):]:
        ax.set_visible(False)
    fig.suptitle("Telco: churn rate by category level (training split)", x=0.01, y=0.995, ha="left",
                 fontsize=11, fontweight="semibold")
    fig.text(0.01, 0.968, f"Vertical line = overall churn rate ({overall:.1%}). n = customers in level.",
             fontsize=8.5, color=P.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig


def categorical_table(train):
    out = []
    for c in categorical_cols(train):
        g = train.groupby(c).Churn.agg(n="size", churn_rate="mean").reset_index().rename(columns={c: "level"})
        g.insert(0, "feature", c)
        out.append(g)
    return pd.concat(out, ignore_index=True).round(4)


# ----------------------------------------------------------------------------- correlation / association
def fig_numeric_correlation(train: pd.DataFrame):
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "ChargesDeviation", "SeniorCitizen", "Churn"]
    corr = train[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(corr, cmap=P.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if abs(v) > 0.6 else P.INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.outline.set_visible(False)
    cb.set_label("Spearman ρ")
    P.titled(ax, "Telco: rank correlation of numeric features (training split)",
             "TotalCharges ≈ tenure × MonthlyCharges (Pearson r = 0.9996); ChargesDeviation removes that redundancy")
    return fig, corr


def single_feature_auc(train: pd.DataFrame) -> pd.Series:
    y = train.Churn
    out = {}
    for c in [c for c in train.columns if c != "Churn"]:
        x = train[c]
        s = x.astype(float) if x.dtype.kind in "if" else x.map(y.groupby(x).mean())
        a = roc_auc_score(y, s)
        out[c] = max(a, 1 - a)
    return pd.Series(out).sort_values()


def fig_association(auc: pd.Series):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    y = np.arange(len(auc))
    ax.barh(y, auc.values - 0.5, left=0.5, height=0.55, color=P.CATEGORICAL[0])
    ax.set_yticks(y, auc.index)
    for yi, v in zip(y, auc.values):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=8, color=P.INK_2)
    ax.set_xlim(0.5, 0.8)
    ax.set_xlabel("Single-feature ROC-AUC (0.5 = no association)")
    ax.grid(axis="y", visible=False)
    P.titled(ax, "Telco: univariate association with churn (training split)",
             "Descriptive only - association is not causation; categorical levels scored by in-sample churn rate")
    return fig


def fig_charges_deviation(train: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.8, 5))
    implied = train.tenure * train.MonthlyCharges
    for k in (0, 1):
        m = train.Churn == k
        ax.scatter(implied[m], train.TotalCharges[m], s=10, alpha=0.45, color=P.STATUS_COLORS[k],
                   edgecolors="none", label=P.STATUS_LABELS[k])
    lim = [0, max(implied.max(), train.TotalCharges.max()) * 1.03]
    ax.plot(lim, lim, color=P.INK_2, linewidth=1)
    ax.annotate("Line: TotalCharges = tenure × MonthlyCharges", xy=(lim[1] * 0.80, lim[1] * 0.80),
                xytext=(lim[1] * 0.50, lim[1] * 0.18), fontsize=8, color=P.INK_2,
                arrowprops=dict(arrowstyle="-", color=P.MUTED, linewidth=0.8))
    ax.set_xlabel("tenure × MonthlyCharges")
    ax.set_ylabel("TotalCharges")
    ax.legend(loc="upper left")
    P.titled(ax, "Telco: TotalCharges is almost fully determined by tenure and MonthlyCharges",
             "Vertical distance from the line = ChargesDeviation (its cause is not documented in the dataset)")
    return fig


def run_all(verbose=True) -> dict:
    P.apply_style()
    raw, train = load()
    dq = data_quality_table(raw)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    dq.to_csv(METRICS_DIR / "telco_eda_data_quality.csv", index=False)
    categorical_table(train).to_csv(METRICS_DIR / "telco_eda_categorical_churn_rates.csv", index=False)
    numeric_summary(train).to_csv(METRICS_DIR / "telco_eda_numeric_summary.csv")
    auc = single_feature_auc(train)
    auc.rename("single_feature_auc").to_csv(METRICS_DIR / "telco_eda_single_feature_auc.csv")
    fig_corr, corr = fig_numeric_correlation(train)
    corr.round(4).to_csv(METRICS_DIR / "telco_eda_spearman_correlation.csv")
    figs = {
        "telco_missing_values.png": fig_missing(dq),
        "telco_churn_distribution.png": fig_churn_distribution(train),
        "telco_numeric_distributions.png": fig_numeric(train),
        "telco_categorical_churn_rates.png": fig_categorical(train),
        "telco_numeric_correlation.png": fig_corr,
        "telco_feature_target_association.png": fig_association(auc),
        "telco_charges_deviation.png": fig_charges_deviation(train),
    }
    paths = {k: P.save(f, FIG / k) for k, f in figs.items()}
    summary = {"raw_rows": len(raw), "train_rows": len(train), "duplicate_ids": dq.attrs["duplicate_ids"],
               "duplicate_rows_excl_id": dq.attrs["duplicate_rows_excl_id"],
               "charges_deviation_describe": train.ChargesDeviation.describe().round(2).to_dict(),
               "figures": [str(p.relative_to(FIGURES_DIR.parent.parent)) for p in paths.values()]}
    if verbose:
        print(summary)
    return summary


if __name__ == "__main__":
    run_all()
