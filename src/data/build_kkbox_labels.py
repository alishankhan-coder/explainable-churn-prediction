"""Build KKBox R30 labels (primary and original-only) on the 10% sample and compare them.

Run: python -m src.data.build_kkbox_labels
Outputs
  data/samples/kkbox_labels_primary.parquet          (eligible cohorts, PRIMARY config)
  data/samples/kkbox_labels_original_only.parquet    (eligible cohorts, ORIGINAL_ONLY config)
  outputs/metrics/kkbox_label_cohort_summary.csv     (per cohort x config: eligibility, counts, rates)
  outputs/metrics/kkbox_label_source_comparison.csv  (per cohort: changed labels and reasons)
  outputs/reports/audit_data/kkbox_label_build.json  (preparation diagnostics, checks, Feb-2017 investigation)
No feature tables are built here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import kkbox_labels as K
from src.utils.paths import AUDIT_DIR, METRICS_DIR, SAMPLES_DIR

COHORTS = [201608, 201609, 201610, 201611, 201612, 201701, 201702, 201703]
ROLE = {201608: "tuning-train", 201609: "tuning-train", 201610: "tuning-train", 201611: "refit only",
        201612: "validation", 201701: "unused (gap)", 201702: "test", 201703: "not used (immature)"}


def reason(row) -> str:
    """Why the primary (v1 history, v1+v2 outcome) and original-only labels differ."""
    if row.renew_source_p == "v2" and row.renew_date_p > K.SOURCE_END["v1"]:
        return "renewal dated after v1 ends (2017-02-28): only in v2"
    if row.renew_source_p == "v2":
        return "renewal present only in v2 although dated within v1 coverage"
    if row.label_status_o == "immature":
        return "outcome window extends past v1 end; no renewal observed"
    if row.eff_expire_p != row.eff_expire_o:
        return "v2 cancellation moved the reference expiry"
    return "other"


def compare(p: pd.DataFrame, o: pd.DataFrame, month: int) -> tuple[dict, pd.DataFrame]:
    j = p.set_index("msno").join(o.set_index("msno"), how="outer", suffixes=("_p", "_o"))
    both_final = (j.label_status_p == "final") & (j.label_status_o == "final")
    changed_final = both_final & (j.is_churn_p != j.is_churn_o)
    naive_changed = j.is_churn_if_unobserved_churn_p != j.is_churn_if_unobserved_churn_o
    d = j[naive_changed | changed_final].copy()
    d["reason"] = d.apply(reason, axis=1) if len(d) else pd.Series(dtype=str)
    row = {"cohort": month, "role": ROLE[month],
           "users_primary": int(j.label_status_p.notna().sum()), "users_original": int(j.label_status_o.notna().sum()),
           "membership_differs": int(j.label_status_p.isna().sum() + j.label_status_o.isna().sum()),
           "immature_original": int((j.label_status_o == "immature").sum()),
           "changed_final_vs_final": int(changed_final.sum()),
           "changed_naive_v1_rule": int(naive_changed.sum()),
           "changed_naive_pct": round(100 * naive_changed.mean(), 3),
           "churn_rate_primary": round(float(j.is_churn_p.astype(float).mean()), 5),
           "churn_rate_original_final_only": round(float(j.is_churn_o.astype(float).mean()), 5)
           if j.is_churn_o.notna().any() else np.nan,
           "churn_rate_original_naive": round(float(j.is_churn_if_unobserved_churn_o.mean()), 5)}
    for r, n in d.reason.value_counts().items():
        row[f"reason: {r}"] = int(n)
    return row, d


def feb_investigation(prepared, p, o, d) -> dict:
    out = {}
    # tie back to the numbers reported after the log pass (audit labeller, union history)
    u = K.label_cohort(prepared, 201702, K.UNION_HISTORY)
    out["reported_numbers_reproduced"] = {
        "union_history_churn_rate": round(float(u.is_churn.astype(float).mean()), 5),
        "original_only_naive_churn_rate": round(float(o.is_churn_if_unobserved_churn.mean()), 5),
        "primary_churn_rate": round(float(p.is_churn.astype(float).mean()), 5),
        "users_primary": len(p), "users_union_history": len(u)}
    x = d.copy()
    x["renew_month_p"] = (x.renew_date_p // 100).astype("Int64")
    out["changed_users"] = len(x)
    out["direction"] = {"original_naive_churn_primary_retained": int(
        ((x.is_churn_if_unobserved_churn_o == 1) & (x.is_churn_p == 0)).sum()),
        "original_naive_retained_primary_churn": int(
        ((x.is_churn_if_unobserved_churn_o == 0) & (x.is_churn_p == 1)).sum())}
    out["reasons"] = {k: int(v) for k, v in x.reason.value_counts().items()}
    out["primary_renewal_month"] = {str(k): int(v) for k, v in x.renew_month_p.value_counts(dropna=False).sort_index().items()}
    out["primary_renewal_source"] = {str(k): int(v) for k, v in x.renew_source_p.value_counts(dropna=False).items()}
    out["gap_days_primary_quantiles"] = {str(q): float(v) for q, v in
                                         x.gap_days_p.astype(float).quantile([0, .1, .5, .9, 1]).items()}
    out["last_expire_day_of_month_quantiles"] = {str(q): float(v) for q, v in
                                                 (x.last_expire_p % 100).quantile([0, .1, .5, .9, 1]).items()}
    # deterministic, anonymised examples (msno truncated) with their outcome-window transactions
    ex_ids = sorted(x.index)[:4]
    ex = []
    for m in ex_ids:
        tx = prepared[(prepared.msno == m) & (prepared.transaction_date >= 20170101)].sort_values("transaction_date")
        ex.append({"msno_prefix": m[:8], "reason": x.loc[m, "reason"], "last_expire": int(x.loc[m, "last_expire_p"]),
                   "primary": {"is_churn": int(x.loc[m, "is_churn_p"]), "renew_date": int(x.loc[m, "renew_date_p"])
                               if pd.notna(x.loc[m, "renew_date_p"]) else None, "gap_days": int(x.loc[m, "gap_days_p"])
                               if pd.notna(x.loc[m, "gap_days_p"]) else None},
                   "original_only": {"label_status": x.loc[m, "label_status_o"],
                                     "naive_is_churn": int(x.loc[m, "is_churn_if_unobserved_churn_o"])},
                   "transactions_from_2017": tx[["transaction_date", "membership_expire_date", "is_cancel",
                                                 "payment_plan_days", "source"]].to_dict("records")})
    out["examples"] = ex
    return out


def main():
    txn = pd.read_parquet(SAMPLES_DIR / "kkbox_transactions_sample.parquet")
    prepared, prep_diag = K.prepare_transactions(txn)
    summaries, comps, checks, feb = [], [], {}, None
    kept = {"primary": [], "original_only": []}
    for m in COHORTS:
        p = K.label_cohort(prepared, m, K.PRIMARY)
        o = K.label_cohort(prepared, m, K.ORIGINAL_ONLY)
        for cfg, lab in (("primary", p), ("original_only", o)):
            c = K.CONFIGS[cfg]
            mature = K.cohort_is_mature(m, c.data_end)
            fin = lab[lab.label_status == "final"]
            summaries.append({"cohort": m, "role": ROLE[m], "config": cfg, "cutoff": K.month_bounds(m)["cutoff"],
                              "data_end": c.data_end, "cohort_mature": mature, "eligible": mature,
                              "users": len(lab), "final": len(fin), "immature": len(lab) - len(fin),
                              "ambiguous_expiry_excluded": lab.attrs["ambiguous_expiry_users_excluded"],
                              "invalid_expiry_cancels_ignored": lab.attrs["invalid_expiry_cancels_ignored"],
                              "churn": int(fin.is_churn.sum()), "non_churn": int((fin.is_churn == 0).sum()),
                              "churn_rate_final": round(float(fin.is_churn.astype(float).mean()), 5),
                              "churn_rate_naive_unobserved_as_churn": round(float(
                                  lab.is_churn_if_unobserved_churn.mean()), 5)})
            if mature:
                assert (lab.label_status == "final").all(), f"mature cohort {m} has immature records ({cfg})"
                kept[cfg].append(lab)
        row, d = compare(p, o, m)
        comps.append(row)
        # v2 never affects cohort membership or history in either config
        checks[f"{m}_membership_identical"] = bool(set(p.msno) == set(o.msno))
        checks[f"{m}_last_expire_identical"] = bool(
            (p.set_index("msno").last_expire == o.set_index("msno").last_expire).all())
        v2_used = p[p.renew_source == "v2"]
        checks[f"{m}_v2_renewals_all_after_cutoff"] = bool((v2_used.renew_date > K.month_bounds(m)["cutoff"]).all())
        if m == 201702:
            feb = feb_investigation(prepared, p, o, d)
    for cfg, frames in kept.items():
        pd.concat(frames, ignore_index=True).to_parquet(SAMPLES_DIR / f"kkbox_labels_{cfg}.parquet", index=False)

    # reproducibility: a second full build from a shuffled input gives identical labels
    prepared2, _ = K.prepare_transactions(txn.sample(frac=1, random_state=7))
    again = pd.concat([K.label_cohort(prepared2, m, K.PRIMARY) for m in COHORTS if K.cohort_is_mature(m, 20170331)],
                      ignore_index=True)
    first = pd.read_parquet(SAMPLES_DIR / "kkbox_labels_primary.parquet")
    checks["rebuild_from_shuffled_input_identical"] = bool(first.equals(again.reset_index(drop=True)))

    summ = pd.DataFrame(summaries)
    comp = pd.DataFrame(comps).fillna(0)
    summ.to_csv(METRICS_DIR / "kkbox_label_cohort_summary.csv", index=False)
    comp.to_csv(METRICS_DIR / "kkbox_label_source_comparison.csv", index=False)
    report = {"preparation": prep_diag, "checks": checks, "feb_2017": feb,
              "outputs": {k: {"rows": int(sum(len(f) for f in v)), "cohorts": [int(f.cohort.iloc[0]) for f in v]}
                          for k, v in kept.items()}}
    (AUDIT_DIR / "kkbox_label_build.json").write_text(json.dumps(report, indent=2, default=str))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.to_string(index=False))
    print(comp.T.to_string())
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
