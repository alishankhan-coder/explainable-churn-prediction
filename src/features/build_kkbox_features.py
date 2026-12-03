"""Build the KKBox feature table and model-ready tables (Step 4). No model is trained here.

Run: python -m src.features.build_kkbox_features
Inputs : data/samples/kkbox_transactions_sample.parquet, kkbox_user_logs_sample.parquet,
         kkbox_labels_primary.parquet, kkbox_labels_original_only.parquet; members_v3.csv (raw, read-only)
Outputs: data/samples/kkbox_features.parquet               IDs + features (no labels)
         data/samples/kkbox_model_primary.parquet          IDs + role + features + is_churn (primary labels)
         data/samples/kkbox_model_original_only.parquet    same for Aug-Dec 2016 with original-only labels
         outputs/reports/kkbox_feature_dictionary.csv
         outputs/metrics/kkbox_feature_quality.csv, kkbox_feature_quality_by_cohort.csv,
         kkbox_feature_categorical_levels.csv, kkbox_feature_table_summary.csv
         outputs/reports/audit_data/kkbox_feature_build.json  (leakage checks, metadata)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.data import kkbox_labels as K
from src.features import kkbox_features as F
from src.utils.paths import AUDIT_DIR, KKBOX_FILES, METRICS_DIR, REPORTS_DIR, SAMPLES_DIR

COHORTS = [201608, 201609, 201610, 201611, 201612, 201702]          # Jan 2017 = unused temporal gap
ROLE = {201608: "tuning_train", 201609: "tuning_train", 201610: "tuning_train", 201611: "refit_only",
        201612: "validation", 201702: "test"}
ORIGINAL_ONLY_COHORTS = [201608, 201609, 201610, 201611, 201612]   # mature under v1 only


def load_inputs():
    txn = pd.read_parquet(SAMPLES_DIR / "kkbox_transactions_sample.parquet")
    logs = pd.read_parquet(SAMPLES_DIR / "kkbox_user_logs_sample.parquet")
    users = set(pd.read_parquet(SAMPLES_DIR / "kkbox_sample_users.parquet").msno)
    mem = pd.read_csv(KKBOX_FILES["members_v3"], usecols=["msno", "city", "registered_via",
                                                          "registration_init_time"])
    mem = mem[mem.msno.isin(users)]
    lab_p = pd.read_parquet(SAMPLES_DIR / "kkbox_labels_primary.parquet")
    lab_o = pd.read_parquet(SAMPLES_DIR / "kkbox_labels_original_only.parquet")
    return txn, logs, mem, lab_p, lab_o


def build_all(prepared, logs, mem, lab_p):
    frames, metas = [], {}
    for c in COHORTS:
        users = lab_p.loc[lab_p.cohort == c, "msno"]
        t0 = time.time()
        df, meta = F.build_cohort_features(c, users, prepared, logs, mem)
        meta["seconds"] = round(time.time() - t0, 1)
        meta["users"] = len(df)
        metas[c] = meta
        frames.append(df)
        print(f"cohort {c}: {len(df):,} rows, {meta['seconds']} s, txn max {meta['max_date_used']}, "
              f"log max {meta['log_max_date_used']}", flush=True)
    return pd.concat(frames, ignore_index=True), metas


def quality_tables(feat: pd.DataFrame):
    d = F.feature_dictionary().set_index("feature")
    rows = []
    for f in d.index:
        x = feat[f].astype(float)
        nn = x.dropna()
        vc = nn.value_counts()
        top_share = vc.iloc[0] / len(nn) if len(nn) else np.nan
        freq_ratio = vc.iloc[0] / vc.iloc[1] if len(vc) > 1 else np.inf
        uniq_pct = 100 * nn.nunique() / len(nn) if len(nn) else 0
        rows.append({"feature": f, "group": d.loc[f, "group"], "type": d.loc[f, "type"],
                     "missing_pct": round(100 * x.isna().mean(), 3), "n_unique": int(nn.nunique()),
                     "mean": nn.mean(), "std": nn.std(), "min": nn.min(), "p01": nn.quantile(.01),
                     "p25": nn.quantile(.25), "median": nn.median(), "p75": nn.quantile(.75),
                     "p99": nn.quantile(.99), "max": nn.max(), "zero_share": (nn == 0).mean(),
                     "top_value_share": top_share, "freq_ratio_top2": freq_ratio,
                     "zero_variance": bool(nn.nunique() <= 1),
                     "dominant_value_ge_95pct": bool(top_share >= 0.95),
                     # caret-style near-zero-variance rule: dominant value >= 19x the next and < 10% unique
                     "near_zero_variance": bool(nn.nunique() <= 1 or (freq_ratio > 19 and uniq_pct < 10))})
    q = pd.DataFrame(rows)
    by = []
    for c, g in feat.groupby("cohort"):
        for f in d.index:
            x = g[f].astype(float)
            by.append({"cohort": c, "role": ROLE[c], "feature": f, "missing_pct": round(100 * x.isna().mean(), 3),
                       "mean": x.mean(), "median": x.median()})
    cats = []
    train_levels = {}
    for f in F.feature_names("categorical"):
        for c, g in feat.groupby("cohort"):
            levels = set(g[f].dropna().astype(int))
            if ROLE[c] == "tuning_train":
                train_levels.setdefault(f, set()).update(levels)
            cats.append({"feature": f, "cohort": c, "role": ROLE[c], "n_levels": len(levels),
                         "missing_pct": round(100 * g[f].isna().mean(), 3),
                         "top_level": g[f].mode().iloc[0] if g[f].notna().any() else None,
                         "top_level_share": round(g[f].value_counts(normalize=True).iloc[0], 4)
                         if g[f].notna().any() else None})
    cat = pd.DataFrame(cats)
    cat["levels_unseen_in_tuning_train"] = [
        len(set(feat.loc[feat.cohort == r.cohort, r.feature].dropna().astype(int)) - train_levels[r.feature])
        for r in cat.itertuples()]
    return q, pd.DataFrame(by), cat


def main():
    t_start = time.time()
    txn, logs, mem, lab_p, lab_o = load_inputs()
    prepared, prep_diag = K.prepare_transactions(txn)
    lab_p = lab_p[lab_p.cohort.isin(COHORTS)]
    feat_full, metas = build_all(prepared, logs, mem, lab_p)
    checks = {}

    # [L1][L3] real-data perturbation: rebuild transaction features from an input with every v2 row
    # and every row after the cutoff physically removed -> must be identical
    for c in COHORTS:
        cut = K.month_bounds(c)["cutoff"]
        users = feat_full.loc[feat_full.cohort == c, "msno"]
        clean = prepared[(prepared.source == "v1") & (prepared.transaction_date <= cut)]
        a = F.aggregate_txn_history(prepared, users, cut)[0]
        b = F.aggregate_txn_history(clean, users, cut)[0]
        checks[f"L1_L3_{c}_identical_without_v2_and_post_cutoff_rows"] = bool(a.equals(b))
        checks[f"L1_{c}_txn_max_date_le_cutoff"] = bool(metas[c]["max_date_used"] <= cut)
        checks[f"L3_{c}_txn_sources_used"] = metas[c]["sources_used"]
        checks[f"L2_{c}_log_max_date_le_cutoff"] = bool(metas[c]["log_max_date_used"] <= cut)
    # [L6] alignment with labels: same keys, and the feature-side last expiry equals the label's
    j = feat_full.merge(lab_p[["msno", "cohort", "last_expire"]], on=["msno", "cohort"], how="outer",
                        indicator=True, validate="one_to_one")
    checks["L6_feature_rows_without_label"] = int((j._merge == "left_only").sum())
    checks["L6_label_rows_without_features"] = int((j._merge == "right_only").sum())
    checks["L6_last_expire_matches_label_module"] = bool((j._last_expire == j.last_expire).all())
    feat = feat_full.drop(columns="_last_expire")
    # [L4][L5][L6][L7][L9] structural checks (raise on failure)
    checks.update({f"table_{k}": v for k, v in F.check_feature_table(feat, expected_keys=lab_p).items()})
    # [L8] reproducibility: rebuild two cohorts from shuffled inputs
    shuffled_prep = prepared.sample(frac=1, random_state=11)
    shuffled_logs = logs.sample(frac=1, random_state=11)
    for c in (201608, 201702):
        users = lab_p.loc[lab_p.cohort == c, "msno"].sample(frac=1, random_state=3)
        again = F.build_cohort_features(c, users, shuffled_prep, shuffled_logs, mem.sample(frac=1, random_state=5))[0]
        checks[f"L8_{c}_rebuild_from_shuffled_inputs_identical"] = bool(
            again.drop(columns="_last_expire").equals(feat[feat.cohort == c].reset_index(drop=True)))
    # [L10] builders receive only (msno) lists; the table has no fitted statistics
    checks["L10_builders_receive_labels"] = False
    checks["L10_fitted_preprocessing_in_table"] = False

    # model-ready tables (target joined last; provenance stays in the label files)
    feat.insert(3, "role", feat.cohort.map(ROLE))
    prim = feat.merge(lab_p[["msno", "cohort", "is_churn"]], on=["msno", "cohort"], validate="one_to_one")
    lab_o = lab_o[lab_o.cohort.isin(ORIGINAL_ONLY_COHORTS)]
    orig = feat[feat.cohort.isin(ORIGINAL_ONLY_COHORTS)].merge(
        lab_o[["msno", "cohort", "is_churn"]], on=["msno", "cohort"], how="inner", validate="one_to_one")
    checks["original_only_keys_equal_primary_keys_on_common_cohorts"] = bool(
        len(orig) == (feat.cohort.isin(ORIGINAL_ONLY_COHORTS)).sum() == len(lab_o))
    assert prim.is_churn.notna().all() and orig.is_churn.notna().all()
    failed = [k for k, v in checks.items() if v is False and not k.startswith("L10")]
    failed += [k for k in ("L6_feature_rows_without_label", "L6_label_rows_without_features") if checks[k] != 0]
    failed += [k for k, v in checks.items() if k.startswith("L3_") and v != ["v1"]]
    assert not failed, f"checks failed: {failed}"

    feat.to_parquet(SAMPLES_DIR / "kkbox_features.parquet", index=False)
    prim.to_parquet(SAMPLES_DIR / "kkbox_model_primary.parquet", index=False)
    orig.to_parquet(SAMPLES_DIR / "kkbox_model_original_only.parquet", index=False)
    F.feature_dictionary().to_csv(REPORTS_DIR / "kkbox_feature_dictionary.csv", index=False)

    q, by, cat = quality_tables(feat)
    q.to_csv(METRICS_DIR / "kkbox_feature_quality.csv", index=False)
    by.to_csv(METRICS_DIR / "kkbox_feature_quality_by_cohort.csv", index=False)
    cat.to_csv(METRICS_DIR / "kkbox_feature_categorical_levels.csv", index=False)
    summ = prim.groupby(["cohort", "role"]).agg(rows=("msno", "size"), users=("msno", "nunique"),
                                                churn=("is_churn", "sum")).reset_index()
    summ["churn_rate_primary"] = (summ.churn / summ.rows).round(5)
    o = orig.groupby("cohort").is_churn.agg(["size", "sum"])
    summ["churn_original_only"] = summ.cohort.map(o["sum"])
    summ["churn_rate_original_only"] = (summ.churn_original_only / summ.cohort.map(o["size"])).round(5)
    summ.to_csv(METRICS_DIR / "kkbox_feature_table_summary.csv", index=False)

    # user overlap between roles (for grouped validation design)
    roles = prim.groupby("role").msno.apply(set)
    overlap = {f"{a}&{b}": len(roles[a] & roles[b]) for a in roles.index for b in roles.index if a < b}
    report = {"preparation": prep_diag, "cohort_meta": {str(k): v for k, v in metas.items()}, "checks": checks,
              "n_features": len(F.feature_names()),
              "n_by_type": F.feature_dictionary().type.value_counts().to_dict(),
              "rows": {"features": len(feat), "primary": len(prim), "original_only": len(orig)},
              "user_overlap_between_roles": overlap,
              "users_in_more_than_one_cohort": int((prim.groupby("msno").cohort.nunique() > 1).sum()),
              "distinct_users": int(prim.msno.nunique()),
              "near_zero_variance": q.loc[q.near_zero_variance, "feature"].tolist(),
              "seconds_total": round(time.time() - t_start, 1)}
    (AUDIT_DIR / "kkbox_feature_build.json").write_text(json.dumps(report, indent=2, default=str))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.to_string(index=False))
    print(q[["feature", "missing_pct", "n_unique", "median", "p99", "max", "top_value_share",
             "near_zero_variance"]].to_string(index=False))
    print(cat.to_string(index=False))
    print(json.dumps({k: v for k, v in report.items() if k != "cohort_meta"}, indent=2, default=str))


if __name__ == "__main__":
    main()
