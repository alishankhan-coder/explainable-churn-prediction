"""Evaluation of generated counterfactuals. The frozen pipelines are the only authority for predictions.

Per counterfactual (cf-level table):
  validity (p_dec < t on the frozen pipeline after rebuild), margin t - p_dec, every feasibility rule, changed
  features (sparsity), Gower proximity, dMonthlyCharges, plausibility (kNN distance ratio to train+val, Contract x
  tenure support, profile support, MonthlyCharges inside the training range), cross-model validity, price-error
  robustness, and the pre-specified 'realistic candidate' flag.
Per query (query-level table): generation status and an outcome category that keeps every query in the denominator:
  success (TOTAL_CFS valid+feasible), partial (1..TOTAL_CFS-1), failed (0, incl. none returned),
  no_actionable_features, timeout, error.  Plus diversity.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from src.cf_telco import config as C
from src.cf_telco import enumeration as N
from src.cf_telco import features as F
from src.cf_telco import models as M
from src.cf_telco.generate import query_frame

OUTCOMES = ["success", "partial", "failed", "no_solution", "no_actionable_features", "timeout", "error"]
# failed      = a valid scenario EXISTS in the approved action space but DiCE returned none (search failure)
# no_solution = exhaustive enumeration found no valid scenario in the approved action space (DiCE not run)
CRITERIA = ["crit_valid", "crit_feasible", "crit_in_train_range", "crit_support", "crit_minimal"]


# --------------------------------------------------------------------------- distances and support
@lru_cache(maxsize=1)
def _ranges() -> dict[str, float]:
    X = F.train_frame()
    return {f: float(X[f].max() - X[f].min()) for f in C.CONTINUOUS}


def gower(a: pd.DataFrame, b: pd.Series) -> np.ndarray:
    """Gower distance of every row of `a` to the single row `b` over the 19 features."""
    r, parts = _ranges(), []
    for f in F.feature_names():
        if f in C.CONTINUOUS:
            parts.append(np.abs(a[f].astype(float).to_numpy() - float(b[f])) / r[f])
        else:
            parts.append((a[f].astype(str).to_numpy() != str(b[f])).astype(float))
    return np.mean(parts, axis=0)


def knn_dist(x: pd.Series, k: int = C.KNN_K) -> float:
    d = gower(F.train_frame(), x)
    return float(np.sort(d)[:k].mean())


def support_contract_tenure(x: pd.Series) -> int:
    X = F.train_frame()
    return int(((X.Contract == x["Contract"]) &
                ((X.tenure - float(x["tenure"])).abs() <= C.SUPPORT_TENURE_WINDOW)).sum())


def support_profile(x: pd.Series) -> int:
    X = F.train_frame()
    return int(((X.Contract == x["Contract"]) & (X.InternetService == x["InternetService"]) &
                (X.PaymentMethod == x["PaymentMethod"]) &
                ((X.tenure - float(x["tenure"])).abs() <= C.PROFILE_TENURE_WINDOW)).sum())


# --------------------------------------------------------------------------- one query record -> rows
def evaluate_record(rec: dict) -> tuple[dict, list[dict]]:
    x0 = query_frame(rec["row"])
    cd_rule = C.CONFIGS[rec["config"]]["cd_rule"]
    key = {k: rec[k] for k in ("model", "config", "method", "seed", "row")}
    q = {**key, "gen_status": rec["status"], "seconds": rec.get("seconds"), "n_returned": rec.get("n_returned", 0),
         "error": rec.get("error"), "n_identical_removed": 0, "n_duplicate_removed": 0, "n_valid": 0,
         "n_feasible": 0, "n_valid_feasible": 0, "n_realistic": 0, "diversity_gower": np.nan,
         "n_distinct_change_sets": 0, "features_to_vary": "|".join(rec.get("features_to_vary", []) or [])}
    rows = []
    if rec["status"] == "returned":
        raw = pd.DataFrame(rec["cfs"])
        cf = F.rebuild(raw[F.feature_names()], x0, cd_rule)
        seen = set()
        own = M.load(rec["model"])
        p_own = own.p_dec(cf)
        knn0 = knn_dist(x0)
        others = {m: M.load(m) for m in C.MODELS}
        p_all = {m: others[m].p_dec(cf) for m in C.MODELS}
        pe = F.price_model()["cv_abs_resid_p95"]
        p_up = own.p_dec(F.rebuild(raw[F.feature_names()], x0, cd_rule, price_offset=+pe))
        p_dn = own.p_dec(F.rebuild(raw[F.feature_names()], x0, cd_rule, price_offset=-pe))
        lo, hi = F.price_model()["mc_range"]
        clo, chi = N.cd_range()
        for j in range(len(cf)):
            c = cf.iloc[j]
            ch = F.changed_features(c, x0)
            sig = tuple((f, str(c[f])) for f in ch)
            if not ch:
                q["n_identical_removed"] += 1
                continue
            if sig in seen:
                q["n_duplicate_removed"] += 1
                continue
            seen.add(sig)
            rules = F.check(c, x0, rec["config"])
            valid = bool(p_own[j] < own.threshold)
            mc_in = bool(lo <= float(c["MonthlyCharges"]) <= hi)
            cd_in = bool(clo <= float(c["ChargesDeviation"]) <= chi)
            s_ct = support_contract_tenure(c)
            minimal = minimal_direct(c, x0, ch, cd_rule, own) if valid else np.nan
            r = {**key, "cf_idx": j, "changed": "|".join(ch), "n_changed": len(ch),
                 "contract_changed": "Contract" in ch, "payment_changed": "PaymentMethod" in ch,
                 "n_addons_added": sum(a in ch for a in C.ADDONS),
                 "new_values": "; ".join(f"{f}={c[f]}" for f in ch),
                 "p_orig": float(own.p_dec(pd.DataFrame([x0]))[0]), "p_cf": float(p_own[j]),
                 "threshold": own.threshold, "valid": valid, "margin": float(own.threshold - p_own[j]),
                 "margin_ge_robust": bool(own.threshold - p_own[j] >= C.MARGIN_ROBUST),
                 **{f"rule__{k}": v for k, v in rules.items()}, "feasible": all(rules.values()),
                 "gower_to_orig": float(gower(pd.DataFrame([c]), x0)[0]),
                 "d_monthly_charges": float(c["MonthlyCharges"] - x0["MonthlyCharges"]),
                 "d_charges_deviation": float(c["ChargesDeviation"] - x0["ChargesDeviation"]),
                 "mc_in_train_range": mc_in, "cd_in_train_range": cd_in, "in_train_range": mc_in and cd_in,
                 "minimal": minimal, "knn_dist_cf": knn_dist(c), "knn_dist_orig": knn0,
                 "support_contract_tenure": s_ct, "support_contract_tenure_orig": support_contract_tenure(x0),
                 "support_profile": support_profile(c),
                 "valid_price_up": bool(p_up[j] < own.threshold), "valid_price_down": bool(p_dn[j] < own.threshold)}
            r["knn_ratio"] = r["knn_dist_cf"] / r["knn_dist_orig"] if r["knn_dist_orig"] > 0 else np.nan
            for m in C.MODELS:
                r[f"p__{m}"] = float(p_all[m][j])
                r[f"valid__{m}"] = bool(p_all[m][j] < others[m].threshold)
            r["valid_all_three"] = all(r[f"valid__{m}"] for m in C.MODELS)
            r["valid_price_robust"] = r["valid_price_up"] and r["valid_price_down"]
            # mathematically valid  vs  realistic candidate (approved five criteria, each reported separately;
            # still not a causal claim). Out-of-range values are flagged, never clipped.
            r["crit_valid"] = valid
            r["crit_feasible"] = r["feasible"]
            r["crit_in_train_range"] = r["in_train_range"]
            r["crit_support"] = s_ct >= C.MIN_SUPPORT
            r["crit_minimal"] = bool(minimal is True)
            r["realistic_candidate"] = all(r[k] for k in CRITERIA)
            rows.append(r)
        vf = [r for r in rows if r["valid"] and r["feasible"]]
        q.update(n_valid=sum(r["valid"] for r in rows), n_feasible=sum(r["feasible"] for r in rows),
                 n_valid_feasible=len(vf), n_realistic=sum(r["realistic_candidate"] for r in rows),
                 n_distinct_change_sets=len({r["changed"] for r in vf}))
        if len(vf) >= 2:
            V = cf.iloc[[r["cf_idx"] for r in vf]]
            q["diversity_gower"] = float(np.mean([gower(V.iloc[[a]], V.iloc[b])[0]
                                                 for a, b in combinations(range(len(V)), 2)]))
    q["outcome"] = outcome(q)
    return q, rows


def minimal_direct(c: pd.Series, x0: pd.Series, changed: list[str], cd_rule: str, own) -> bool:
    """Approved definition: minimal iff reverting ANY single proposed change (derived features recalculated) makes
    the scenario fail the frozen threshold. Computed directly on the frozen pipeline."""
    rev = []
    for f in changed:
        r = c.copy()
        r[f] = x0[f]
        rev.append(r)
    R = F.rebuild(pd.DataFrame(rev).reset_index(drop=True)[F.feature_names()], x0, cd_rule)
    return bool(np.all(own.p_dec(R) >= own.threshold))


def outcome(q: dict) -> str:
    s = q["gen_status"]
    if s == N.NO_SOLUTION_STATUS:
        return "no_solution"
    if s in ("no_actionable_features", "timeout", "error"):
        return s
    n = q["n_valid_feasible"]
    return "success" if n >= C.TOTAL_CFS else "partial" if n > 0 else "failed"


def evaluate(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    qs, cs = [], []
    for rec in records:
        q, rows = evaluate_record(rec)
        qs.append(q)
        cs.extend(rows)
    return pd.DataFrame(qs), pd.DataFrame(cs)


# --------------------------------------------------------------------------- summaries (denominators = all queries)
def outcome_table(Q: pd.DataFrame, by=("model", "config", "method")) -> pd.DataFrame:
    t = Q.groupby(list(by)).outcome.value_counts().unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0)
    t["queries"] = t.sum(axis=1)
    t["share_with_valid_cf"] = (t["success"] + t["partial"]) / t["queries"]
    return t.reset_index()


def change_sets(Cf: pd.DataFrame) -> dict:
    """(model, config, method, seed, row) -> set of features changed by any valid+feasible counterfactual."""
    v = Cf[Cf.valid & Cf.feasible]
    return {k: set(f for s in g.changed for f in s.split("|")) for k, g in
            v.groupby(["model", "config", "method", "seed", "row"])}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else np.nan


def robustness_runs(Q: pd.DataFrame, Cf: pd.DataFrame) -> pd.DataFrame:
    """Seed stability (genetic seeds pairwise) and method stability (genetic seed 0 vs random seed 0), per customer.
    Pairs where only one run has a valid counterfactual are counted, not dropped (jaccard = NaN, one_sided = True)."""
    S = change_sets(Cf)
    out = []
    for (m, cfg, row), _ in Q.groupby(["model", "config", "row"]):
        gseeds = sorted(Q[(Q.model == m) & (Q.config == cfg) & (Q.row == row) & (Q.method == "genetic")].seed)
        pairs = [(("genetic", a), ("genetic", b), "seed") for a, b in combinations(gseeds, 2)]
        pairs.append((("genetic", 0), ("random", 0), "method"))
        for (ma, sa), (mb, sb), kind in pairs:
            A, B = S.get((m, cfg, ma, sa, row)), S.get((m, cfg, mb, sb, row))
            out.append({"model": m, "config": cfg, "row": row, "kind": kind, "a": f"{ma}{sa}", "b": f"{mb}{sb}",
                        "both_valid": A is not None and B is not None, "one_sided": (A is None) != (B is None),
                        "jaccard_changed_features": jaccard(A, B) if A is not None and B is not None else np.nan})
    return pd.DataFrame(out)


def cross_model_consistency(Cf: pd.DataFrame) -> pd.DataFrame:
    """Per customer and config (genetic runs pooled over seeds): features each model's valid counterfactuals use,
    pairwise Jaccard between models, and whether each model's valid counterfactuals all change Contract."""
    v = Cf[Cf.valid & Cf.feasible & (Cf.method == "genetic")]
    out = []
    for (cfg, row), g in v.groupby(["config", "row"]):
        sets = {m: set(f for s in gm.changed for f in s.split("|")) for m, gm in g.groupby("model")}
        rec = {"config": cfg, "row": row, "models_with_valid": len(sets)}
        for a, b in combinations(C.MODELS, 2):
            rec[f"jaccard__{a}__{b}"] = jaccard(sets[a], sets[b]) if a in sets and b in sets else np.nan
        for m in C.MODELS:
            gm = g[g.model == m]
            rec[f"all_need_contract__{m}"] = bool(gm.contract_changed.all()) if len(gm) else np.nan
            rec[f"features__{m}"] = "|".join(sorted(sets.get(m, [])))
        out.append(rec)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- enumeration benchmark (P5.2)
def benchmark(Q: pd.DataFrame, Cf: pd.DataFrame, O: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """Per DiCE query: compare what DiCE returned with the exhaustively enumerated action space.
    O = enumeration summary (row, config, model); S = scenario-level enumeration table (key, valid, minimal).
    Every query is kept; queries in no-solution cells carry dice_* = NaN/False and solution_exists = False."""
    key = ["row", "config", "model"]
    v = Cf[Cf.valid & Cf.feasible]
    qk = ["model", "config", "method", "seed", "row"]
    recs = []
    for k, d in v.groupby(qk):
        mn = d.minimal == True  # noqa: E712  (NaN for invalid rows)
        recs.append({**dict(zip(qk, k)), "dice_n_valid": len(d), "dice_min_changes": d.n_changed.min(),
                     "dice_found_minimal": bool(mn.any()), "dice_n_minimal_keys": d.loc[mn, "new_values"].nunique(),
                     "dice_best_p": d.p_cf.min(), "dice_min_gower": d.gower_to_orig.min()})
    dice = pd.DataFrame(recs, columns=qk + ["dice_n_valid", "dice_min_changes", "dice_found_minimal",
                                            "dice_n_minimal_keys", "dice_best_p", "dice_min_gower"])
    B = Q[["model", "config", "method", "seed", "row", "outcome"]].merge(dice, how="left",
                                                                        on=["model", "config", "method", "seed", "row"])
    B = B.merge(O[key + ["n_space", "n_valid", "n_minimal", "n_realistic", "min_changes", "best_p", "min_gower_valid",
                         "solution_exists"]], on=key, how="left")
    B["dice_found_valid"] = B.dice_n_valid.fillna(0) > 0
    B["dice_found_minimal"] = B.dice_found_minimal.fillna(False).astype(bool)
    B["enum_fewer_changes"] = B.solution_exists & (~B.dice_found_valid | (B.min_changes < B.dice_min_changes))
    B["enum_lower_p"] = B.solution_exists & (~B.dice_found_valid | (B.best_p < B.dice_best_p - 1e-12))
    B["dice_share_of_minimal_found"] = np.where(B.n_minimal > 0, B.dice_n_minimal_keys.fillna(0) / B.n_minimal, np.nan)
    # consistency: every valid DiCE scenario must be a valid scenario of the enumerated space, with equal minimality
    sv = S[S.valid].set_index(key + ["key"])
    chk = v.set_index(["row", "config", "model", "new_values"])
    idx = chk.index.map(lambda t: t in sv.index)
    B.attrs["dice_valid_in_enumeration"] = float(np.mean(idx)) if len(idx) else np.nan
    if len(idx) and idx.all():
        same = [bool(sv.loc[t, "minimal"]) == bool(m) for t, m in zip(chk.index, chk.minimal)]
        B.attrs["minimality_agreement"] = float(np.mean(same))
    return B
