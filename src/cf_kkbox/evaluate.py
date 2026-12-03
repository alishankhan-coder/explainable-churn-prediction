"""Evaluation of generated counterfactuals. The frozen models are the only authority for predictions.

Per counterfactual (cf-level):
  validity          p < t on the frozen model (after rebuilding derived features); margin t - p
  feasibility       every approved rule (features.check), evaluated independently of the generator
  sparsity          number of action groups changed (renewal / payment / price; derived features follow their group)
  proximity         Gower distance to the original over all 49 features; price change in currency units
  plausibility      set-up support (method x auto-renew x plan x list price) and full support (x amount paid) among
                    development users; kNN Gower distance ratio (cf vs original) to a 20,000-row development sample;
                    derived numeric features inside the development range
  robustness        valid under the other two primary models; under every admissible n_payment_methods value; under a
                    +-3-day timing perturbation; margin >= 0.05
  minimality        looked up in the exact enumeration (enumeration.py definition)
  actionability     category of the proposed change (auto-renew enablement / payment switch / discount / combinations)
Per query: outcome category keeping every query in the denominator (success, partial, failed, no_solution,
no_actionable_features, timeout, error), diversity and the comparison with the exact enumeration.
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from src.cf_kkbox import config as C
from src.cf_kkbox import enumeration as N
from src.cf_kkbox import features as F
from src.cf_kkbox import models as M
from src.cf_kkbox.generate import NO_SOLUTION_STATUS, z_of

OUTCOMES = ["success", "partial", "failed", "no_solution", "no_actionable_features", "timeout", "error"]
CAT = F.IX["last_payment_method"]


# --------------------------------------------------------------------------- distances
@lru_cache(maxsize=1)
def _ranges() -> np.ndarray:
    Z = F.dev()
    r = np.nanmax(Z, axis=0) - np.nanmin(Z, axis=0)
    return np.where(r > 0, r, 1.0)


@lru_cache(maxsize=1)
def knn_ref() -> np.ndarray:
    from src.xai_kkbox import core
    return F.dev()[np.array(core.design()["dev_sample_rows"])]


def gower(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gower distance of each row of A to vector b over the 49 features. Numeric: |a-b|/development range;
    payment method: mismatch; NaN vs NaN = 0, NaN vs value = 1."""
    A = np.atleast_2d(A)
    na, nb = np.isnan(A), np.isnan(b)
    d = np.abs(A - b) / _ranges()
    d[:, CAT] = (A[:, CAT] != b[CAT]).astype(float)
    d = np.where(na & nb, 0.0, np.where(na | nb, 1.0, d))
    return np.minimum(d, 1.0).mean(axis=1)


_KNN: dict = {}


def knn_dist(z) -> float:
    """Mean Gower distance to the 5 nearest development-sample rows (memoised per vector)."""
    k = np.asarray(z, dtype=float).tobytes()
    if k not in _KNN:
        _KNN[k] = float(np.sort(gower(knn_ref(), z))[:C.KNN_K].mean())
    return _KNN[k]


@lru_cache(maxsize=1)
def dev_ranges_derived() -> dict:
    Z = F.dev()
    return {f: (float(np.nanmin(Z[:, F.IX[f]])), float(np.nanmax(Z[:, F.IX[f]]))) for f in F.DERIVED_ALL}


def actionability(groups: list[str]) -> str:
    g = set(groups)
    if g == {"renewal", "payment"} or g == {"renewal"}:
        return "enable_auto_renew"
    if g == {"payment"}:
        return "switch_payment_only"
    if g == {"price"}:
        return "discount_only"
    if "price" in g and "renewal" in g:
        return "auto_renew_plus_discount"
    if g == {"payment", "price"}:
        return "payment_plus_discount"
    return "none"


# --------------------------------------------------------------------------- enumeration lookup
@lru_cache(maxsize=1)
def scenario_table() -> pd.DataFrame:
    T = pd.read_parquet(C.OUT / "enumeration" / "scenarios_approved.parquet")
    return T.set_index(["feb_row", "config", "key"])


# --------------------------------------------------------------------------- one record
def evaluate_record(rec: dict) -> tuple[dict, list[dict]]:
    key = {k: rec[k] for k in ("model", "config", "method", "seed", "row")}
    q = {**key, "gen_status": rec["status"], "seconds": rec.get("seconds"), "n_returned": rec.get("n_returned", 0),
         "error": rec.get("error"), "n_identical_removed": 0, "n_duplicate_removed": 0, "n_valid": 0,
         "n_feasible": 0, "n_valid_feasible": 0, "diversity_gower": np.nan, "n_distinct_setups": 0,
         "features_to_vary": "|".join(rec.get("features_to_vary", []) or [])}
    rows = []
    if rec["status"] == "returned":
        z0 = z_of(rec["row"])
        own = M.load(rec["model"])
        p0 = float(M.p_rows(rec["model"], z0[None, :])[0])
        knn0 = knn_dist(z0)
        lo_hi = dev_ranges_derived()
        Tsc = scenario_table()
        seen = set()
        keep = []
        for j, c in enumerate(rec["cfs"]):
            ar, m, a = (float(c[f]) for f in C.ACTION_FEATURES)
            setup = (ar, m, a)
            if setup == F.setup_of(z0):
                q["n_identical_removed"] += 1
                continue
            if setup in seen:
                q["n_duplicate_removed"] += 1
                continue
            seen.add(setup)
            try:
                z = F.rebuild(z0, ar, m, a)
            except ValueError:
                z = np.array(z0, copy=True)
                z[F.IX["last_amount_paid"]] = a       # not rebuildable -> fails derived_consistent
            keep.append((j, setup, z))
        if keep:
            Zc = np.vstack([k[2] for k in keep])
            p_all = {mm: M.p_rows(mm, Zc) for mm in C.MODELS}
            shifts = {s: M.p_rows(rec["model"], N.timing_shift(Zc, s)) for s in C.DATE_SHIFTS}
        for i, (j, (ar, m, a), z) in enumerate(keep):
            groups = F.changed_groups(z, z0)
            rules = F.check(z, z0, rec["config"])
            p = float(p_all[rec["model"]][i])
            valid = p < own.threshold
            kname = N.key_of(ar, m, a, z0)
            idx = (rec["row"], rec["config"], kname)
            in_space = idx in Tsc.index
            alt_ok = True
            for n in F.n_methods_options(z0, m)[1:]:
                alt_ok &= bool(M.p_rows(rec["model"], F.rebuild(z0, ar, m, a, n_methods=n)[None, :])[0] < own.threshold)
            plan, lp = float(z0[F.IX["last_plan_days"]]), float(z0[F.IX["last_list_price"]])
            kd = knn_dist(z)
            r = {**key, "cf_idx": j, "proposal": kname, "groups": "|".join(groups), "n_groups": len(groups),
                 "actionability": actionability(groups),
                 "p_orig": p0, "p_cf": p, "threshold": own.threshold, "valid": valid, "margin": own.threshold - p,
                 **{f"rule__{k}": v for k, v in rules.items()}, "feasible": all(rules.values()),
                 "in_enumerated_space": in_space,
                 "minimal": bool(Tsc.loc[idx, f"minimal__{rec['model']}"]) if (in_space and valid) else np.nan,
                 "gower_to_orig": float(gower(z[None, :], z0)[0]),
                 "d_price": a - float(z0[F.IX["last_amount_paid"]]),
                 "support_setup": F.support_setup(m, ar, plan, lp), "support_full": F.support_full(m, ar, plan, lp, a),
                 "knn_dist_cf": kd, "knn_dist_orig": knn0, "knn_ratio": kd / knn0 if knn0 > 0 else np.nan,
                 "derived_in_dev_range": all(np.isnan(z[F.IX[f]]) or lo_hi[f][0] - 1e-9 <= z[F.IX[f]] <= lo_hi[f][1] + 1e-9
                                             for f in F.DERIVED_ALL),
                 "valid_n_methods_alt": valid and alt_ok,
                 "valid_timing_shift": valid and all(shifts[s][i] < own.threshold for s in C.DATE_SHIFTS),
                 "margin_ge_robust": valid and (own.threshold - p >= C.MARGIN_ROBUST)}
            for mm in C.MODELS:
                r[f"p__{mm}"] = float(p_all[mm][i])
                r[f"valid__{mm}"] = bool(p_all[mm][i] < M.load(mm).threshold)
            r["valid_all_three"] = all(r[f"valid__{mm}"] for mm in C.MODELS)
            r["robust_all"] = bool(r["valid_all_three"] and r["valid_n_methods_alt"] and r["valid_timing_shift"]
                                   and r["margin_ge_robust"])
            r["plausible"] = bool(r["support_setup"] >= C.MIN_SUPPORT and r["derived_in_dev_range"])
            rows.append(r)
        vf = [r for r in rows if r["valid"] and r["feasible"]]
        q.update(n_valid=sum(r["valid"] for r in rows), n_feasible=sum(r["feasible"] for r in rows),
                 n_valid_feasible=len(vf), n_distinct_setups=len({r["proposal"] for r in vf}))
        if len(vf) >= 2:
            V = np.vstack([keep[[k[0] for k in keep].index(r["cf_idx"])][2] for r in vf])
            q["diversity_gower"] = float(np.mean([gower(V[[a]], V[b])[0] for a, b in combinations(range(len(V)), 2)]))
    q["outcome"] = outcome(q)
    return q, rows


def outcome(q: dict) -> str:
    s = q["gen_status"]
    if s == NO_SOLUTION_STATUS:
        return "no_solution"
    if s in ("no_actionable_features", "timeout", "error"):
        return s
    n = q["n_valid_feasible"]
    return "success" if n >= C.TOTAL_CFS else "partial" if n > 0 else "failed"


# --------------------------------------------------------------------------- comparisons
def benchmark(Q: pd.DataFrame, Cf: pd.DataFrame) -> pd.DataFrame:
    """Per DiCE query vs the exact enumeration for the same (user, config, model)."""
    S = pd.read_csv(C.OUT / "enumeration" / "summary_approved.csv")
    v = Cf[Cf.valid & Cf.feasible] if len(Cf) else Cf
    qk = ["model", "config", "method", "seed", "row"]
    agg = v.groupby(qk).agg(dice_n_valid=("proposal", "nunique"), dice_min_groups=("n_groups", "min"),
                            dice_best_p=("p_cf", "min"),
                            dice_found_minimal=("minimal", lambda s: bool((s == True).any())),  # noqa: E712
                            dice_n_minimal=("minimal", lambda s: int((s == True).sum()))).reset_index()  # noqa: E712
    B = Q[qk + ["outcome"]].merge(agg, on=qk, how="left").merge(
        S.rename(columns={"feb_row": "row"})[["row", "config", "model", "n_space", "n_valid", "n_minimal",
                                               "min_groups", "best_p", "solution_exists"]],
        on=["row", "config", "model"], how="left")
    B["dice_found_valid"] = B.dice_n_valid.fillna(0) > 0
    B["dice_found_minimal"] = B.dice_found_minimal.fillna(False).astype(bool)
    B["enum_fewer_groups"] = B.solution_exists & (~B.dice_found_valid | (B.min_groups < B.dice_min_groups))
    B["enum_lower_p"] = B.solution_exists & (~B.dice_found_valid | (B.best_p < B.dice_best_p - 1e-12))
    B["dice_share_of_minimal_found"] = np.where(B.n_minimal > 0, B.dice_n_minimal.fillna(0) / B.n_minimal, np.nan)
    B["dice_share_of_valid_found"] = np.where(B.n_valid > 0, B.dice_n_valid.fillna(0) / B.n_valid, np.nan)
    return B


def stability(Q: pd.DataFrame, Cf: pd.DataFrame) -> pd.DataFrame:
    """Jaccard similarity of the sets of proposed valid+feasible set-ups: genetic seeds pairwise and genetic-0 vs
    random-0. One-sided pairs are counted (jaccard NaN, one_sided True)."""
    v = Cf[Cf.valid & Cf.feasible] if len(Cf) else Cf
    S = {k: set(g.proposal) for k, g in v.groupby(["model", "config", "method", "seed", "row"])}
    out = []
    for (m, cfg, row), g in Q[Q.outcome.isin(["success", "partial", "failed"])].groupby(["model", "config", "row"]):
        pairs = [(("genetic", a), ("genetic", b), "seed") for a, b in combinations(sorted(g[g.method == "genetic"].seed), 2)]
        pairs.append((("genetic", 0), ("random", 0), "method"))
        for (ma, sa), (mb, sb), kind in pairs:
            A, Bs = S.get((m, cfg, ma, sa, row)), S.get((m, cfg, mb, sb, row))
            out.append({"model": m, "config": cfg, "row": row, "kind": kind, "a": f"{ma}{sa}", "b": f"{mb}{sb}",
                        "both_valid": A is not None and Bs is not None, "one_sided": (A is None) != (Bs is None),
                        "jaccard_proposals": len(A & Bs) / len(A | Bs) if A is not None and Bs is not None else np.nan})
    return pd.DataFrame(out)


def run_all(log=print):
    for which in ("pilot", "full"):
        f = C.OUT / which / "records.jsonl"
        if not f.exists():
            continue
        recs = {}
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            recs[(r["model"], r["config"], r["method"], r["seed"], r["row"])] = r      # last record per query wins
        qs, cs = [], []
        for r in recs.values():
            q, rows = evaluate_record(r)
            qs.append(q)
            cs.extend(rows)
        Q, Cf = pd.DataFrame(qs), pd.DataFrame(cs)
        Q.to_csv(C.OUT / which / "queries.csv", index=False)
        Cf.to_csv(C.OUT / which / "counterfactuals.csv", index=False)
        benchmark(Q, Cf).to_csv(C.OUT / which / "benchmark_vs_enumeration.csv", index=False)
        stability(Q, Cf).to_csv(C.OUT / which / "stability_runs.csv", index=False)
        log(f"evaluated {which}: {len(Q)} queries, {len(Cf)} counterfactuals")
