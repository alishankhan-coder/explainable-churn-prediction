"""Phase 5 orchestrator. Usage (from the project root):
  python -m src.cf_telco.run --stage design                 # fixes the customer sample (no counterfactuals)
  python -m src.cf_telco.run --stage pilot  --workers 6     # 3 customers x 3 models x {C1, C2, S1} x 4 runs
  python -m src.cf_telco.run --stage full   --confirm-full  # NOT approved yet; refuses without the flag
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from src.cf_telco import config as C  # noqa: E402
from src.utils.paths import PROJECT_ROOT  # noqa: E402

PRE_RUN_SHA = PROJECT_ROOT / "outputs/reports/run_logs/xai_telco_pre_run_sha256.txt"


def verify_frozen() -> int:
    """Re-check the SHA-256 of every frozen artefact recorded before Phase 4. Raises on any mismatch."""
    n = 0
    for line in PRE_RUN_SHA.read_text().splitlines():
        h, p = line.split(" *", 1)
        got = hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"frozen artefact changed: {p}")
        n += 1
    return n


def tasks_for(rows, configs) -> list[dict]:
    return [{"model": m, "config": cfg, "method": meth, "seed": s, "row": int(r)}
            for r in rows for m in C.MODELS for cfg in configs for meth, s in C.RUNS]


def run_stage(name: str, rows, configs, workers: int):
    from src.cf_telco import evaluate as E
    from src.cf_telco import generate as G
    out = C.OUT / name
    out.mkdir(parents=True, exist_ok=True)
    rec_file = out / "records.jsonl"
    if rec_file.exists():
        raise SystemExit(f"{rec_file} exists; refusing to overwrite a completed run")
    n = verify_frozen()
    print(f"frozen artefacts verified before run: {n}", flush=True)
    tasks = tasks_for(rows, configs)
    t0 = time.perf_counter()
    with open(out / "records.partial.jsonl", "w", encoding="utf-8") as fh:
        def log(rec):
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            print(f"[{rec['model']}|{rec['config']}|{rec['method']}{rec['seed']}|row {rec['row']}] "
                  f"{rec['status']} n={rec.get('n_returned', 0)} {rec.get('seconds')} s", flush=True)
        recs = G.run_pool(tasks, workers, C.QUERY_TIMEOUT_S, on_result=log)
    wall = time.perf_counter() - t0
    rec_file.write_text("\n".join(json.dumps(r, default=str) for r in recs) + "\n", encoding="utf-8")
    (out / "records.partial.jsonl").unlink()
    Q, Cf = E.evaluate(recs)
    Q.to_csv(out / "queries.csv", index=False)
    Cf.to_csv(out / "counterfactuals.csv", index=False)
    E.outcome_table(Q).to_csv(out / "outcomes_by_model_config_method.csv", index=False)
    E.robustness_runs(Q, Cf).to_csv(out / "robustness_seed_method.csv", index=False)
    E.cross_model_consistency(Cf).to_csv(out / "cross_model_consistency.csv", index=False)
    n2 = verify_frozen()
    meta = {"stage": name, "rows": [int(r) for r in rows], "configs": configs, "runs": C.RUNS, "tasks": len(tasks),
            "workers": workers, "wall_seconds": round(wall, 1), "frozen_verified_before": n,
            "frozen_verified_after": n2, "python": sys.version.split()[0]}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def enumerate_all(rows, configs, out):
    """Exact enumeration of the approved action space for every customer x config x model (P5.1)."""
    import pandas as pd
    from src.cf_telco import enumeration as N
    fs, fo = out / "enumeration_scenarios.parquet", out / "enumeration_summary.csv"
    if fs.exists() and fo.exists():
        return pd.read_csv(fo), pd.read_parquet(fs)
    tabs, summ = [], []
    t0 = time.perf_counter()
    for r in rows:
        for cfg in configs:
            T, s = N.oracle(int(r), cfg)
            tabs.append(T)
            summ.extend(s)
    S = pd.concat(tabs, ignore_index=True)
    O = pd.DataFrame(summ)
    S.to_parquet(fs, index=False)
    O.to_csv(fo, index=False)
    print(f"enumeration: {len(S)} scenario x model rows in {time.perf_counter() - t0:.0f} s", flush=True)
    return O, S


def analyse(out, recs, O, S):
    from src.cf_telco import evaluate as E
    Q, Cf = E.evaluate(recs)
    Q.to_csv(out / "queries.csv", index=False)
    Cf.to_csv(out / "counterfactuals.csv", index=False)
    E.outcome_table(Q).to_csv(out / "outcomes_by_model_config_method.csv", index=False)
    E.robustness_runs(Q[Q.outcome != "no_solution"], Cf).to_csv(out / "robustness_seed_method.csv", index=False)
    E.cross_model_consistency(Cf).to_csv(out / "cross_model_consistency.csv", index=False)
    B = E.benchmark(Q, Cf, O, S)
    B.to_csv(out / "benchmark_dice_vs_enumeration.csv", index=False)
    checks = dict(B.attrs)
    (out / "benchmark_checks.json").write_text(json.dumps(checks, indent=2))
    return Q, Cf, B, checks


def validate_pilot():
    """P5.1 requirement: validate the enumeration against the pilot before scaling."""
    import pandas as pd
    from src.cf_telco import design as D
    pil = C.OUT / "pilot"
    out = pil / "validation"
    out.mkdir(exist_ok=True)
    des = D.design()
    O, S = enumerate_all(des["pilot_test_rows"], ["C1", "C2", "S1"], out)
    recs = [json.loads(l) for l in (pil / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    Q, Cf, B, checks = analyse(out, recs, O, S)
    # every pilot query without a DiCE counterfactual must be a cell where enumeration finds none
    nocf = Q[Q.outcome.isin(["failed", "timeout"])].merge(O, on=["row", "config", "model"])
    checks["pilot_failures"] = int(len(nocf))
    checks["pilot_failures_in_no_solution_cells"] = int((~nocf.solution_exists).sum())
    # every cell where DiCE found something must have a solution
    found = Q[Q.outcome.isin(["success", "partial"])].merge(O, on=["row", "config", "model"])
    checks["pilot_successes_in_solution_cells"] = f"{int(found.solution_exists.sum())}/{len(found)}"
    (out / "validation_checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    print(O[["row", "config", "model", "n_space", "n_valid", "n_minimal", "n_realistic", "min_changes", "best_p"]]
          .to_string())


def run_full(rows, configs, workers):
    """Full experiment. Cells with no valid scenario (exact enumeration) are recorded as no-solution for every run,
    without running DiCE. Resumable: completed records in records.partial.jsonl are kept."""
    from src.cf_telco import enumeration as N
    from src.cf_telco import generate as G
    out = C.OUT / "full"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "records.jsonl").exists():
        raise SystemExit("full run already completed; refusing to overwrite")
    n = verify_frozen()
    print(f"frozen artefacts verified before run: {n}", flush=True)
    O, S = enumerate_all(rows, configs, out)
    sol = {(r.row, r.config, r.model): bool(r.solution_exists) for r in O.itertuples()}
    tasks = tasks_for(rows, configs)
    kid = lambda t: (t["model"], t["config"], t["method"], int(t["seed"]), int(t["row"]))  # noqa: E731
    part = out / "records.partial.jsonl"
    done = {}
    if part.exists():
        for l in part.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[kid(r)] = r
        print(f"resuming: {len(done)} records already complete", flush=True)
    todo, t0 = [], time.perf_counter()
    with open(part, "a", encoding="utf-8") as fh:
        def log(rec):
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            done[kid(rec)] = rec
            print(f"[{rec['model']}|{rec['config']}|{rec['method']}{rec['seed']}|row {rec['row']}] "
                  f"{rec['status']} n={rec.get('n_returned', 0)} {rec.get('seconds')} s  ({len(done)}/{len(tasks)})",
                  flush=True)
        for t in tasks:
            if kid(t) in done:
                continue
            if not sol[(t["row"], t["config"], t["model"])]:
                log({**t, "status": N.NO_SOLUTION_STATUS, "error": None, "message": N.NO_SOLUTION, "seconds": 0.0,
                     "n_returned": 0, "cfs": [], "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
            else:
                todo.append(t)
        print(f"DiCE queries to run: {len(todo)}", flush=True)
        G.run_pool(todo, workers, C.QUERY_TIMEOUT_S, on_result=log)
    wall = time.perf_counter() - t0
    recs = [done[kid(t)] for t in tasks]
    (out / "records.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in recs) + "\n", encoding="utf-8")
    Q, Cf, B, checks = analyse(out, recs, O, S)
    n2 = verify_frozen()
    meta = {"stage": "full", "rows": len(rows), "configs": configs, "runs": C.RUNS, "tasks": len(tasks),
            "dice_queries_this_session": len(todo), "workers": workers, "wall_seconds_this_session": round(wall, 1),
            "frozen_verified_before": n, "frozen_verified_after": n2, "checks": checks,
            "python": sys.version.split()[0]}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["design", "pilot", "validate-pilot", "full"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--confirm-full", action="store_true")
    a = ap.parse_args()
    from src.cf_telco import design as D
    des = D.design()
    if a.stage == "design":
        print(json.dumps({k: des[k] for k in ("eligible_n", "n_from_phase4_common", "pilot_customerIDs",
                                              "composition")}, indent=1))
    elif a.stage == "pilot":
        run_stage("pilot", des["pilot_test_rows"], ["C1", "C2", "S1"], a.workers)
    elif a.stage == "validate-pilot":
        validate_pilot()
    elif a.stage == "full":
        if not a.confirm_full:      # approved 2026-11-15 ("Approval for Full 100-Customer Counterfactual Experiment")
            raise SystemExit("pass --confirm-full to run the full experiment")
        run_full(des["sample_test_rows"], ["C1", "C2", "S1"], a.workers)


if __name__ == "__main__":
    main()
