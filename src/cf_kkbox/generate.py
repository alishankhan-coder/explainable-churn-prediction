"""DiCE generation (reuses the Telco Phase 5 worker pool with a hard per-query timeout and the output-identical DiCE
label-decode patch). One query = (model, config, method, seed, user); every query produces exactly one record.

DiCE searches over the three action features only; its reference data are the 414,095 development rows' action
features (with development labels, as Telco used train+val labels). One immutable continuous column (PASSIVE =
days_to_expiry) is passed alongside because dice_ml 0.12's genetic proximity loss fails with zero continuous features
(reshape of an empty array); it is never in features_to_vary, so its proximity term is always 0, and the wrapper ignores
it (the user's own vector supplies every non-action feature). Statuses:
  returned / none_returned / timeout / error                 DiCE was run
  no_actionable_features                                     no feasible alternative set-up exists (e.g. cancellers)
  no_valid_cf_in_action_space                                alternatives exist but the exact enumeration shows none
                                                             is valid for this model (DiCE not run; as in Telco)
Validity etc. are decided later by re-scoring with the frozen models (evaluate.py).
"""
from __future__ import annotations

import json
import random
import time
import traceback
from functools import lru_cache

import numpy as np
import pandas as pd

from src.cf_kkbox import config as C
from src.cf_kkbox import features as F
from src.cf_kkbox import models as M

OUTCOME = "churn"
PASSIVE = "days_to_expiry"
NO_SOLUTION_STATUS = "no_valid_cf_in_action_space"


@lru_cache(maxsize=1)
def dice_frame() -> pd.DataFrame:
    from src.xai_kkbox import core
    Z = F.dev()
    df = pd.DataFrame({f: [M.fmt(v) for v in Z[:, F.IX[f]]] for f in C.ACTION_FEATURES})
    df[PASSIVE] = Z[:, F.IX[PASSIVE]].astype(float)
    df[OUTCOME] = core.datasets()["y_dev"].astype(int)
    return df


@lru_cache(maxsize=None)
def explainer(model: str, method: str):
    import dice_ml
    from src.cf_telco import dice_patch
    dice_patch.apply()                       # performance-only, output-identical (tested in Telco Phase 5)
    from src.cf_kkbox import dice_fix
    dice_fix.apply()                         # crash fix for one-member populations (dice_fix.py; tested)
    data = dice_ml.Data(dataframe=dice_frame(), continuous_features=[PASSIVE], outcome_name=OUTCOME)
    wrapper = M.DiceWrapper(model)
    dm = dice_ml.Model(model=wrapper, backend="sklearn", model_type="classifier")
    return dice_ml.Dice(data, dm, method=method), wrapper


def z_of(row: int) -> np.ndarray:
    from src.xai_kkbox import core
    return np.asarray(core.datasets()["Z_feb"][row], dtype=float)


def run_query(task: dict) -> dict:
    rec = {**task, "status": None, "error": None, "seconds": None, "n_returned": 0, "cfs": [], "model_calls": None}
    t0 = time.perf_counter()
    try:
        z0 = z_of(task["row"])
        allowed = F.allowed_values(z0, task["config"])
        rec["features_to_vary"] = sorted(allowed)
        rec["allowed"] = {f: [M.fmt(v) for v in vals] for f, vals in allowed.items()}
        ts = time.perf_counter()
        exp, wrapper = explainer(task["model"], task["method"])                 # cached per worker process
        rec["setup_seconds"] = round(time.perf_counter() - ts, 2)
        t0 += time.perf_counter() - ts
        levels = {f: set(dice_frame()[f].unique()) for f in C.ACTION_FEATURES}
        x0 = pd.DataFrame([{**{f: M.fmt(z0[F.IX[f]]) for f in C.ACTION_FEATURES}, PASSIVE: float(z0[F.IX[PASSIVE]])}])
        unseen = [f for f in C.ACTION_FEATURES if x0.loc[0, f] not in levels[f]]
        if unseen:
            raise ValueError(f"query value not among development levels: {unseen}")
        wrapper.set_query(z0, task["config"])
        wrapper.n_calls = wrapper.n_scored = 0
        kw = dict(total_CFs=C.TOTAL_CFS, desired_class=0, permitted_range=rec["allowed"],
                  features_to_vary=sorted(allowed), stopping_threshold=C.STOPPING_THRESHOLD, verbose=False)
        np.random.seed(task["seed"])
        random.seed(task["seed"])
        if task["method"] == "random":
            kw.update(random_seed=task["seed"], sample_size=C.RANDOM_SAMPLE_SIZE)
        res = exp.generate_counterfactuals(x0, **kw)
        cf = res.cf_examples_list[0].final_cfs_df
        rec["model_calls"], rec["rows_scored"] = wrapper.n_calls, wrapper.n_scored
        if cf is None or len(cf) == 0:
            rec["status"] = "none_returned"
        else:
            rec["cfs"] = [{f: float(r[f]) for f in C.ACTION_FEATURES} for r in cf.to_dict(orient="records")]
            rec["n_returned"] = len(rec["cfs"])
            rec["status"] = "returned"
    except Exception as e:  # recorded, never dropped
        msg = str(e)
        rec["status"] = "none_returned" if "No counterfactuals found" in msg else "error"
        rec["error"] = f"{type(e).__name__}: {msg}"[:2000]
        rec["traceback"] = traceback.format_exc()[-3000:]
    finally:
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        rec["finished"] = pd.Timestamp.now().isoformat(timespec="seconds")
    return rec


def tasks(which: str) -> tuple[list[dict], list[dict]]:
    """(tasks to run with DiCE, records decided without DiCE). Requires the enumeration summary."""
    from src.cf_kkbox import design as D
    des = D.design()
    rows = des["pilot_feb_rows"] if which == "pilot" else des["sample_feb_rows"]
    S = pd.read_csv(C.OUT / "enumeration" / "summary_approved.csv").set_index(["feb_row", "config", "model"])
    run, fixed = [], []
    for config in C.CONFIGS:
        for model in C.MODELS:
            for method, seed in C.RUNS:
                for r in rows:
                    t = {"model": model, "config": config, "method": method, "seed": seed, "row": int(r)}
                    s = S.loc[(r, config, model)]
                    if s.n_space == 0:
                        fixed.append({**t, "status": "no_actionable_features", "n_returned": 0, "cfs": []})
                    elif not s.solution_exists:
                        fixed.append({**t, "status": NO_SOLUTION_STATUS, "n_returned": 0, "cfs": []})
                    else:
                        run.append(t)
    return run, fixed


def run(which: str, workers: int, log=print):
    from src.cf_telco.generate import run_pool
    out = C.OUT / which
    out.mkdir(parents=True, exist_ok=True)
    f = out / "records.jsonl"
    done = set()
    if f.exists():
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["model"], r["config"], r["method"], r["seed"], r["row"]))
    todo, fixed = tasks(which)
    key = lambda t: (t["model"], t["config"], t["method"], t["seed"], t["row"])  # noqa: E731
    with f.open("a", encoding="utf-8") as fh:
        for r in fixed:
            if key(r) not in done:
                fh.write(json.dumps(r) + "\n")
                done.add(key(r))
    todo = [t for t in todo if key(t) not in done]
    log(f"DiCE {which}: {len(todo)} queries to run, {len(fixed)} decided without DiCE, workers={workers}")
    t0 = time.perf_counter()
    n = [0]

    def save(rec):
        with f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        n[0] += 1
        if n[0] % 100 == 0:
            log(f"  {n[0]}/{len(todo)} done ({(time.perf_counter() - t0) / 60:.1f} min)")

    if todo:
        run_pool(todo, workers, C.QUERY_TIMEOUT_S, fn_name="src.cf_kkbox.generate.run_query", on_result=save)
    log(f"DiCE {which} finished in {(time.perf_counter() - t0) / 60:.1f} min")


def rerun_failed(which: str, workers: int, log=print, statuses=("error", "timeout")):
    """Re-run queries whose LATEST record has one of `statuses` (after the dice_fix crash fix, and for timeouts caused
    by the laptop sleeping mid-query). New records are appended; the old ones stay in the file as an audit trail, and
    evaluation uses the latest record per query."""
    from src.cf_telco.generate import run_pool
    f = C.OUT / which / "records.jsonl"
    last = {}
    for ln in f.read_text().splitlines():
        r = json.loads(ln)
        last[(r["model"], r["config"], r["method"], r["seed"], r["row"])] = r
    todo = [{k: r[k] for k in ("model", "config", "method", "seed", "row")} for r in last.values()
            if r["status"] in statuses]
    log(f"DiCE {which} rerun: {len(todo)} queries with latest status in {statuses}")
    t0 = time.perf_counter()

    def save(rec):
        rec["rerun"] = True
        with f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    if todo:
        run_pool(todo, workers, C.QUERY_TIMEOUT_S, fn_name="src.cf_kkbox.generate.run_query", on_result=save)
    log(f"DiCE {which} rerun finished in {(time.perf_counter() - t0) / 60:.1f} min")
