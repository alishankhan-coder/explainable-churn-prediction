"""DiCE generation. One query = (model, config, method, seed, customer). Every query produces exactly one record;
generation outcomes are 'returned', 'none_returned', 'no_actionable_features', 'timeout' or 'error'. Nothing is
dropped. Validity etc. are decided later by re-scoring with the frozen pipelines (evaluate.py)."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import random
import time
import traceback
from functools import lru_cache

import numpy as np
import pandas as pd

from src.cf_telco import config as C
from src.cf_telco import features as F
from src.cf_telco import models as M

OUTCOME = "Churn"
STARTUP_LIMIT_S = 600          # a worker that has not begun its task by then is recorded as an error


@lru_cache(maxsize=None)
def explainer(model: str, config: str, method: str):
    import dice_ml
    from src.cf_telco import dice_patch
    from src.xai_telco import core
    dice_patch.apply()                       # performance-only, output-identical (tested)
    df = F.train_frame().copy()
    df[OUTCOME] = core.datasets()["y_trv"].astype(int)
    data = dice_ml.Data(dataframe=df, continuous_features=C.CONTINUOUS, outcome_name=OUTCOME)
    wrapper = M.DiceWrapper(M.load(model), C.CONFIGS[config]["cd_rule"])
    dm = dice_ml.Model(model=wrapper, backend="sklearn", model_type="classifier")
    return dice_ml.Dice(data, dm, method=method), wrapper


def query_frame(row: int) -> pd.Series:
    from src.xai_telco import core
    X = core.datasets()["X_test"].reset_index(drop=True)
    x0 = X.loc[row, F.feature_names()].copy()
    for f in C.CONTINUOUS:
        x0[f] = float(x0[f])
    for f in F.categorical_names():
        x0[f] = str(x0[f])
    return x0


def run_query(task: dict) -> dict:
    """task: model, config, method, seed, row. Returns the generation record (raw DiCE rows, not yet evaluated)."""
    rec = {**task, "status": None, "error": None, "seconds": None, "n_returned": 0, "cfs": [], "model_calls": None}
    t0 = time.perf_counter()
    try:
        x0 = query_frame(task["row"])
        allowed = F.allowed_values(x0, task["config"])
        rec["features_to_vary"] = sorted(allowed)
        rec["allowed"] = allowed
        if not allowed:
            rec["status"] = "no_actionable_features"
            return rec
        ts = time.perf_counter()
        exp, wrapper = explainer(task["model"], task["config"], task["method"])   # cached per worker process
        rec["setup_seconds"] = round(time.perf_counter() - ts, 2)
        t0 += time.perf_counter() - ts                                             # 'seconds' excludes set-up
        wrapper.set_query(x0)
        wrapper.n_calls = wrapper.n_scored = 0
        kw = dict(total_CFs=C.TOTAL_CFS, desired_class=0, permitted_range=allowed,
                  features_to_vary=sorted(allowed), stopping_threshold=C.STOPPING_THRESHOLD, verbose=False)
        np.random.seed(task["seed"])
        random.seed(task["seed"])
        if task["method"] == "random":
            kw.update(random_seed=task["seed"], sample_size=C.RANDOM_SAMPLE_SIZE)
        res = exp.generate_counterfactuals(pd.DataFrame([x0]), **kw)
        cf = res.cf_examples_list[0].final_cfs_df
        rec["model_calls"] = wrapper.n_calls
        rec["rows_scored"] = wrapper.n_scored
        if cf is None or len(cf) == 0:
            rec["status"] = "none_returned"
        else:
            rows = cf[F.feature_names()].to_dict(orient="records")
            rec["cfs"] = [{k: (float(v) if k in C.CONTINUOUS else str(v)) for k, v in r.items()} for r in rows]
            rec["n_returned"] = len(rows)
            rec["status"] = "returned"
    except Exception as e:  # recorded, never dropped
        msg = str(e)
        if "No counterfactuals found" in msg:
            rec["status"] = "none_returned"
        else:
            rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {msg}"[:2000]
        rec["traceback"] = traceback.format_exc()[-3000:]
    finally:
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        rec["finished"] = pd.Timestamp.now().isoformat(timespec="seconds")
    return rec


# --------------------------------------------------------------------------- worker pool with hard per-query timeout
def _worker(inq, outq, fn_name):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import warnings
    warnings.filterwarnings("ignore")
    import importlib
    mod, name = fn_name.rsplit(".", 1)
    fn = getattr(importlib.import_module(mod), name)
    while True:
        item = inq.get()
        if item is None:
            return
        i, task = item
        outq.put(("start", i, None))               # the timeout clock starts here, not at hand-off
        outq.put(("done", i, fn(task)))


def run_pool(tasks: list[dict], workers: int, timeout_s: float, fn_name: str = "src.cf_telco.generate.run_query",
             on_result=None) -> list[dict]:
    """Runs tasks in `workers` processes; a task exceeding timeout_s has its worker terminated and is recorded as
    status 'timeout'. Returns one record per task, in task order."""
    ctx = mp.get_context("spawn")
    outq = ctx.Queue()
    results: dict[int, dict] = {}
    pending = list(enumerate(tasks))
    slots = []                                       # each: dict(proc, inq, task_idx, started)

    def spawn():
        inq = ctx.Queue()
        p = ctx.Process(target=_worker, args=(inq, outq, fn_name), daemon=True)
        p.start()
        return {"proc": p, "inq": inq, "idx": None, "started": None}

    def feed(s):
        if pending:
            i, t = pending.pop(0)
            s["inq"].put((i, t))
            s["idx"], s["started"], s["handed"] = i, None, time.perf_counter()

    for _ in range(min(workers, len(tasks))):
        s = spawn()
        slots.append(s)
        feed(s)
    while len(results) < len(tasks):
        try:
            kind, i, rec = outq.get(timeout=1.0)
            if kind == "start":
                for s in slots:
                    if s["idx"] == i:
                        s["started"] = time.perf_counter()
                continue
            if i in results:                         # late result from a worker already timed out: keep 'timeout'
                continue
            results[i] = rec
            if on_result:
                on_result(rec)
            for s in slots:
                if s["idx"] == i:
                    s["idx"] = None
                    feed(s)
        except queue.Empty:
            pass
        now = time.perf_counter()
        for k, s in enumerate(slots):
            if s["idx"] is None:
                continue
            i = s["idx"]
            if not s["proc"].is_alive():                                      # crashed worker
                status, err = "error", "worker process died"
            elif s["started"] is None:                                        # not yet begun
                if now - s["handed"] <= STARTUP_LIMIT_S:
                    continue
                status, err = "error", "worker did not start the task"
            elif now - s["started"] > timeout_s:
                status, err = "timeout", f"exceeded {timeout_s} s"
            else:
                continue
            if s["proc"].is_alive():
                s["proc"].terminate()
                s["proc"].join(5)
            results[i] = {**tasks[i], "status": status, "error": err,
                          "seconds": round(now - s["started"], 2) if s["started"] else None,
                          "n_returned": 0, "cfs": [], "finished": pd.Timestamp.now().isoformat(timespec="seconds")}
            if on_result:
                on_result(results[i])
            slots[k] = spawn()
            feed(slots[k])
    for s in slots:
        s["inq"].put(None)
    for s in slots:
        s["proc"].join(5)
        if s["proc"].is_alive():
            s["proc"].terminate()
    return [results[i] for i in range(len(tasks))]


def sleep_task(task: dict) -> dict:
    """Test helper for the pool's timeout handling."""
    time.sleep(task["sleep"])
    if task.get("raise"):
        raise RuntimeError("boom")
    return {**task, "status": "returned"}
