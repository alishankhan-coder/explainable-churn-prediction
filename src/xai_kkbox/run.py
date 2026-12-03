"""KKBox explanation-phase orchestrator. From the project root (Windows: call compute_all via -c, not runpy):
  python -c "from src.xai_kkbox import run; run.compute_all()"     # per-model computations (resumable)
  python -m src.xai_kkbox.run --stage december                     # separate December 2016 diagnostic
  python -m src.xai_kkbox.run --stage analyse
  python -m src.xai_kkbox.run --stage figures
  python -m src.xai_kkbox.run --stage verify                       # frozen hashes before/after
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.xai_kkbox import config as X

# longest first; 3 worker processes (LightGBM alone is ~4 h of SHAP)
ORDER = ["lightgbm", "xgboost", "catboost", "ebm", "logistic_regression", "decision_tree"]


def _worker(model):
    import warnings
    warnings.filterwarnings("ignore")
    os.environ["XAI_KKBOX_THREADS"] = "3"
    from src.kkbox_model.tune import keep_awake
    keep_awake()
    from src.xai_kkbox import compute
    return compute.run_all(model)


def compute_all(models=None, workers=3):
    from src.kkbox_model.tune import keep_awake
    from src.xai_kkbox import core
    keep_awake()
    v = core.verified()
    core.design()
    models = models or ORDER
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, m): m for m in models}
        for f in as_completed(futs):
            m, secs = f.result()
            print(f"== {m} finished in {secs / 60:.1f} min", flush=True)
    (X.OUT / "compute_wall_time.json").write_text(json.dumps(
        {"wall_seconds": round(time.perf_counter() - t0, 1), "workers": workers, "models": models,
         "verified_before": {k: v[k] for k in ("inputs_verified", "frozen_artefacts_verified")}}, indent=2))


def verify():
    """Re-verify everything the phase read (pre-run manifest) + the frozen KKBox artefacts."""
    from src.kkbox_model import data as KD
    from src.kkbox_model import run as KR
    from src.utils.paths import PROJECT_ROOT
    man = PROJECT_ROOT / "outputs" / "reports" / "run_logs" / "xai_kkbox_pre_run_sha256.txt"
    bad = [p for h, p in (ln.split(" *", 1) for ln in man.read_text().splitlines() if ln.strip())
           if KD.sha256(PROJECT_ROOT / p) != h]
    res = {"manifest_files": sum(1 for ln in man.read_text().splitlines() if ln.strip()), "changed": bad,
           "frozen_artefacts_verified": KR.verify_frozen(), "inputs_verified": KR.verify_inputs(),
           "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (X.OUT / "verify_after.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if bad:
        raise SystemExit("frozen inputs changed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["design", "december", "analyse", "figures", "verify"])
    a = ap.parse_args()
    if a.stage == "design":
        from src.xai_kkbox import core
        print(json.dumps(core.design()["groups"], indent=1))
    elif a.stage == "december":
        from src.xai_kkbox import december
        december.main()
    elif a.stage == "analyse":
        from src.xai_kkbox import analysis
        analysis.main()
    elif a.stage == "figures":
        from src.xai_kkbox import figures
        figures.main()
    elif a.stage == "verify":
        verify()


if __name__ == "__main__":
    main()
