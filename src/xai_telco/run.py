"""Phase 4 orchestrator. Usage (from the project root):
  python -m src.xai_telco.run --stage design      # fixes data roles and correlated groups (before any explanation)
  python -m src.xai_telco.run --stage compute     # all per-model computations, one process per model (resumable)
  python -m src.xai_telco.run --stage analyse     # agreement / stability / faithfulness tables
  python -m src.xai_telco.run --stage figures
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

from src.xai_telco import config as X  # noqa: E402


def _worker(model):
    import warnings
    warnings.filterwarnings("ignore")
    from src.xai_telco import compute
    return compute.run_all(model)


def compute_all(models, workers):
    from src.xai_telco import core
    core.design()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, m): m for m in models}
        for f in as_completed(futs):
            m, secs = f.result()
            print(f"== {m} finished in {secs / 60:.1f} min", flush=True)
    (X.OUT / "compute_wall_time.json").write_text(json.dumps(
        {"wall_seconds": round(time.perf_counter() - t0, 1), "workers": workers, "models": models}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["design", "compute", "analyse", "figures"])
    ap.add_argument("--models", nargs="*", default=X.MODELS)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "design":
        from src.xai_telco import core
        print(json.dumps(core.design()["groups"], indent=1))
    elif a.stage == "compute":
        compute_all(a.models, a.workers)
    elif a.stage == "analyse":
        from src.xai_telco import analysis
        analysis.main()
    elif a.stage == "figures":
        from src.xai_telco import figures
        figures.main()


if __name__ == "__main__":
    main()
