"""Grouped-CV hyperparameter tuning (Aug-Oct 2016 only), resumable.

Every trial is stored in an Optuna SQLite database (checkpoint); its fold PR-AUCs, early-stopping iterations,
wall time and full out-of-fold (OOF) prediction vector are saved, so an interrupted run resumes where it stopped
and the selected configuration's OOF predictions never need refitting. Only COMPLETE trials count toward the budget.
Note: after a resume, TPE proposals differ from an uninterrupted run (sampler state is not persisted).

Usage: python -m src.kkbox_model.tune <model> [<model> ...]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", str(8))

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src.kkbox_model import config as C  # noqa: E402
from src.kkbox_model import data as D  # noqa: E402
from src.kkbox_model import models as M  # noqa: E402

STUDY_DIR = C.OUT_METRICS / "studies"


def keep_awake():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def storage() -> str:
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(STUDY_DIR / 'optuna_kkbox.db').as_posix()}"


def tuning_index() -> pd.DataFrame:
    """Row index of the tuning data with the fold each row is validated in (saved once, reused everywhere)."""
    f = STUDY_DIR / "tuning_index.parquet"
    d = D.load("primary", "tune")
    idx = d[["msno", "cohort", C.TARGET]].copy()
    idx["fold"] = -1
    for k, (_, va) in enumerate(D.cv_folds(d)):
        idx.loc[va, "fold"] = k
    if f.exists():
        old = pd.read_parquet(f)
        if not old.equals(idx):
            raise RuntimeError("tuning index changed: folds or rows differ from the saved index")
    else:
        STUDY_DIR.mkdir(parents=True, exist_ok=True)
        idx.to_parquet(f, index=False)
    return idx


def cross_validate(model, params, X, y, groups, folds, strategy="none"):
    """OOF predictions + per-fold PR-AUC + early-stopping iterations for one configuration."""
    oof = np.full(len(y), np.nan)
    aps, iters, secs = [], [], []
    cat = [c for c in X.columns if c in C.CATEGORICAL]
    num = [c for c in X.columns if c not in C.CATEGORICAL]
    for tr, va in folds:
        fm = M.FittedModel(model, params, cat, num, strategy=strategy)
        fm.fit(X.iloc[tr], y[tr], groups=groups[tr])
        oof[va] = fm.predict_proba(X.iloc[va])
        aps.append(float(average_precision_score(y[va], oof[va])))
        iters.append(fm.info.get("best_iteration"))
        secs.append(fm.info["fit_seconds"])
    return oof, aps, iters, secs


def tune(model: str) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = D.load("primary", "tune")
    X, y = D.make_xy(d, "49", "raw")
    groups = d.msno.to_numpy()
    idx = tuning_index()
    folds = [(np.where(idx.fold != k)[0], np.where(idx.fold == k)[0]) for k in range(C.CV_FOLDS)]
    out = STUDY_DIR / model
    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=f"{model}__primary", storage=storage(), direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=C.SEED), load_if_exists=True)
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    budget = C.N_TRIALS[model]
    print(f"[{model}] {done}/{budget} trials already complete", flush=True)

    def objective(trial):
        params = M.suggest(trial, model)
        t0 = time.perf_counter()
        oof, aps, iters, secs = cross_validate(model, params, X, y, groups, folds)
        np.save(out / f"trial_{trial.number:03d}_oof.npy", oof)
        trial.set_user_attr("fold_pr_auc", aps)
        trial.set_user_attr("best_iterations", iters)
        trial.set_user_attr("fold_fit_seconds", secs)
        trial.set_user_attr("seconds", round(time.perf_counter() - t0, 1))
        trial.set_user_attr("oof_pr_auc_pooled", float(average_precision_score(y, oof)))
        print(f"[{model}] trial {trial.number}: mean fold PR-AUC {np.mean(aps):.4f} "
              f"(folds {', '.join(f'{a:.4f}' for a in aps)}) iters {iters} in {time.perf_counter() - t0:.0f} s  "
              f"{json.dumps(params)}", flush=True)
        return float(np.mean(aps))

    if budget - done > 0:
        study.optimize(objective, n_trials=budget - done)
    return export(model, study)


def export(model, study) -> dict:
    import optuna
    rows = []
    for t in study.trials:
        rows.append({"number": t.number, "state": t.state.name, "value": t.value, **{f"param_{k}": v for k, v in t.params.items()},
                     **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in t.user_attrs.items()}})
    pd.DataFrame(rows).to_csv(STUDY_DIR / f"{model}_trials.csv", index=False)
    best = study.best_trial
    rec = {"model": model, "study": study.study_name, "best_trial": best.number, "cv_pr_auc_mean": best.value,
           "fold_pr_auc": best.user_attrs["fold_pr_auc"], "best_iterations": best.user_attrs["best_iterations"],
           "params": best.params, "n_complete": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
           "n_failed": sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials),
           "budget": C.N_TRIALS[model],
           "tuning_seconds": float(sum(t.user_attrs.get("seconds", 0) for t in study.trials)),
           "oof_file": f"studies/{model}/trial_{best.number:03d}_oof.npy"}
    (STUDY_DIR / f"{model}_best.json").write_text(json.dumps(rec, indent=2))
    print(f"[{model}] best trial {best.number}: CV PR-AUC {best.value:.4f} {best.params}", flush=True)
    return rec


def main():
    keep_awake()
    for m in sys.argv[1:]:
        if m not in C.MODELS:
            raise SystemExit(f"unknown model {m}")
        tune(m)


if __name__ == "__main__":
    main()
