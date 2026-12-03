"""Guards for the one-time final test stage of the corrected Telco pipeline (run_test.py).
These tests only READ the frozen configuration and saved outputs; they never re-score the test set."""
import inspect
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.telco_corrected import config as C
from src.telco_corrected import data as D
from src.telco_corrected import metrics as M
from src.telco_corrected import run_test as T

needs_freeze = pytest.mark.skipif(not T.FROZEN.exists(), reason="final configuration not frozen yet")
needs_test = pytest.mark.skipif(not T.TEST_PRED.exists(), reason="test set not scored yet")


def test_test_set_only_loaded_in_score_stage():
    for fn in (T.freeze, T.refit):
        src = inspect.getsource(fn)
        assert "load_splits(" not in src and "_train_val()" in src and "make_xy(test" not in src
        assert 'splits["test"]' not in src
    assert 'splits["test"]' in inspect.getsource(T.score_test)


def test_score_stage_verifies_freeze_and_refuses_rescoring():
    src = inspect.getsource(T.score_test)
    assert src.index("verify_freeze()") < src.index("load_splits")
    assert "TEST_PRED.exists()" in src and "SystemExit" in src


@needs_freeze
def test_freeze_hashes_match():
    fz = T.verify_freeze()
    assert set(fz["models"]) == set(C.MODELS)
    assert fz["variant"] == "B_ChargesDeviation"


@needs_freeze
def test_frozen_thresholds_and_calibrators_come_from_training_oof():
    fz = T.verify_freeze()
    cals = joblib.load(T.FROZEN_CAL)
    train = D.load_splits(verify_legacy=False)["train"]
    _, ytr = D.make_xy(train, fz["variant"])
    for m, e in fz["models"].items():
        saved = joblib.load(C.OUT_MODELS / f"{m}__{fz['variant']}__{e['strategy']}__seed{C.SEED}.joblib")
        oof = saved["oof_train"]
        assert len(oof) == len(ytr) == 4507
        assert M.best_f1_threshold(ytr, cals[m].transform(oof)) == pytest.approx(e["threshold"], abs=1e-12)
        assert cals[m].method == e["calibration"]
    assert fz["models"]["catboost"]["calibration"] == "sigmoid"
    assert all(fz["models"][m]["calibration"] == "none" for m in C.MODELS if m != "catboost")


@needs_freeze
def test_refit_models_saved_separately_and_linked_to_freeze():
    fz = T.verify_freeze()
    for m, e in fz["models"].items():
        f = T.model_file(m, fz["variant"], e["strategy"])
        assert f.parent.name == "final" and f.exists()
        meta = joblib.load(f)
        assert meta["fitted_on"].startswith("training + validation splits (5634")
        assert meta["frozen_configuration_sha256"] == T.sha256(T.FROZEN)


@needs_test
def test_predictions_consistent_with_frozen_calibration_and_split():
    fz = T.verify_freeze()
    P = pd.read_parquet(T.TEST_PRED)
    splits = D.load_splits(verify_legacy=False)
    assert list(P.customerID) == list(splits["test"].customerID)
    assert len(P) == 1409 and int(P.y.sum()) == 374
    cals = joblib.load(T.FROZEN_CAL)
    for m in fz["models"]:
        np.testing.assert_allclose(P[f"p__{m}"], cals[m].transform(P[f"raw__{m}"]))
    log = json.loads((T.TEST_DIR / "test_scoring_log.json").read_text())
    assert log["customer_overlap_with_train_val"] == 0
    assert log["frozen_configuration_sha256"] == T.sha256(T.FROZEN)


@needs_test
def test_reported_metrics_reproduce_from_predictions():
    fz = T.verify_freeze()
    P = pd.read_parquet(T.TEST_PRED)
    res = pd.read_csv(T.TEST_DIR / "test_final_metrics.csv").set_index("model")
    for m, e in fz["models"].items():
        p = P[f"p__{m}"].to_numpy()
        assert M.average_precision_score(P.y, p) == pytest.approx(res.loc[m, "pr_auc"])
        assert res.loc[m, ["tp", "fp", "fn", "tn"]].sum() == 1409
        assert res.loc[m, "tp"] == int(((p >= e["threshold"]) & (P.y == 1)).sum())
        assert res.loc[m, "pr_auc_lo"] <= res.loc[m, "pr_auc"] <= res.loc[m, "pr_auc_hi"]
