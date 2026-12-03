"""Tests for the corrected Telco pipeline (Step 5): split integrity, leakage, preprocessing,
feature variants, imbalance handling, calibration, profit, reproducibility."""
import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier

from src.telco_corrected import config as C
from src.telco_corrected import data as D
from src.telco_corrected import metrics as M
from src.telco_corrected import pipelines as P
from src.utils.paths import PROCESSED_DIR


@pytest.fixture(scope="module")
def splits():
    return D.load_splits(verify_legacy=True)


# split integrity / no leakage --------------------------------------------------------------------------
def test_split_sizes_and_stratification(splits):
    assert {k: len(v) for k, v in splits.items()} == {"train": 4507, "val": 1127, "test": 1409}
    n = sum(len(v) for v in splits.values())
    assert abs(len(splits["train"]) / n - 0.64) < 0.005 and abs(len(splits["val"]) / n - 0.16) < 0.005
    prev = [v.Churn.mean() for v in splits.values()]
    assert max(prev) - min(prev) < 0.002


def test_ids_disjoint(splits):
    ids = [set(v.customerID) for v in splits.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_train_val_is_legacy_train_and_test_unchanged(splits):
    cols = pd.read_csv(PROCESSED_DIR / "telco_train.csv").columns.tolist()
    legacy_tr = pd.read_csv(PROCESSED_DIR / "telco_train.csv")
    mine = pd.concat([splits["train"], splits["val"]])[cols]
    key = cols
    pd.testing.assert_frame_equal(mine.sort_values(key).reset_index(drop=True),
                                  legacy_tr.sort_values(key).reset_index(drop=True))
    pd.testing.assert_frame_equal(splits["test"][cols].reset_index(drop=True),
                                  pd.read_csv(PROCESSED_DIR / "telco_test.csv"))


def test_runner_never_scores_test_set():
    from src.telco_corrected import run_validation as R
    src = inspect.getsource(R)
    assert 'splits["test"]' not in src.replace('splits["train"], splits["val"]', "")
    assert "make_xy(test" not in src and "make_xy(splits" not in src
    params = set(inspect.signature(R.evaluate_config).parameters)
    assert params == {"model", "variant", "strategy", "train", "val"}


# feature variants -------------------------------------------------------------------------------------------
def test_feature_variants(splits):
    tr = splits["train"]
    Xa, ya = D.make_xy(tr, "A_TotalCharges")
    Xb, yb = D.make_xy(tr, "B_ChargesDeviation")
    assert "TotalCharges" in Xa and "ChargesDeviation" not in Xa
    assert "ChargesDeviation" in Xb and "TotalCharges" not in Xb
    assert list(Xa.columns[:-1]) == list(Xb.columns[:-1]) and (ya == yb).all()
    np.testing.assert_allclose(Xb.ChargesDeviation, tr.TotalCharges - tr.tenure * tr.MonthlyCharges)
    assert (Xb.ChargesDeviation[tr.tenure == 0] == 0).all()
    assert "Churn" not in Xa and "customerID" not in Xa
    with pytest.raises(ValueError):
        D.make_xy(tr, "C")


# preprocessing fitted on training data only -----------------------------------------------------------------
def test_preprocessing_learned_from_training_only(splits):
    Xtr, ytr = D.make_xy(splits["train"], "A_TotalCharges")
    Xva, _ = D.make_xy(splits["val"], "A_TotalCharges")
    cats, nums = D.feature_columns("A_TotalCharges")
    pipe = P.build_pipeline("logistic_regression", "none", {"C": 1.0}, cats, nums, 42).fit(Xtr, ytr)
    enc = pipe.named_steps["encode"].enc_
    assert [list(c) for c in enc.categories_] == D.category_levels(Xtr)
    scaler = pipe.named_steps["adapt"].ct_.named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, Xtr[nums].mean().to_numpy())
    p1 = pipe.predict_proba(Xva)[:, 1]
    weird = Xva.copy()
    weird["Contract"] = "Never-seen"                      # unseen category at predict time
    weird["MonthlyCharges"] = weird["MonthlyCharges"] * 100
    p2 = pipe.predict_proba(weird)[:, 1]
    assert len(p2) == len(Xva) and not np.allclose(p1, p2)
    np.testing.assert_allclose(pipe.named_steps["adapt"].ct_.named_transformers_["num"].mean_, scaler.mean_)


# imbalance handling ---------------------------------------------------------------------------------------------
class Spy(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.n_fit_, self.y_mean_ = len(X), float(np.mean(y))
        self.w_ = None if sample_weight is None else np.asarray(sample_weight)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.tile([0.7, 0.3], (len(X), 1))


def test_balanced_weights_and_none():
    X, y = np.zeros((10, 2)), np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    w = P.Weighted(Spy(), "balanced").fit(X, y).estimator_.w_
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())
    assert P.Weighted(Spy(), "none").fit(X, y).estimator_.w_ is None
    with pytest.raises(ValueError):
        P.Weighted(Spy(), "smote").fit(X, y)


def test_smotenc_only_in_fit_never_on_validation(splits, monkeypatch):
    Xtr, ytr = D.make_xy(splits["train"], "B_ChargesDeviation")
    Xva, _ = D.make_xy(splits["val"], "B_ChargesDeviation")
    cats, nums = D.feature_columns("B_ChargesDeviation")
    monkeypatch.setattr(P, "base_estimator", lambda *a, **k: Spy())
    pipe = P.build_pipeline("decision_tree", "smotenc", {}, cats, nums, 42).fit(Xtr, ytr)
    spy = pipe.named_steps["model"].estimator_
    assert spy.n_fit_ > len(Xtr) and spy.y_mean_ == pytest.approx(0.5)      # oversampled to balance
    assert pipe.predict_proba(Xva).shape == (len(Xva), 2)                   # validation not resampled
    pipe_none = P.build_pipeline("decision_tree", "none", {}, cats, nums, 42).fit(Xtr, ytr)
    assert pipe_none.named_steps["model"].estimator_.n_fit_ == len(Xtr)
    assert "smotenc" not in pipe_none.named_steps


# calibration ------------------------------------------------------------------------------------------------------
def test_calibrators():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, 5000) < true_p).astype(int)
    distorted = true_p ** 3                                     # systematically underestimates risk
    for m in ("sigmoid", "isotonic"):
        cal = M.Calibrator(m).fit(distorted, y)
        out = cal.transform(distorted)
        assert out.min() >= 0 and out.max() <= 1
        assert M.brier_score_loss(y, out) < M.brier_score_loss(y, distorted)
        assert np.all(np.diff(cal.transform(np.linspace(0, 1, 50))) >= -1e-12)   # monotone
    np.testing.assert_array_equal(M.Calibrator("none").fit(distorted, y).transform(distorted), distorted)
    with pytest.raises(ValueError):
        M.Calibrator("beta")


# metrics ----------------------------------------------------------------------------------------------------------
def test_ranking_metrics_hand_calculation():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .05])
    assert M.recall_at_top(y, p, 0.10) == pytest.approx(1 / 3)        # top 1 of 10
    assert M.precision_at_top(y, p, 0.30) == pytest.approx(2 / 3)
    t = M.best_f1_threshold(y, p)
    brute = max(np.unique(p), key=lambda th: M.f1_score(y, (p >= th).astype(int)))
    assert M.f1_score(y, (p >= t).astype(int)) == pytest.approx(M.f1_score(y, (p >= brute).astype(int)))
    assert M.ece(np.array([1, 0]), np.array([0.95, 0.05]), 10) == pytest.approx(0.05)


# profit --------------------------------------------------------------------------------------------------------------
def test_expected_value_hand_calculation():
    p = np.array([0.9, 0.2, 0.5, 0.1])
    v = np.array([1000.0, 100.0, 500.0, 200.0])
    r = M.expected_value_top(p, v, offer_success_rate=0.1, offer_cost=20.0, target_pct=0.5)
    # top 2: p=0.9 (90 - 20 = 70) and p=0.5 (25 - 20 = 5) -> 75
    assert r["k"] == 2 and r["ev_top"] == pytest.approx(75.0)
    ev_all = 0.9 * 0.1 * 1000 - 20 + 0.2 * 0.1 * 100 - 20 + 0.5 * 0.1 * 500 - 20 + 0.1 * 0.1 * 200 - 20
    assert r["ev_random_expected"] == pytest.approx(2 * ev_all / 4)
    lv = M.label_value_top(np.array([1, 0, 0, 1]), p, v, 0.1, 20.0, 0.5)
    assert lv["value_top"] == pytest.approx((0.1 * 1000 - 20) + (-20))


def test_legacy_profit_bug_fixed_value_depends_on_predictions():
    v = np.full(100, 500.0)
    a = M.expected_value_top(np.linspace(0, 1, 100), v, 0.15, 20.0, 0.10)
    b = M.expected_value_top(np.linspace(0, 0.5, 100), v, 0.15, 20.0, 0.10)
    assert a["k"] == b["k"] and a["ev_top"] != b["ev_top"]


def test_customer_value():
    np.testing.assert_allclose(M.customer_value([10.0, 50.0], 12), [120.0, 600.0])


# reproducibility -------------------------------------------------------------------------------------------------------
SMALL = {"logistic_regression": {"C": 1.0},
         "decision_tree": {"max_depth": 4, "min_samples_leaf": 5, "criterion": "gini", "ccp_alpha": 1e-4},
         "xgboost": {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1, "subsample": 0.8,
                     "colsample_bytree": 0.8, "min_child_weight": 1.0, "reg_lambda": 1.0},
         "lightgbm": {"n_estimators": 30, "num_leaves": 8, "learning_rate": 0.1, "min_child_samples": 20,
                      "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
         "catboost": {"iterations": 30, "depth": 3, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
         "ebm": {"learning_rate": 0.05, "interactions": 0, "max_leaves": 2, "min_samples_leaf": 4, "max_bins": 64}}


@pytest.mark.parametrize("model", C.MODELS)
@pytest.mark.parametrize("strategy", ["none", "balanced", "smotenc"])
def test_reproducible_all_models_and_strategies(splits, model, strategy):
    tr = splits["train"].iloc[:600]
    Xtr, ytr = D.make_xy(tr, "B_ChargesDeviation")
    Xva, _ = D.make_xy(splits["val"].iloc[:200], "B_ChargesDeviation")
    cats, nums = D.feature_columns("B_ChargesDeviation")
    p = [P.build_pipeline(model, strategy, SMALL[model], cats, nums, 42).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
         for _ in range(2)]
    np.testing.assert_array_equal(p[0], p[1])
    assert p[0].min() >= 0 and p[0].max() <= 1
