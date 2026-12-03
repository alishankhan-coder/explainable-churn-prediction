"""Tests for the Phase 4 explainability code (src/xai_telco). Output-dependent tests skip until the run exists."""
import numpy as np
import pytest

from src.xai_telco import config as X
from src.xai_telco import core

has = lambda m, f: (X.OUT / m / f).exists()  # noqa: E731


# ranking metrics ---------------------------------------------------------------------------------------------
def test_topk_overlap_and_sign_agreement_hand_cases():
    a = np.array([5, -4, 3, 0.1, 0.2])
    b = np.array([-5, 4, 0.1, 3, 0.2])
    assert core.topk_overlap(a, b, 2) == 1.0
    assert core.topk_overlap(a, b, 3) == pytest.approx(2 / 3)
    assert core.sign_agreement(a, b, 2) == 0.0          # same features, opposite signs
    assert core.sign_agreement(a, a, 3) == 1.0
    assert core.kendall_abs(a, a) == pytest.approx(1.0)
    assert core.kendall_abs(a, -a) == pytest.approx(1.0)  # rankings use absolute attributions


def test_pairwise_mean():
    rows = [np.array([3, 2, 1]), np.array([3, 2, 1]), np.array([1, 2, 3])]
    assert core.pairwise(rows, lambda x, y: core.topk_overlap(x, y, 1)) == pytest.approx(1 / 3)


# common feature space ----------------------------------------------------------------------------------------
def test_encoded_space_reproduces_frozen_pipelines():
    d = core.datasets()
    for m in X.MODELS:
        fm = core.load_model(m)
        np.testing.assert_allclose(fm.p_raw(d["Z_test"]), fm.pipe.predict_proba(d["X_test"])[:, 1])
        mult = fm.multi(d["Z_test"][:50])
        np.testing.assert_allclose(mult[:, 2], fm.calibrator.transform(mult[:, 0]))
        if m != "catboost":
            np.testing.assert_allclose(mult[:, 2], mult[:, 0])   # only CatBoost is calibrated


def test_design_fixed_and_groups():
    des = core.design()
    assert len(des["common_test_rows"]) == X.COMMON_N and len(des["background_rows_trainval"]) == X.BACKGROUND_N
    assert set(des["showcase_test_rows"].values()) <= set(des["common_test_rows"])
    g = des["groups"]
    assert sorted(g["grp_contract_tenure"]) == ["Contract", "tenure"]
    assert sorted(g["grp_phone"]) == ["MultipleLines", "PhoneService"]
    assert "InternetService" in g["grp_internet_services_charges"]
    assert sorted(f for fs in g.values() for f in fs) == sorted(core.feature_names())


def test_donor_masking_view_assignment():
    big = np.zeros((6, 4))
    donors = np.arange(12, dtype=float).reshape(3, 4) + 1
    blk = slice(3, 6)
    big[blk, :][:, [1, 3]] = donors[:, [1, 3]]
    assert (big[:3] == 0).all() and (big[3:, [0, 2]] == 0).all()
    np.testing.assert_array_equal(big[3:, [1, 3]], donors[:, [1, 3]])


def test_shap_deterministic_and_additive_small():
    from src.xai_telco import compute
    d, des = core.datasets(), core.design()
    bg = d["Z_trv"][des["background_rows_trainval"]]
    fm = core.load_model("logistic_regression")
    v1, b1 = compute.shap_values(fm, d["Z_test"][:3], bg, 7)
    v2, _ = compute.shap_values(fm, d["Z_test"][:3], bg, 7)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_allclose(v1.sum(1) + b1, fm.multi(d["Z_test"][:3]), atol=1e-10)


def test_lime_seeded_reproducible():
    from src.xai_telco import compute
    d = core.datasets()
    fm = core.load_model("decision_tree")
    w1, _ = compute.lime_run(fm.proba2, d["Z_test"][:1], seed=3)
    w2, _ = compute.lime_run(fm.proba2, d["Z_test"][:1], seed=3)
    np.testing.assert_array_equal(w1, w2)


# saved outputs -----------------------------------------------------------------------------------------------
# Known shap 0.54 behaviour: shap.maskers.Independent/Tabular.invariants() uses np.isclose (not ==) to decide that
# a feature cannot change a background row, and then skips re-evaluating the model. When a test value is
# float-near but not equal to a background value (e.g. ChargesDeviation -9.150000000000091 vs -9.149999999999636)
# and the model splits between them, the permutation estimate loses exactness on that row only. Such rows are
# identified independently of the results; elsewhere exactness is required.
NEAR_TOL = 1e-4          # bound for affected rows (observed max 2.8e-5 logit, EBM test row 500)


def near_equal_rows():
    d, des = core.datasets(), core.design()
    bg, Z = d["Z_trv"][des["background_rows_trainval"]], d["Z_test"]
    near = np.isclose(Z[:, None, :], bg[None, :, :]) & (Z[:, None, :] != bg[None, :, :])
    return near.any(axis=(1, 2))


def test_near_equal_rows_mechanism_is_real():
    """The excluded rows really are the isclose-but-unequal case (guards against the exemption growing silently)."""
    rows = np.where(near_equal_rows())[0]
    assert 0 < len(rows) < 0.05 * len(core.datasets()["Z_test"])
    j = core.feature_names().index("ChargesDeviation")
    assert 500 in rows and core.datasets()["Z_test"][500, j] == pytest.approx(-9.15)


@pytest.mark.parametrize("model", X.MODELS)
def test_saved_shap_additive(model):
    if not has(model, "shap_test.npz"):
        pytest.skip("not computed")
    z = np.load(X.OUT / model / "shap_test.npz")
    resid = np.abs(z["values"].sum(1) + z["base"] - z["pred"])
    near = near_equal_rows()
    assert resid[~near].max() <= 1e-9
    assert resid[near].max() <= NEAR_TOL


@pytest.mark.parametrize("model", ["ebm", "logistic_regression"])
def test_model_agnostic_shap_equals_exact_attributions_for_additive_models(model):
    """For additive models (EBM without interactions; LR) interventional SHAP on the log-odds scale is known in
    closed form; the permutation estimate must match it."""
    if not (has(model, "shap_test.npz") and has(model, "native.npz")):
        pytest.skip("not computed")
    s = np.load(X.OUT / model / "shap_test.npz")["values"][:, :, 1]
    n = np.load(X.OUT / model / "native.npz")["values"]
    near = near_equal_rows()
    np.testing.assert_allclose(s[~near], n[~near], atol=1e-8)
    np.testing.assert_allclose(s[near], n[near], atol=NEAR_TOL)
