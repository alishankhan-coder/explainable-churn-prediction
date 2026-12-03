"""Tests for the KKBox explanation phase (src/xai_kkbox). Unit tests run on small slices; tests on saved outputs
are skipped until the corresponding stage has produced them."""
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from src.kkbox_model import data as KD
from src.utils.paths import PROJECT_ROOT
from src.xai_kkbox import compute, core, lime_kk
from src.xai_kkbox import config as X

warnings.filterwarnings("ignore")


def _need(p):
    if not p.exists():
        pytest.skip(f"{p.name} not produced yet")


@pytest.fixture(scope="module")
def d():
    return core.datasets()


@pytest.fixture(scope="module")
def des():
    return core.design()


# ------------------------------------------------------------------------------------------ wrapper / data roles
def test_matrix_round_trip_and_wrapper_reproduces_frozen_predictions(d):
    Xf, _ = KD.make_xy(KD.load("primary", "test"))
    Z = core.to_Z(Xf.iloc[:3000])
    back = core.to_frame(Z)
    assert back.last_payment_method.dtype == Xf.last_payment_method.dtype
    pd.testing.assert_frame_equal(back, Xf.iloc[:3000].reset_index(drop=True), check_dtype=False)
    for m in X.MODELS:
        fm = core.load_model(m)
        assert np.array_equal(fm.p(Z), fm.calibrator.transform(fm.fm.predict_proba(Xf.iloc[:3000])))
        assert fm.calibrator.method == "none"                   # KKBox: no model calibrated -> p == raw


def test_design_roles(d, des):
    n_dev, n_feb = len(d["Z_dev"]), len(d["Z_feb"])
    assert len(des["background_rows_dev"]) == X.BACKGROUND_N and max(des["background_rows_dev"]) < n_dev
    common = np.array(des["common_rows_feb"])
    cells = pd.crosstab(d["feb_seen"][common], d["y_feb"][common])
    assert (cells.to_numpy() == X.COMMON_PER_CELL).all()
    glob = np.array(des["global_rows_feb"])
    assert d["feb_seen"][glob].sum() == X.GLOBAL_PER_STRATUM and (~d["feb_seen"][glob]).sum() == X.GLOBAL_PER_STRATUM
    assert core.global_weights(des).sum() == pytest.approx(n_feb)          # weights recover the population size
    assert set(common) | set(glob) == set(des["explained_rows_feb"])
    assert set(des["showcase_rows_feb"].values()) <= set(common)
    assert sorted(sum(des["groups"].values(), [])) == sorted(core.NAMES)    # groups partition the 49 features


def test_background_and_donors_come_from_development_rows_only(d):
    # development matrix = Aug-Dec 2016 (final models' fit data); no February rows
    assert set(np.unique(d["dev_cohort"])) == {201608, 201609, 201610, 201611, 201612}
    assert len(d["Z_dev"]) == len(KD.load("primary", "refit"))


# ------------------------------------------------------------------------------------------ SHAP correctness
def test_shap_additivity_and_exact_additive_models(d, des):
    bg = d["Z_dev"][des["background_rows_dev"]]
    Z = d["Z_feb"][des["common_rows_feb"][:2]]
    for m in ("ebm", "logistic_regression", "decision_tree"):
        fm = core.load_model(m)
        v, b = compute.shap_values(fm, Z, bg, 0)
        assert np.abs(v.sum(1) + b - fm.multi(Z)).max() < 1e-9               # local accuracy (both scales)
        if m == "ebm":   # antithetic permutation SHAP is exact for main + pairwise terms
            assert np.abs(compute.ebm_exact_interventional(fm, Z, bg) - v[:, :, 1]).max() < 1e-8
        if m == "logistic_regression":
            assert np.abs(compute.lr_exact(fm, Z, bg) - v[:, :, 1]).max() < 1e-3   # clip at |logit| 13.8 only


@pytest.mark.parametrize("model", ["logistic_regression", "ebm"])
def test_exact_matches_unclipped_permutation_shap(model, d, des):
    """Saved logit-scale SHAP uses logit(clip(p, 1e-6)); coalitions can exceed |13.8|, so exactness is tested on the
    model's unclipped decision function (EBM rows chosen where the saved clipped values differ most)."""
    import shap
    bg = d["Z_dev"][des["background_rows_dev"]]
    rows = des["common_rows_feb"][:2]
    f_sh = X.OUT / model / "native.npz"
    if model == "ebm" and f_sh.exists():
        sh = np.load(X.OUT / model / "shap_main.npz")
        diff = np.abs(np.load(f_sh)["values"] - sh["values"][:, :, 1]).max(1)
        rows = sh["rows"][np.argsort(-diff)[:2]]
    Z = d["Z_feb"][rows]
    fm = core.load_model(model)
    f = lambda Zm: fm.fm.est.decision_function(fm.fm.prep.transform(core.to_frame(Zm)))  # noqa: E731
    e = shap.explainers.Permutation(f, shap.maskers.Independent(bg, max_samples=len(bg)), seed=0)(
        Z, max_evals=X.SHAP_MAX_EVALS, batch_size=X.SHAP_BATCH, silent=True)
    exact = compute.lr_exact(fm, Z, bg) if model == "logistic_regression" else compute.ebm_exact_interventional(fm, Z, bg)
    assert np.abs(e.values - exact).max() < 1e-9


# ------------------------------------------------------------------------------------------ LIME adapter
def test_lime_binner_missing_bin_and_realistic_decoding(d, des):
    b, B = compute.binner()
    Zs = d["Z_dev"][des["dev_sample_rows"]]
    for j in range(len(core.NAMES)):
        nan = np.isnan(Zs[:, j])
        if nan.any():
            assert len(np.unique(B[nan, j])) == 1                            # every NaN in one "missing" bin
            assert not np.isin(B[nan, j], B[~nan, j]).any()                  # ... distinct from all value bins
    z = d["Z_feb"][des["common_rows_feb"][0]]
    code = b.transform(z[None, :])[0]
    rng = np.random.default_rng(0)
    S = np.vstack([code, B[:200]])
    out = b.decode(S, z, code, rng)
    assert np.array_equal(out[0], z, equal_nan=True)                          # instance reconstructed exactly
    for j in range(len(core.NAMES)):
        for i in range(1, len(out)):
            if S[i, j] == code[j]:
                assert (out[i, j] == z[j]) or (np.isnan(out[i, j]) and np.isnan(z[j]))
            else:                                                             # a real development value of that bin
                pool = b.pools[j][int(S[i, j])]
                assert np.isnan(out[i, j]) if np.isnan(pool).all() else np.isin(out[i, j], pool)


def test_lime_unknown_category_maps_to_other():
    b, _ = compute.binner()
    z = np.zeros(len(core.NAMES))
    z[0] = 99999
    assert b.transform(z[None, :])[0, 0] == len(b.levels[0])


def test_lime_explanation_is_seed_reproducible(d, des):
    b, B = compute.binner()
    fm = core.load_model("catboost")
    z = d["Z_feb"][des["common_rows_feb"][3]]
    w1 = lime_kk.explain(fm, b, lime_kk.explainer(b, B, 0), z, 1)[0]
    w2 = lime_kk.explain(fm, b, lime_kk.explainer(b, B, 0), z, 1)[0]
    assert np.allclose(w1, w2)


# ------------------------------------------------------------------------------------------ ranking metrics
def test_ranking_metrics():
    a = np.array([5, 4, 3, 2, 1, 0.5])
    assert core.topk_overlap(a, a, 3) == 1 and core.kendall_abs(a, a) == pytest.approx(1)
    assert core.topk_overlap(a, -a, 3) == 1 and core.sign_agreement(a, -a, 3) == 0


# ------------------------------------------------------------------------------------------ saved outputs
@pytest.mark.parametrize("model", X.MODELS)
def test_saved_shap_lime_native_outputs(model, des):
    f = X.OUT / model / "shap_stability.npz"
    _need(f)
    sh = np.load(X.OUT / model / "shap_main.npz")
    n = len(des["explained_rows_feb"])
    assert sh["values"].shape == (n, 49, 2) and np.array_equal(sh["rows"], des["explained_rows_feb"])
    assert np.abs(sh["values"].sum(1) + sh["base"] - sh["pred"]).max() < 1e-6   # observed max 4e-7 (EBM, logit)
    nat = np.load(X.OUT / model / "native.npz")["values"]
    if model in ("ebm", "logistic_regression"):     # exact except where coalitions hit the |logit| 13.8 clip
        assert np.median(np.abs(nat - sh["values"][:, :, 1])) < 1e-9
        assert np.abs(nat - sh["values"][:, :, 1]).max() < 0.05
    li = np.load(X.OUT / model / "lime_common.npz")
    assert li["runs"].shape == (X.REPEATS, len(des["common_rows_feb"]), 49)
    st = np.load(f)
    assert st["seed_runs"].shape == st["bg_runs"].shape == (X.REPEATS, len(des["common_rows_feb"]), 49, 2)
    fl = pd.read_csv(X.OUT / model / "faithfulness_local.csv")
    assert set(fl.method) >= {"shap_local", "lime_local", "shap_global", "perm_global", "random", "shap_top_group"}
    assert (fl[fl.method == "random"].groupby(["row", "k"]).size() == X.FAITH_RANDOM_SETS).all()


def test_december_diagnostic_is_separate(des):
    f = X.OUT / "december" / "december_cells_summary.csv"
    _need(f)
    assert len(pd.read_csv(f)) == 3
    # February outputs never contain December rows: every explained row indexes the February cohort
    assert max(des["explained_rows_feb"]) < len(KD.load("primary", "test"))


def test_frozen_inputs_unchanged_after_explanations():
    man = PROJECT_ROOT / "outputs" / "reports" / "run_logs" / "xai_kkbox_pre_run_sha256.txt"
    _need(man)
    lines = [ln.split(" *", 1) for ln in man.read_text().splitlines() if ln.strip()]
    assert len(lines) == 23
    for h, rel in lines:
        assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() == h, rel
    assert core.verified()["frozen_artefacts_verified"] == 13
