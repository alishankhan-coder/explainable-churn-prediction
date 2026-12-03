"""Tests for the KKBox counterfactual phase (src/cf_kkbox): feature roles, immutability, the forbidden payment method,
derived-feature consistency, feasibility, validity and reproducibility. Tests on saved outputs are skipped until the
stage that writes them has run."""
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from src.cf_kkbox import config as C
from src.cf_kkbox import enumeration as N
from src.cf_kkbox import evaluate as E
from src.cf_kkbox import features as F
from src.cf_kkbox import models as M
from src.utils.paths import PROJECT_ROOT
from src.xai_kkbox import core

warnings.filterwarnings("ignore")
IX = F.IX


def _need(p):
    if not p.exists():
        pytest.skip(f"{p.name} not produced yet")


@pytest.fixture(scope="module")
def d():
    return core.datasets()


@pytest.fixture(scope="module")
def users(d):
    """A fixed spread of February users: manual, auto-renew, cancelled, plus random others (seed 0)."""
    Z = d["Z_feb"]
    rng = np.random.default_rng(0)
    pick = []
    for mask in (Z[:, IX["last_txn_is_cancel"]] == 1,
                 (Z[:, IX["last_is_auto_renew"]] == 0) & (Z[:, IX["last_txn_is_cancel"]] == 0),
                 (Z[:, IX["last_is_auto_renew"]] == 1) & (Z[:, IX["last_txn_is_cancel"]] == 0),
                 Z[:, IX["last_payment_method"]] == C.FORBIDDEN_METHOD):
        pick += list(rng.choice(np.where(mask)[0], 15, replace=False))
    return [int(r) for r in pick]


# ------------------------------------------------------------------------------------------ feature roles
def test_classification_covers_all_features_and_required_immutables():
    T = F.classification()
    assert sorted(T.feature) == sorted(core.NAMES) and len(T) == 49
    imm = set(T[T.role == "immutable_history"].feature)
    assert {"days_since_last_txn", "days_to_expiry", "days_since_first_txn_365", "prior_lapses",
            "mean_renewal_gap"} <= imm                                         # constraint 1: timing
    assert "last_txn_is_cancel" in imm                                         # constraint 2
    assert set(F.LISTENING) <= imm and len(F.LISTENING) == 19                  # constraint 5: listening history
    assert set(T[T.role.str.startswith("actionable")].feature) == set(C.ACTION_FEATURES)


def test_derived_identities_hold_exactly_on_development_rows():
    Z = F.dev()
    nc = Z[Z[:, IX["last_txn_is_cancel"]] == 0]
    n = nc[:, IX["renewal_count_365"]]
    assert np.allclose(nc[:, IX["mean_amount_paid"]] * n, nc[:, IX["total_amount_paid"]], atol=1e-4)
    assert np.allclose(nc[:, IX["mean_discount"]], nc[:, IX["mean_list_price"]] - nc[:, IX["mean_amount_paid"]],
                       atol=1e-4)
    assert np.allclose(Z[:, IX["last_discount"]], Z[:, IX["last_list_price"]] - Z[:, IX["last_amount_paid"]])
    k = Z[:, IX["auto_renew_share"]] * Z[:, IX["txn_count_365"]]
    assert np.allclose(k, k.round(), atol=1e-6)


# ------------------------------------------------------------------------------------------ recomputation
def test_rebuild_identity_and_exact_price_propagation(d, users):
    for r in users:
        z0 = d["Z_feb"][r]
        z = F.rebuild(z0, *F.setup_of(z0))
        assert np.array_equal(z, z0, equal_nan=True)                           # unchanged set-up reproduces the row
        if not F.is_canceller(z0):
            a0 = z0[IX["last_amount_paid"]]
            z = F.rebuild(z0, z0[IX["last_is_auto_renew"]], z0[IX["last_payment_method"]], max(a0 - 50, 0))
            n = z0[IX["renewal_count_365"]]
            assert np.isclose(z[IX["mean_amount_paid"]] * n, z[IX["total_amount_paid"]])
            assert np.isclose(z[IX["last_discount"]], z[IX["last_list_price"]] - z[IX["last_amount_paid"]])
            assert np.isclose(z[IX["mean_discount"]], z[IX["mean_list_price"]] - z[IX["mean_amount_paid"]], atol=1e-6)
            assert z[IX["std_amount_paid"]] >= 0


def test_auto_renew_share_recomputed_coherently(d, users):
    for r in users:
        z0 = d["Z_feb"][r]
        if z0[IX["last_is_auto_renew"]] == 0:
            z = F.rebuild(z0, 1, z0[IX["last_payment_method"]], z0[IX["last_amount_paid"]])
            k = z[IX["auto_renew_share"]] * z0[IX["txn_count_365"]]
            assert np.isclose(k, round(k)) and 0 < z[IX["auto_renew_share"]] <= 1


# ------------------------------------------------------------------------------------------ action space rules
@pytest.mark.parametrize("config", list(C.CONFIGS))
def test_action_space_respects_every_constraint(d, users, config):
    for r in users:
        z0 = d["Z_feb"][r]
        S = F.scenarios(z0, config)
        assert tuple(S.iloc[0]) == F.setup_of(z0)                              # original first
        if F.is_canceller(z0):
            assert len(S) == 1                                                 # cancellation: nothing changes
        m0 = z0[IX["last_payment_method"]]
        assert not ((S.m == C.FORBIDDEN_METHOD) & (S.m != m0)).any()           # constraint 3
        assert (S.ar >= z0[IX["last_is_auto_renew"]]).all()                    # never disables auto-renew
        if "price" not in C.CONFIGS[config]["groups"]:
            assert (S.amt == z0[IX["last_amount_paid"]]).all()
        for s in S.itertuples():
            z = F.rebuild(z0, s.ar, s.m, s.amt)
            assert all(F.check(z, z0, config).values()), (r, s)


def test_checker_rejects_violations(d, users):
    r = next(u for u in users if d["Z_feb"][u][IX["last_is_auto_renew"]] == 0 and not F.is_canceller(d["Z_feb"][u])
             and d["Z_feb"][u][IX["last_payment_method"]] != C.FORBIDDEN_METHOD)
    z0 = d["Z_feb"][r]
    bad41 = F.rebuild(z0, 1, C.FORBIDDEN_METHOD, z0[IX["last_amount_paid"]])
    assert not F.check(bad41, z0, "C1")["no_forbidden_method_proposed"]
    hist = z0.copy()
    hist[IX["days_to_expiry"]] += 1
    assert not F.check(hist, z0, "C1")["immutable_unchanged"]
    listen = z0.copy()
    listen[IX["active_days_30"]] = 30
    assert not F.check(listen, z0, "C1")["immutable_unchanged"]
    incoherent = F.rebuild(z0, 1, z0[IX["last_payment_method"]], z0[IX["last_amount_paid"]])
    incoherent[IX["auto_renew_share"]] = z0[IX["auto_renew_share"]]           # derived feature left stale
    assert not F.check(incoherent, z0, "C1")["derived_consistent"]
    price = F.rebuild(z0, z0[IX["last_is_auto_renew"]], z0[IX["last_payment_method"]], 1.0)
    assert not F.check(price, z0, "C1")["only_config_groups"]                  # price change outside C2
    assert not F.check(price, z0, "C2")["price_discount_observed"]             # 1.0 is not an observed price point


def test_canceller_action_is_rejected(d, users):
    r = next(u for u in users if F.is_canceller(d["Z_feb"][u]))
    z0 = d["Z_feb"][r]
    z = z0.copy()
    z[IX["last_payment_method"]] = 40 if z0[IX["last_payment_method"]] != 40 else 37
    assert not F.check(z, z0, "C1")["cancellation_no_action"]


# ------------------------------------------------------------------------------------------ validity / wrapper
def test_wrapper_scores_feasible_rows_exactly_and_blocks_infeasible(d, users):
    r = next(u for u in users if len(F.scenarios(d["Z_feb"][u], "C1")) > 1)
    z0 = d["Z_feb"][r]
    w = M.DiceWrapper("catboost")
    w.set_query(z0, "C1")
    S = F.scenarios(z0, "C1")
    X = pd.DataFrame({f: [M.fmt(v) for v in S[c]] for f, c in zip(C.ACTION_FEATURES, ["ar", "m", "amt"])})
    assert np.array_equal(w.p_dec(X), M.p_rows("catboost", F.rebuild_many(z0, S)))
    X41 = pd.DataFrame([{"last_is_auto_renew": "1", "last_payment_method": "41",
                         "last_amount_paid": M.fmt(z0[IX["last_amount_paid"]])}])
    if z0[IX["last_payment_method"]] != 41:
        assert w.p_dec(X41)[0] == 1.0                                          # method 41 never valid in the search


def test_enumeration_validity_matches_frozen_threshold(d, users):
    r = next(u for u in users if len(F.scenarios(d["Z_feb"][u], "C2")) > 1)
    T = N.score_user(r, d["Z_feb"][r], "C2")
    for m in C.MODELS:
        t = M.load(m).threshold
        assert ((T[f"p__{m}"] < t) & (T.n_groups > 0)).equals(T[f"valid__{m}"])
        assert not (T[f"minimal__{m}"] & ~T[f"valid__{m}"]).any()


def test_timing_shift_moves_timing_coherently(d, users):
    Z = d["Z_feb"][users[:5]]
    S = N.timing_shift(Z, 3)
    j, k = IX["days_since_last_txn"], IX["days_to_expiry"]
    assert np.all((S[:, j] - Z[:, j] == 3) | (S[:, j] == 364))
    assert np.all((S[:, k] >= 1) & (S[:, k] <= 31))


def test_gower_distance_basic_properties(d):
    z = d["Z_feb"][0]
    assert E.gower(z[None, :], z)[0] == 0
    z2 = z.copy()
    z2[IX["last_payment_method"]] = z[IX["last_payment_method"]] + 1
    assert np.isclose(E.gower(z2[None, :], z)[0], 1 / 49)


# ------------------------------------------------------------------------------------------ reproducibility
def test_dice_query_is_reproducible():
    from src.cf_kkbox import design as D
    from src.cf_kkbox import generate as G
    r = D.design()["pilot_feb_rows"][0]
    t = {"model": "logistic_regression", "config": "C1", "method": "random", "seed": 0, "row": r}
    a, b = G.run_query(t), G.run_query(t)
    assert a["status"] == b["status"] and a["cfs"] == b["cfs"]


def test_dice_fix_is_identical_except_for_the_crash_case():
    import random
    from src.cf_kkbox.dice_fix import _RandomShim
    sh = _RandomShim()
    random.seed(7)
    a = [random.randrange(n) for n in (5, 3, 9, 2, 7)] + [random.random()]
    random.seed(7)
    b = [sh.randrange(n) for n in (5, 3, 9, 2, 7)] + [sh.random()]
    assert a == b                                                             # same stream when n >= 1
    assert sh.randrange(0) == 0                                               # the original raises ValueError here


def test_genetic_query_with_tiny_action_space_does_not_crash(d):
    from src.cf_kkbox import generate as G
    f = C.OUT / "enumeration" / "summary_approved.csv"
    _need(f)
    S = pd.read_csv(f)
    S = S[(S.config == "C1") & (S.model == "catboost") & S.solution_exists].sort_values("n_space")
    r = int(S.feb_row.iloc[0])                                                # smallest solvable action space
    rec = G.run_query({"model": "catboost", "config": "C1", "method": "genetic", "seed": 0, "row": r})
    assert rec["status"] == "returned", rec.get("error")


# ------------------------------------------------------------------------------------------ saved outputs
def test_design_uses_only_flagged_users_and_fixed_sample(d):
    f = C.OUT / "design.json"
    _need(f)
    des = json.loads(f.read_text())
    el = np.array(des["eligible_feb_rows"])
    for m in C.MODELS:
        assert (M.p_rows(m, d["Z_feb"][el]) >= M.load(m).threshold).all()
    assert len(des["sample_feb_rows"]) == C.SAMPLE_N and set(des["sample_feb_rows"]) <= set(el)
    assert all(not F.is_canceller(d["Z_feb"][r]) for r in des["pilot_feb_rows"])


def test_saved_counterfactuals_are_feasible_and_never_propose_41():
    f = C.OUT / "full" / "counterfactuals.csv"
    _need(f)
    Cf = pd.read_csv(f)
    rules = [c for c in Cf.columns if c.startswith("rule__")]
    assert Cf[rules].all().all() and Cf.feasible.all()
    assert not Cf.proposal.str.contains(f"last_payment_method={C.FORBIDDEN_METHOD}").any()
    assert Cf[Cf.valid].in_enumerated_space.all()                              # DiCE never beats the enumeration
    Q = pd.read_csv(C.OUT / "full" / "queries.csv")
    assert len(Q) == C.SAMPLE_N * len(C.MODELS) * len(C.CONFIGS) * len(C.RUNS)  # every query kept


def test_enumeration_summary_consistent_with_scenarios():
    f = C.OUT / "enumeration" / "scenarios_approved.parquet"
    _need(f)
    T = pd.read_parquet(f)
    S = pd.read_csv(C.OUT / "enumeration" / "summary_approved.csv")
    for m in C.MODELS:
        a = T.groupby(["feb_row", "config"])[f"valid__{m}"].any()
        b = S[S.model == m].set_index(["feb_row", "config"]).solution_exists
        assert a.reindex(b.index).eq(b).all()
    assert not T.proposes_forbidden.any()


def test_protected_files_unchanged():
    man = PROJECT_ROOT / "outputs" / "reports" / "run_logs" / "cf_kkbox_pre_run_sha256.txt"
    _need(man)
    for ln in man.read_text().splitlines():
        if ln.strip():
            h, rel = ln.split(" *", 1)
            assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() == h, rel
