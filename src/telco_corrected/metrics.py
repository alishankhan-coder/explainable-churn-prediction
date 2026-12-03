"""Evaluation metrics, calibration and the corrected retention-value scenario.

Retention value is a HYPOTHETICAL expected-value scenario under stated assumptions. It is not an
estimate of causal retention impact (no offers or responses are observed in the data).
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

EPS = 1e-6


# --------------------------------------------------------------------------- ranking / classification
def top_k_index(p, pct: float) -> np.ndarray:
    """Indices of the ceil(pct * n) highest-risk rows; ties broken by row order (stable, deterministic)."""
    p = np.asarray(p, dtype=float)
    k = max(1, int(np.ceil(pct * len(p))))
    return np.argsort(-p, kind="stable")[:k]


def recall_at_top(y, p, pct: float) -> float:
    y = np.asarray(y)
    return float(y[top_k_index(p, pct)].sum() / max(1, y.sum()))


def precision_at_top(y, p, pct: float) -> float:
    return float(np.asarray(y)[top_k_index(p, pct)].mean())


def best_f1_threshold(y, p) -> float:
    """Threshold maximising F1 (searched over the distinct predicted values)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    f1 = 2 * tp / (k + ys.sum())
    last = np.r_[ps[1:] != ps[:-1], True]           # only cut between distinct values
    j = np.argmax(np.where(last, f1, -1))
    return float(ps[j])


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error, equal-width bins on [0, 1]."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def calibration_curve(y, p, bins: int = 10):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = [(b, p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum())) for b in range(bins) if (idx == b).any()]
    return np.array(rows)


def evaluate(y, p, threshold: float, top_pct: float = 0.10, bins: int = 10) -> dict:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "f1": f1_score(y, (p >= threshold).astype(int), zero_division=0), "threshold": threshold,
            "recall_top10": recall_at_top(y, p, top_pct), "precision_top10": precision_at_top(y, p, top_pct),
            "brier": brier_score_loss(y, p), "ece": ece(y, p, bins), "mean_pred": float(p.mean()),
            "prevalence": float(y.mean())}


def bootstrap_ci(y, p, fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_diff(y, pa_list, pb_list, fn, n_boot: int = 1000, seed: int = 42):
    """Mean over models of fn(B) - fn(A), on the same resampled rows; returns (mean, lo, hi)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    point = np.mean([fn(y, b) - fn(y, a) for a, b in zip(pa_list, pb_list)])
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(np.mean([fn(y[i], np.asarray(b)[i]) - fn(y[i], np.asarray(a)[i])
                              for a, b in zip(pa_list, pb_list)]))
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# --------------------------------------------------------------------------- calibration
class Calibrator:
    """Post-hoc calibration fitted on out-of-fold TRAINING predictions only.
    method: 'none' | 'sigmoid' (Platt: logistic regression on the logit) | 'isotonic'."""

    def __init__(self, method: str = "none"):
        if method not in ("none", "sigmoid", "isotonic"):
            raise ValueError(method)
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p_oof, y):
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p_oof), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_oof, y)
        return self

    def transform(self, p):
        if self.method == "none":
            return np.asarray(p, dtype=float)
        if self.method == "sigmoid":
            return self.model_.predict_proba(self._logit(p))[:, 1]
        return self.model_.predict(np.asarray(p, dtype=float))


# --------------------------------------------------------------------------- retention value
def customer_value(monthly_charges, horizon_months: float) -> np.ndarray:
    """Hypothetical value of retaining a customer: MonthlyCharges x horizon (plan section E)."""
    return np.asarray(monthly_charges, dtype=float) * horizon_months


def expected_value_top(p, value, offer_success_rate: float, offer_cost: float, target_pct: float) -> dict:
    """Model-based expected value of targeting the top-q% by risk vs random targeting of the same size.
    EV_i = p_i * s * V_i - c;  EV(S) = sum over targeted customers.
    Random targeting: expectation over a uniformly random subset of size k = k * mean_i(EV_i).
    Depends on p (unlike the legacy constant) and needs calibrated p to be meaningful."""
    p, value = np.asarray(p, dtype=float), np.asarray(value, dtype=float)
    ev_i = p * offer_success_rate * value - offer_cost
    idx = top_k_index(p, target_pct)
    k = len(idx)
    return {"k": k, "ev_top": float(ev_i[idx].sum()), "ev_random_expected": float(k * ev_i.mean()),
            "ev_uplift_vs_random": float(ev_i[idx].sum() - k * ev_i.mean())}


def label_value_top(y, p, value, offer_success_rate: float, offer_cost: float, target_pct: float) -> dict:
    """Label-based hypothetical value (ex post): s * sum(y_i V_i) - c * k for the top-q% by risk,
    and its expectation under random targeting. Uses observed labels: report only, never for tuning."""
    y, value = np.asarray(y, dtype=float), np.asarray(value, dtype=float)
    v_i = offer_success_rate * y * value - offer_cost
    idx = top_k_index(p, target_pct)
    k = len(idx)
    return {"k": k, "value_top": float(v_i[idx].sum()), "value_random_expected": float(k * v_i.mean())}
