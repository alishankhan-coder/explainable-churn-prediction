"""Fixed settings and pre-registered decision rules for the corrected Telco pipeline.

The decision rules below were written BEFORE any validation result was produced (2026-11-11).
"""
from src.utils.paths import METRICS_DIR, MODELS_DIR

SEED = 42                     # split, CV folds, Optuna sampler, models, SMOTENC, bootstraps
VAL_SIZE = 0.20               # of the existing training split -> 64 / 16 / 20 overall
CV_FOLDS = 5
N_TRIALS = 30                 # identical Optuna budget for every model / variant / strategy
N_BOOT = 1000                 # bootstrap resamples on validation (CIs only)
TOP_PCT = 0.10                # "top 10% risk group"
CAL_BINS = 10                 # equal-width bins for ECE / calibration curves

MODELS = ["logistic_regression", "decision_tree", "xgboost", "lightgbm", "catboost", "ebm"]
VARIANTS = ["A_TotalCharges", "B_ChargesDeviation"]
STRATEGIES = ["none", "balanced", "smotenc"]
CALIBRATIONS = ["none", "sigmoid", "isotonic"]

OUT_MODELS = MODELS_DIR / "telco_corrected"
OUT_METRICS = METRICS_DIR / "telco_corrected"

# Hypothetical retention scenario (NOT causal; NOT tuned on any labels). Defaults keep the legacy
# offer cost and success rate; customer value follows plan section E (MonthlyCharges x horizon).
PROFIT_DEFAULTS = {"offer_cost": 20.0, "offer_success_rate": 0.15, "horizon_months": 12,
                   "target_pct": 0.10}
PROFIT_GRID = {"offer_cost": [10.0, 20.0, 50.0], "offer_success_rate": [0.05, 0.10, 0.15, 0.30],
               "horizon_months": [6, 12, 24], "target_pct": [0.05, 0.10, 0.20]}

DECISION_RULES = {
    "variant": "Mean validation PR-AUC across the six baseline (no weighting, uncalibrated) models; paired "
               "user-level bootstrap 95% CI of the mean difference (B - A). If the CI excludes 0, choose the "
               "better variant. If it includes 0 (no performance evidence either way), choose B for its "
               "lower collinearity (explanation stability), provided mean validation Brier of B is not worse "
               "by more than 0.002; otherwise choose A.",
    "imbalance": "Per model, highest validation PR-AUC among none / balanced / smotenc (each tuned separately "
                 "on the selected variant). Differences < 0.005 are ties, resolved toward the simpler "
                 "strategy (none < balanced < smotenc).",
    "calibration": "Per model, lowest validation Brier among none / sigmoid (Platt) / isotonic, each fitted on "
                   "out-of-fold training predictions. Differences < 0.001 are ties, resolved toward the simpler "
                   "method (none < sigmoid < isotonic).",
    "threshold": "F1-maximising threshold chosen on out-of-fold TRAINING predictions (after calibration), "
                 "then applied unchanged to validation.",
    "best_model": "Highest validation PR-AUC among the six final configurations; bootstrap 95% CIs reported. "
                  "Models whose CIs overlap the best are reported as statistically indistinguishable.",
}
