"""Fixed settings for the KKBox explanation phase. Written BEFORE any explanation was computed (2026-11-17);
nothing here is tuned on explanation results. Methodology follows src/xai_telco (Telco Phase 4), adapted to KKBox
(85,663 February users, 49 features incl. NaN-bearing numerics and a 24-level categorical).
"""
from src.utils.paths import FIGURES_DIR, OUTPUTS_DIR

SEED = 42
MODELS = ["catboost", "ebm", "logistic_regression", "xgboost", "lightgbm", "decision_tree"]
REFERENCE = "catboost"                       # primary reference model (approved)
PRIMARY = ["catboost", "ebm", "logistic_regression"]   # one boosted, one glass-box additive, one linear (as Telco)

OUT = OUTPUTS_DIR / "xai" / "kkbox"
FIG = FIGURES_DIR / "xai_kkbox"

# Output scales from one multi-output scoring function: p (the frozen model's churn probability; calibration is
# 'none' for every KKBox model, so raw = calibrated) and logit (native additive scale of LR, EBM, boosted trees).
SCALES = ["p", "logit"]
LOGIT_EPS = 1e-6

# ---------------------------------------------------------------- data roles (February 2017 = explanation population)
# SHAP background: simple random sample of the Aug-Dec 2016 development rows (the final models' fit data; no
# February rows or labels).
BACKGROUND_N = 100
# Global explanation sample: stratified by seen/unseen (seen = user present in Aug-Dec 2016), equal allocation,
# random within stratum; population-level aggregates use inverse-sampling-fraction weights.
GLOBAL_PER_STRATUM = 600
# Common local set (LIME, SHAP-LIME agreement, stability, local faithfulness): 30 users per seen/unseen x churn cell.
COMMON_PER_CELL = 30
# Development sample used for LIME's training statistics, donor pools and feature associations.
DEV_SAMPLE_N = 20_000

# ---------------------------------------------------------------- SHAP (model-agnostic, interventional, 49 features)
N_FEATURES = 49
SHAP_PERMUTATIONS = 16                                # antithetic permutation pairs per explained row (as Telco)
SHAP_MAX_EVALS = SHAP_PERMUTATIONS * (2 * N_FEATURES + 1)   # = 1,584
SHAP_BATCH = 400                                      # masks per model call (throughput only; no effect on values)

# ---------------------------------------------------------------- LIME (binned representation, see lime_kk.py)
LIME_NUM_SAMPLES = 5000
LIME_MAX_UNIQUE_AS_BINS = 6         # numeric features with <= 6 distinct values: one bin per value
# ---------------------------------------------------------------- stability
REPEATS = 10                        # SHAP explainer seeds, SHAP background bootstraps, LIME seeds
BOOT_GLOBAL = 200                   # stratified bootstrap of the global sample for global-ranking variability
TOP_K = 5
# ---------------------------------------------------------------- permutation importance (all February users)
PERM_REPEATS = 10                   # Telco used 30 on 1,409 rows; 85,663 rows give far smaller repeat variance
# ---------------------------------------------------------------- faithfulness (removal = replacement by Aug-Dec donor values)
FAITH_K = [1, 3, 5]
FAITH_DONORS = 30                   # donor draws per instance (local)
FAITH_GLOBAL_REPEATS = 5            # repeats over all February users (global)
FAITH_RANDOM_SETS = 50              # random size-matched feature sets (control)
N_BOOT = 1000

# ---------------------------------------------------------------- correlated feature groups
GROUP_THRESHOLD = 0.5               # average-linkage clustering of the association matrix, cut at association 0.5

# ---------------------------------------------------------------- December 2016 diagnostic (separate; never pooled)
DEC_PER_CELL = 60                   # December users per diagnostic cell (see december.py)
