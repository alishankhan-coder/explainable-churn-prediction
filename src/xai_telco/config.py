"""Fixed settings for the Telco explainability experiments (Phase 4). Written BEFORE any explanation was computed
(2026-11-12). Nothing here is tuned on explanation results.
"""
from src.utils.paths import FIGURES_DIR, OUTPUTS_DIR

SEED = 42
MODELS = ["catboost", "ebm", "logistic_regression", "xgboost", "lightgbm", "decision_tree"]
PRIMARY = ["catboost", "ebm", "logistic_regression"]

OUT = OUTPUTS_DIR / "xai" / "telco"           # all numeric outputs (separate from model/metric outputs)
FIG = FIGURES_DIR / "xai_telco"

# Output scales produced by one multi-output scoring function (same permutations / samples for all scales):
#   p_raw  : the model's own predicted churn probability (PRIMARY scale for SHAP, LIME, faithfulness)
#   logit  : log-odds of p_raw (native additive scale of LR, EBM and the boosted models)
#   p_cal  : frozen calibrated probability (differs from p_raw only for CatBoost, Platt)
SCALES = ["p_raw", "logit", "p_cal"]
LOGIT_EPS = 1e-6

# Data roles
BACKGROUND_N = 100            # SHAP background: simple random sample of the training+validation rows (models' fit data)
COMMON_N = 100                # common local-explanation set: stratified random sample of TEST customers

# SHAP (model-agnostic interventional Shapley values over the 19 original features)
SHAP_MAX_EVALS = 16 * (2 * 19 + 1)   # = 624 -> 16 antithetic permutation pairs per explained row
# LIME
LIME_NUM_SAMPLES = 5000
LIME_DISCRETIZER = "quartile"
# Stability
REPEATS = 10                  # repeated explanation runs (seeds 0..9) for SHAP-seed, SHAP-background and LIME
BOOT_GLOBAL = 200             # bootstrap resamples of test rows for global-ranking variability
TOP_K = 5                     # top-k for overlap metrics (k = 3 also reported)
# Permutation importance
PERM_REPEATS = 30
PERM_METRIC = "average_precision"     # PR-AUC on the test set; ROC-AUC reported as secondary
# Faithfulness (feature removal = replacement by values from training+validation donor rows)
FAITH_K = [1, 3, 5]
FAITH_DONORS = 30             # donor draws per instance (local) ; 10 per row-level repeat (global)
FAITH_GLOBAL_REPEATS = 10
FAITH_RANDOM_SETS = 50        # random size-matched feature sets (control)
N_BOOT = 1000

# Correlated feature groups: average-linkage clustering of the association matrix (Cramer's V / correlation
# ratio / |Spearman|) on training+validation, cut at association 0.5. Computed in stage `design`.
GROUP_THRESHOLD = 0.5
