"""Fixed settings for the KKBox counterfactual phase (approved
2026-11-18). Written before any counterfactual was generated; nothing here is tuned on counterfactual results.

Interpretation of the action space (see features.py for the full feature classification):
  The model's "last_*" transaction features describe the user's CURRENT subscription set-up at the prediction date
  (renewal setting, payment channel, price paid for the current period). A counterfactual asks: "had the current
  subscription been set up differently, would the frozen model score the user below its threshold?" Everything that
  describes past behaviour (timing, counts, cancellation, listening) is immutable, and every aggregate that includes the
  current transaction is recomputed exactly from the change.
"""
from src.utils.paths import FIGURES_DIR, OUTPUTS_DIR

SEED = 42
MODELS = ["catboost", "ebm", "logistic_regression"]          # approved primary models (frozen final, Aug-Dec fit)

OUT = OUTPUTS_DIR / "cf" / "kkbox"
FIG = FIGURES_DIR / "cf_kkbox"

FORBIDDEN_METHOD = 41          # never proposed as a corrective action (approval constraint 3; December anomaly)
MIN_SUPPORT = 20               # a (method, auto-renew, plan days, list price[, amount paid]) set-up must occur in
                               # >= 20 development users to count as a supported real-world combination

# ---------------------------------------------------------------- configurations
#   C1 (primary): renewal set-up only: enable auto-renew and/or switch payment method (customer actions).
#   C2          : C1 + a discount on the current period's price, restricted to price points observed for the same plan
#                 (a service action with a cost).
CONFIGS = {
    "C1": {"groups": ["renewal", "payment"], "label": "renewal set-up (auto-renew, payment method)"},
    "C2": {"groups": ["renewal", "payment", "price"], "label": "renewal set-up + observed discount"},
}
ACTION_FEATURES = ["last_is_auto_renew", "last_payment_method", "last_amount_paid"]
GROUP_OF = {"last_is_auto_renew": "renewal", "last_payment_method": "payment", "last_amount_paid": "price"}

# ---------------------------------------------------------------- DiCE (as Telco Phase 5)
TOTAL_CFS = 5
RUNS = [("genetic", 0), ("genetic", 1), ("genetic", 2), ("random", 0)]   # (method, seed)
RANDOM_SAMPLE_SIZE = 1000
QUERY_TIMEOUT_S = 300
STOPPING_THRESHOLD = 0.5             # on the rescaled output (cf_telco.models.rescale)
P_CLIP = 1e-12
WORKERS = 6

# ---------------------------------------------------------------- sample
SAMPLE_N = 100
PILOT_N = 3

# ---------------------------------------------------------------- evaluation
KNN_K = 5
KNN_REF_N = 20000                    # = the XAI phase's development sample (design.json dev_sample_rows)
MARGIN_ROBUST = 0.05                 # probability distance below the threshold regarded as non-fragile
DATE_SHIFTS = [-3, 3]                # robustness: prediction date moved by +-3 days (timing features shifted coherently)
N_BOOT = 1000
