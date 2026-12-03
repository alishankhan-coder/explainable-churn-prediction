"""Fixed settings for Phase 5 (approved 2026-11-15, decisions D5.1-D5.6). Written before any counterfactual was generated.
Nothing here is tuned on counterfactual results."""
from src.utils.paths import FIGURES_DIR, OUTPUTS_DIR

SEED = 42
MODELS = ["catboost", "ebm", "logistic_regression"]          # the three primary frozen models

OUT = OUTPUTS_DIR / "cf" / "telco"
FIG = FIGURES_DIR / "cf_telco"

# ---------------------------------------------------------------- feature roles (approved)
IMMUTABLE = ["tenure", "SeniorCitizen", "gender", "Partner", "Dependents",
             "InternetService", "PhoneService", "MultipleLines", "PaperlessBilling"]
# customerID and TotalCharges are not model inputs; they are carried alongside and never changed.
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
DERIVED = ["MonthlyCharges", "ChargesDeviation"]
CONTINUOUS = ["tenure", "MonthlyCharges", "ChargesDeviation"]

CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]      # upgrades only
CHEQUE = ["Electronic check", "Mailed check"]
AUTOMATIC = ["Bank transfer (automatic)", "Credit card (automatic)"]

# ---------------------------------------------------------------- configurations
#   cd_rule "fixed": ChargesDeviation keeps its original value (history unchanged)            [D5.1 primary]
#   cd_rule "recompute": TotalCharges kept, ChargesDeviation = TotalCharges - tenure*MonthlyCharges_new [sensitivity]
CONFIGS = {
    "C1": {"mutable": ["Contract", "PaymentMethod"] + ADDONS, "cd_rule": "fixed",
           "label": "all approved mutable features"},
    "C2": {"mutable": ["PaymentMethod"] + ADDONS, "cd_rule": "fixed", "label": "Contract fixed"},
    "S1": {"mutable": ["Contract", "PaymentMethod"] + ADDONS, "cd_rule": "recompute",
           "label": "sensitivity: as C1, ChargesDeviation recomputed"},
}

# ---------------------------------------------------------------- DiCE
TOTAL_CFS = 5
RUNS = [("genetic", 0), ("genetic", 1), ("genetic", 2), ("random", 0)]   # (method, seed)
RANDOM_SAMPLE_SIZE = 1000            # dice_ml default for method="random"
QUERY_TIMEOUT_S = 300
STOPPING_THRESHOLD = 0.5             # on the rescaled output; see models.rescale
P_CLIP = 1e-12

# ---------------------------------------------------------------- sample
SAMPLE_N = 100
PILOT_N = 3

# ---------------------------------------------------------------- evaluation
KNN_K = 5
SUPPORT_TENURE_WINDOW = 3            # contract x tenure support: same Contract, |tenure diff| <= 3
PROFILE_TENURE_WINDOW = 6            # profile support: same Contract, InternetService, PaymentMethod, |tenure diff| <= 6
MIN_SUPPORT = 10                     # realistic-candidate rule (pre-specified)
MARGIN_ROBUST = 0.05                 # threshold distance regarded as non-fragile
N_BOOT = 1000
