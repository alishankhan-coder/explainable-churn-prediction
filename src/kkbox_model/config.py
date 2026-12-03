"""Fixed settings and pre-registered decision rules for KKBox modelling.

Written BEFORE any KKBox model was fitted or any KKBox metric was computed (2026-11-16). The design follows the
approved plan (phase_1_implementation_plan.md section B3/D/E), the Step-4 decisions D4.1-D4.9
(kkbox_feature_report.md section 11) and the execution instruction of 2026-11-16.
"""
from src.features import kkbox_features as KF
from src.utils.paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, PROJECT_ROOT

SEED = 42
CV_FOLDS = 3                      # StratifiedGroupKFold, groups = msno, on the Aug-Oct tuning cohorts ONLY
ES_INNER_FRACTION = 0.10          # grouped inner hold-out (share of training-fold users) for early stopping
ES_ROUNDS = 50
MAX_ITER = {"xgboost": 2000, "lightgbm": 2000, "catboost": 1500}   # upper bounds; early stopping picks the count
N_TRIALS = {"logistic_regression": 15, "decision_tree": 15, "xgboost": 20, "lightgbm": 20, "catboost": 15,
            "ebm": 10}
N_THREADS = 8                     # 8 logical CPUs; models are run one at a time
N_BOOT = 1000
TOP_PCT = 0.10
CAL_BINS = 10

MODELS = ["logistic_regression", "decision_tree", "xgboost", "lightgbm", "catboost", "ebm"]
LABEL = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "ebm": "EBM"}

TABLES = {"primary": PROJECT_ROOT / "data/samples/kkbox_model_primary.parquet",
          "original_only": PROJECT_ROOT / "data/samples/kkbox_model_original_only.parquet"}
INPUT_FILES = [TABLES["primary"], TABLES["original_only"],
               PROJECT_ROOT / "data/samples/kkbox_features.parquet",
               PROJECT_ROOT / "data/samples/kkbox_labels_primary.parquet",
               PROJECT_ROOT / "data/samples/kkbox_labels_original_only.parquet",
               PROJECT_ROOT / "data/samples/kkbox_sample_users.parquet",
               PROJECT_ROOT / "data/samples/kkbox_transactions_sample.parquet"]

TARGET = "is_churn"
ID_COLUMNS = ["msno", "cohort", "cutoff", "role"]
ROLES = {"tune": ["tuning_train"], "validation": ["validation"],
         "refit": ["tuning_train", "refit_only", "validation"], "test": ["test"]}
COHORTS = {"tuning_train": [201608, 201609, 201610], "refit_only": [201611], "validation": [201612],
           "test": [201702], "gap_unused": [201701]}

MEMBER_FEATURES = ["city", "registered_via", "registration_tenure_days", "has_member_record"]   # D4.5 / D4.6
ALL_FEATURES = KF.feature_names()                                                            # 53, dictionary order
PRIMARY_FEATURES = [f for f in ALL_FEATURES if f not in MEMBER_FEATURES]                     # 49
CATEGORICAL = [f for f in KF.feature_names("categorical")]                                   # nominal codes
TREND = "listening_trend"

OUT_MODELS = MODELS_DIR / "kkbox"
OUT_METRICS = METRICS_DIR / "kkbox"
OUT_FIG = FIGURES_DIR / "kkbox_model"

# Hypothetical retention-value scenario (NOT causal). The specification gives no numbers ("an assumed offer cost
# and customer value"; "a range of assumed offer costs and success rates"); plan section E fixes the formula and
# the grids below. Offer cost is expressed as a share of the median customer value in the scored cohort.
VALUE_FORMULA = "V_i = (last_list_price / last_plan_days) x 365 x H/12   (NTD; 0 when the last plan is free)"
PROFIT_GRID = {"horizon_months": [6, 12, 24], "offer_success_rate": [0.05, 0.10, 0.20, 0.30],
               "offer_cost_share": [0.05, 0.10, 0.20], "target_pct": [0.05, 0.10, 0.20]}
PROFIT_REFERENCE = {"horizon_months": 12, "offer_success_rate": 0.10, "offer_cost_share": 0.10, "target_pct": 0.10}

DECISION_RULES = {
    "tuning": "Optuna TPE (seed 42) maximising mean PR-AUC over 3 StratifiedGroupKFold folds (groups = msno) of "
              "the Aug-Oct 2016 tuning cohorts. This is grouped cross-validation, NOT rolling temporal validation. "
              "Boosted trees use early stopping on a grouped 10% inner hold-out of each training fold.",
    "imbalance": "Primary: no class weighting and no resampling for all six models. Supplementary comparison "
                 "(specification requirement): balanced weights and SMOTE(NC) for logistic regression and "
                 "LightGBM, reusing the primary hyperparameters.",
    "calibration": "Decided on out-of-fold (OOF) tuning predictions only. Platt scaling is cross-fitted on the OOF "
                   "predictions over the same 3 grouped folds; it is adopted only if it lowers OOF Brier by at least "
                   "1% (relative) AND lowers OOF ECE. Otherwise no calibration. The adopted calibrator is then fitted "
                   "on all OOF predictions. Isotonic regression is not considered. December/February are never used.",
    "threshold": "F1-maximising threshold on the (calibrated if adopted) OOF tuning predictions; applied unchanged "
                 "to December and February. Never re-optimised on December or February.",
    "iterations": "Validation and final fits of boosted models use a fixed number of iterations = rounded mean of "
                  "the early-stopping best iterations of the 3 OOF fold fits of the selected configuration.",
    "best_model": "Reference model = highest December PR-AUC (bootstrap 95% CI reported); models whose paired "
                  "bootstrap CI of the PR-AUC difference to the reference includes 0 are reported as tied. "
                  "February never influences any choice.",
    "listening_trend": "Primary uses raw listening_trend (instruction 2026-11-16); log1p(listening_trend) is a "
                       "sensitivity analysis with the primary hyperparameters (D4.4).",
    "final_fit": "Refit on Aug-Dec 2016 (including Nov refit-only); Jan 2017 unused (gap); thresholds and "
                 "calibrators from the Aug-Oct OOF predictions are kept unchanged; February scored once.",
}
