"""Builds and executes the Phase 1 EDA notebooks (thin wrappers around src.eda.*).

The analysis logic lives in tested/importable modules; notebooks only call them
and display results, so figures in outputs/figures/ and notebook outputs are
produced by the same code. Run: python -m src.eda.build_notebooks
"""
from __future__ import annotations

import nbformat as nbf
from nbclient import NotebookClient

from src.utils.paths import PROJECT_ROOT

NB_DIR = PROJECT_ROOT / "notebooks"
SETUP = """import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
FIG = ROOT / "outputs" / "figures"
"""


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def telco_nb():
    return [
        md("# 01 — IBM Telco: exploratory data analysis\n\n"
           "Phase 1 EDA. Data-quality checks use the full raw file; **all distributional and association views use the "
           "existing training split only** (5,634 rows) so the test set does not inform any decision. "
           "Logic: `src/eda/telco_eda.py`. Figures: `outputs/figures/telco/`. Tables: `outputs/metrics/telco_eda_*.csv`."),
        code(SETUP + "from src.eda import telco_eda as E\nsummary = E.run_all(verbose=False)\nsummary"),
        md("## 1. Data quality (raw file)"),
        code("raw, train = E.load()\ndq = E.data_quality_table(raw)\nprint('duplicate IDs:', dq.attrs['duplicate_ids'], "
             "'| duplicate rows excluding ID:', dq.attrs['duplicate_rows_excl_id'])\n"
             "dq[['column','dtype','n_unique','nan','blank_strings','missing_total']]"),
        code("display(Image(FIG / 'telco' / 'telco_missing_values.png', width=760))"),
        md("## 2. Target distribution (training split)"),
        code("display(Image(FIG / 'telco' / 'telco_churn_distribution.png', width=700))"),
        md("## 3. Numeric features by churn status"),
        code("display(E.numeric_summary(train))\ndisplay(Image(FIG / 'telco' / 'telco_numeric_distributions.png', width=900))"),
        md("## 4. Categorical features: churn rate per level"),
        code("display(Image(FIG / 'telco' / 'telco_categorical_churn_rates.png', width=1000))"),
        md("## 5. Correlation and univariate association"),
        code("display(Image(FIG / 'telco' / 'telco_numeric_correlation.png', width=650))\n"
             "display(Image(FIG / 'telco' / 'telco_feature_target_association.png', width=700))"),
        md("## 6. TotalCharges vs ChargesDeviation\n\n`ChargesDeviation = TotalCharges − tenure × MonthlyCharges`. "
           "Both configurations will be compared on the **validation** set in the modelling phase (approved decision 6); "
           "the correlation below is not used to choose between them."),
        code("display(Image(FIG / 'telco' / 'telco_charges_deviation.png', width=650))\ntrain.ChargesDeviation.describe()"),
        md("## 7. Observations (descriptive, training split)\n\n"
           "* Churn rate 26.5% (imbalance 2.77 : 1). Only `TotalCharges` has missing values: 11 blanks, all `tenure = 0`.\n"
           "* Strongest univariate associations: Contract (AUC 0.740), tenure (0.735), OnlineSecurity (0.708), TechSupport (0.705).\n"
           "* Month-to-month contracts churn at 43% vs 3% for two-year; electronic-check payers at 46%; seniors at 41% vs 24%.\n"
           "* `gender` shows no marginal association (AUC 0.501).\n"
           "* `TotalCharges` is almost collinear with `tenure × MonthlyCharges` (Pearson 0.9996); `ChargesDeviation` is "
           "uncorrelated with every other numeric feature and shows **no marginal association with churn** (AUC 0.500). "
           "Whether it helps or harms multivariate models and explanation stability is an empirical question for Phase 3.\n"
           "* All statements are associations, not causal effects."),
    ]


def kkbox_nb():
    return [
        md("# 02 — KKBox: exploratory data analysis\n\n"
           "Phase 1 EDA on the deterministic **10% md5 user sample** (242,350 users). `user_logs.csv` (30.5 GB) is "
           "**not** loaded: log views use a ~300k-row systematic byte-offset sample. Test-period protection: distributions "
           "use rows dated ≤ 2016-12-31; churn-by-attribute uses training cohorts (Aug–Oct 2016) only. "
           "Logic: `src/eda/kkbox_eda.py`. Figures: `outputs/figures/kkbox/`."),
        code(SETUP + "import json\nfrom src.eda import kkbox_eda as E\nsummary = E.run_all(verbose=False)\n"
             "meta = json.loads((ROOT/'data'/'samples'/'kkbox_sampling_metadata.json').read_text())\nmeta"),
        md("## 1. Temporal cohort analysis and sample representativeness\n\n"
           "Cohort M = users whose subscription (per the official comparator, from month M−1 transactions) expires in "
           "month M; prediction cutoff T = last day of M−1; target R30 = no renewal within 30 days of (cancellation-adjusted) expiry."),
        code("coh = pd.DataFrame(summary['cohorts'])\ncoh"),
        code("display(Image(FIG / 'kkbox' / 'kkbox_cohort_temporal.png', width=900))"),
        md("## 2. Missing values, data quality and file coverage (full-data audit)"),
        code("display(Image(FIG / 'kkbox' / 'kkbox_data_quality.png', width=900))\n"
             "display(Image(FIG / 'kkbox' / 'kkbox_user_coverage.png', width=650))"),
        md("## 3. Transactions"),
        code("display(Image(FIG / 'kkbox' / 'kkbox_monthly_transactions.png', width=900))\n"
             "display(Image(FIG / 'kkbox' / 'kkbox_transaction_distributions.png', width=950))"),
        md("## 4. Member attributes"),
        code("display(Image(FIG / 'kkbox' / 'kkbox_member_attributes.png', width=1000))"),
        md("## 5. Listening logs"),
        code("display(Image(FIG / 'kkbox' / 'kkbox_log_distributions.png', width=1000))\n"
             "display(Image(FIG / 'kkbox' / 'kkbox_log_correlation.png', width=600))"),
        md("## 6. Churn by last-transaction attribute (training cohorts only)"),
        code("display(Image(FIG / 'kkbox' / 'kkbox_churn_by_attribute_train.png', width=1000))"),
        md("## 7. Observations\n\n"
           "* The 10% sample reproduces every full-data cohort to within ±0.15 percentage points of churn rate and "
           "holds 9.97–10.00% of each cohort's users.\n"
           "* Reconstructed churn varies strongly by month (3.2% Oct 2016 → 8.7% Nov 2016 → 3.5% Feb 2017): "
           "temporal drift, so calibration on the Feb-2017 test cohort must be checked, not assumed.\n"
           "* The official `train.csv` rate (6.4%) is roughly double the reconstructed Feb-2017 rate (see the KKBox audit).\n"
           "* In training cohorts, users whose last transaction was manual renewal churn at 25% vs 1.5% with auto-renew; "
           "a cancel as last transaction → 56%; non-30-day plans → 69%. These are strong, legitimately pre-cutoff signals "
           "but they also mean the problem may be dominated by billing-state variables — relevant for explanation analysis.\n"
           "* `num_100`, `num_unq` and `total_secs` are strongly rank-correlated, which matters for attribution stability.\n"
           "* **Open question:** transactions_v2 contains 361k rows dated before March 2017 that are absent from v1; "
           "their provenance is undocumented. Using them as pre-cutoff history assumes they were known at the cutoff.\n"
           "* All statements are descriptive associations."),
    ]


def build(name, cells):
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    nbf.write(nb, NB_DIR / name)
    return NB_DIR / name


if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    print(build("01_telco_eda.ipynb", telco_nb()))
    print(build("02_kkbox_eda.ipynb", kkbox_nb()))
