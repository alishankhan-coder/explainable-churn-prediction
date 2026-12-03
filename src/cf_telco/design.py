"""Customer sample for Phase 5, fixed before any counterfactual is generated.

Selection uses ONLY the frozen models' predictions and pre-outcome features - never test outcomes:
  eligible = test customers flagged by all three primary models at their frozen thresholds (p >= t);
  sample   = every eligible customer in the Phase 4 common-100 set (preserved for linking to SHAP/LIME)
             + a stratified random draw from the remaining eligible customers (strata: InternetService x payment
               group), seed 42, to a total of 100;
  pilot    = 3 sample customers at the lowest, median and highest mean risk margin (mean over the three models of
             logit(p) - logit(t)).
Disclosure: the Phase 4 common-100 set itself was drawn stratified by the test label (for balance in the explanation
evaluation); that inherited dependence is reported, and no outcome is used here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cf_telco import config as C
from src.cf_telco import models as M
from src.xai_telco import core


def pay_group(s: pd.Series) -> pd.Series:
    return s.map(lambda v: "electronic_check" if v == "Electronic check" else
                 "mailed_check" if v == "Mailed check" else "automatic")


def margins(X: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for m in C.MODELS:
        fz = M.load(m)
        p = fz.p_dec(X)
        out[f"p__{m}"] = p
        out[f"flag__{m}"] = p >= fz.threshold
        pc = np.clip(p, C.P_CLIP, 1 - C.P_CLIP)
        out[f"logit_margin__{m}"] = np.log(pc / (1 - pc)) - np.log(fz.threshold / (1 - fz.threshold))
    return pd.DataFrame(out, index=X.index)


def design() -> dict:
    f = C.OUT / "design.json"
    if f.exists():
        return json.loads(f.read_text())
    d = core.datasets()
    X = d["X_test"].reset_index(drop=True)
    P = margins(X)
    elig = np.where(P[[f"flag__{m}" for m in C.MODELS]].all(axis=1))[0]
    common = set(json.loads((core.X.OUT / "design.json").read_text())["common_test_rows"])
    keep = sorted(int(r) for r in elig if r in common)
    rest = np.array(sorted(r for r in elig if r not in common))
    strata = (X.loc[rest, "InternetService"] + "|" + pay_group(X.loc[rest, "PaymentMethod"])).to_numpy()
    extra, _ = train_test_split(rest, train_size=C.SAMPLE_N - len(keep), random_state=C.SEED, stratify=strata)
    sample = sorted(keep + [int(r) for r in extra])
    mm = P.loc[sample, [f"logit_margin__{m}" for m in C.MODELS]].mean(axis=1).sort_values(kind="stable")
    pilot = [int(mm.index[0]), int(mm.index[len(mm) // 2]), int(mm.index[-1])]
    Xs = X.loc[sample]
    res = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "rule": "flagged by all three primary models at frozen thresholds; no test outcome used",
        "eligible_n": int(len(elig)), "eligible_test_rows": [int(r) for r in elig],
        "sample_test_rows": sample, "sample_customerIDs": d["test_ids"][sample].tolist(),
        "from_phase4_common": keep, "n_from_phase4_common": len(keep),
        "pilot_test_rows": pilot, "pilot_customerIDs": d["test_ids"][pilot].tolist(),
        "pilot_rule": "lowest / median / highest mean logit margin over the three models",
        "thresholds": {m: M.load(m).threshold for m in C.MODELS},
        "composition": {
            "eligible_contract": X.loc[elig, "Contract"].value_counts().to_dict(),
            "sample_contract": Xs.Contract.value_counts().to_dict(),
            "sample_internet": Xs.InternetService.value_counts().to_dict(),
            "sample_payment_group": pay_group(Xs.PaymentMethod).value_counts().to_dict(),
            "test_contract_all": X.Contract.value_counts().to_dict()},
        "disclosure": "Phase 4 common-100 set was drawn stratified by the test label; inherited here, not used.",
    }
    C.OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=2))
    return res
