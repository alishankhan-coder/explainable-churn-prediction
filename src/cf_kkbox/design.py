"""User sample for the KKBox counterfactual phase, fixed before any counterfactual is generated.

Selection uses ONLY the frozen models' predictions and pre-outcome features, never February outcomes:
  eligible = February 2017 users flagged by all three primary models at their frozen thresholds (p >= t);
             the exact enumeration (enumeration.py) covers ALL eligible users;
  sample   = (DiCE) every eligible user in the XAI phase's 120-user common set (kept for linking to SHAP/LIME)
             + a stratified random draw from the remaining eligible users (strata: seen/unseen x current set-up:
               cancelled / manual renewal / auto-renew), seed 42, to a total of 100;
  pilot    = 3 non-cancelling sample users at the lowest, median and highest mean logit margin over the three models.
Disclosure: the XAI common set was drawn stratified by the February label (for balance in the explanation evaluation);
that inherited dependence is reported, and no outcome is used here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cf_kkbox import config as C
from src.cf_kkbox import features as F
from src.cf_kkbox import models as M
from src.xai_kkbox import core


def status(Z: np.ndarray) -> np.ndarray:
    cancel = Z[:, F.IX["last_txn_is_cancel"]] == 1
    ar = Z[:, F.IX["last_is_auto_renew"]] == 1
    return np.where(cancel, "cancelled", np.where(ar, "auto_renew", "manual"))


def margins(Z: np.ndarray) -> pd.DataFrame:
    out = {}
    for m in C.MODELS:
        t = M.load(m).threshold
        p = M.p_rows(m, Z)
        pc = np.clip(p, C.P_CLIP, 1 - C.P_CLIP)
        out[f"p__{m}"] = p
        out[f"flag__{m}"] = p >= t
        out[f"logit_margin__{m}"] = np.log(pc / (1 - pc)) - np.log(t / (1 - t))
    return pd.DataFrame(out)


def design() -> dict:
    f = C.OUT / "design.json"
    if f.exists():
        return json.loads(f.read_text())
    d = core.datasets()
    Z = d["Z_feb"]
    P = margins(Z)
    elig = np.where(P[[f"flag__{m}" for m in C.MODELS]].all(axis=1))[0]
    st = status(Z)
    seen = d["feb_seen"]
    common = set(core.design()["common_rows_feb"])
    keep = sorted(int(r) for r in elig if r in common)
    rest = np.array(sorted(r for r in elig if r not in common))
    strata = np.char.add(np.where(seen[rest], "seen|", "unseen|"), st[rest])
    extra, _ = train_test_split(rest, train_size=C.SAMPLE_N - len(keep), random_state=C.SEED, stratify=strata)
    sample = sorted(keep + [int(r) for r in extra])
    nc = [r for r in sample if st[r] != "cancelled"]
    mm = P.loc[nc, [f"logit_margin__{m}" for m in C.MODELS]].mean(axis=1).sort_values(kind="stable")
    pilot = [int(mm.index[0]), int(mm.index[len(mm) // 2]), int(mm.index[-1])]
    man = pd.DataFrame({"feb_row": sample, "msno": d["feb_msno"][sample], "seen": seen[sample], "status": st[sample],
                        "from_xai_common_set": [r in common for r in sample], "pilot": [r in pilot for r in sample]})
    for m in C.MODELS:
        man[f"p__{m}"] = P.loc[sample, f"p__{m}"].to_numpy()
    C.OUT.mkdir(parents=True, exist_ok=True)
    man.to_csv(C.OUT / "sample_manifest.csv", index=False)
    F.classification().to_csv(C.OUT / "feature_classification.csv", index=False)
    res = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "rule": "February 2017 users flagged by all three primary models at frozen thresholds; no outcome used",
        "thresholds": {m: float(M.load(m).threshold) for m in C.MODELS},
        "flagged_per_model": {m: int(P[f"flag__{m}"].sum()) for m in C.MODELS},
        "eligible_n": int(len(elig)), "eligible_feb_rows": [int(r) for r in elig],
        "eligible_composition": {"seen": int(seen[elig].sum()), "unseen": int((~seen[elig]).sum()),
                                 **{k: int(v) for k, v in pd.Series(st[elig]).value_counts().items()}},
        "sample_feb_rows": sample, "n_from_xai_common_set": len(keep),
        "sample_composition": {"seen": int(seen[sample].sum()), "unseen": int((~seen[sample]).sum()),
                               **{k: int(v) for k, v in pd.Series(st[sample]).value_counts().items()}},
        "pilot_feb_rows": pilot, "pilot_rule": "non-cancelling sample users at the lowest / median / highest mean "
                                               "logit margin over the three models",
        "disclosure": "the XAI common set (120 users) was drawn stratified by the February label; inherited here for "
                      "the users it contributes, not used otherwise",
    }
    f.write_text(json.dumps(res, indent=2))
    return res
