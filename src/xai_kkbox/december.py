"""Separate December 2016 diagnostic (reference model only). Never pooled with the primary February results.

Background (kkbox_modelling_report.md section 6): in December 2016 only, churn among active auto-renew subscribers
paying with method 41 rose from ~0.7% to 3.6% (back to 1.0% in February). The December-stage models (fitted on
Aug-Oct) scored these churners as near-zero risk.

Q1. What did the December-stage CatBoost "see" for those churners? SHAP (same estimator as the primary analysis;
    background = Aug-Oct rows, i.e. that model's fit data) for three December cells:
      A spike   : active auto-renew, method 41, churned
      B loyal41 : active auto-renew, method 41, stayed
      C other   : churned, not active auto-renew
Q2. Did December's labels give the FINAL CatBoost (refit on Aug-Dec) a method-41 effect that February explanations
    could mistake for a general churn driver? February method-41 active auto-renew users from the global
    explanation sample: SHAP of last_payment_method and predicted risk under the final vs the December-stage model.
Outputs -> outputs/xai/kkbox/december/. Descriptive only; nothing feeds back into the February analysis.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.kkbox_model import data as KD
from src.xai_kkbox import compute
from src.xai_kkbox import config as X
from src.xai_kkbox import core

OUT = X.OUT / "december"
PM = core.NAMES.index("last_payment_method")


def _auto41(Z):
    ar = Z[:, core.NAMES.index("last_is_auto_renew")] == 1
    nc = Z[:, core.NAMES.index("last_txn_is_cancel")] == 0
    return ar & nc, Z[:, PM] == 41


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, des = core.datasets(), core.design()
    final, decm = core.load_model(X.REFERENCE, "final"), core.load_model(X.REFERENCE, "validation")
    rng = np.random.default_rng(X.SEED)
    augoct = np.where(np.isin(d["dev_cohort"], [201608, 201609, 201610]))[0]
    bg_dec = d["Z_dev"][np.sort(rng.choice(augoct, X.BACKGROUND_N, replace=False))]
    bg_final = d["Z_dev"][des["background_rows_dev"]]

    # ---------------- Q1: December cells, December-stage model
    dv = KD.load("primary", "validation").reset_index(drop=True)
    Xv, yv = KD.make_xy(dv)
    Zv = core.to_Z(Xv)
    ar, m41 = _auto41(Zv)
    cells = {"A_spike_auto41_churn": ar & m41 & (yv == 1), "B_auto41_stay": ar & m41 & (yv == 0),
             "C_other_churn": ~ar & (yv == 1)}
    rows, labels = [], []
    for name, mask in cells.items():
        pick = np.sort(rng.choice(np.where(mask)[0], X.DEC_PER_CELL, replace=False))
        rows += list(pick)
        labels += [name] * len(pick)
    rows, labels = np.array(rows), np.array(labels)
    vals, base = compute.shap_values(decm, Zv[rows], bg_dec, X.SEED)
    p_dec = decm.p(Zv[rows])
    np.savez_compressed(OUT / "december_cells_shap.npz", values=vals, base=base, p=p_dec, rows=rows, cells=labels)
    recs = []
    for name in cells:
        m = labels == name
        S = vals[m, :, 0]
        for j, f in enumerate(core.NAMES):
            recs.append({"cell": name, "feature": f, "mean_shap_p": S[:, j].mean(), "mean_abs_shap_p": np.abs(S[:, j]).mean(),
                         "share_negative": float(np.mean(S[:, j] < 0))})
    T = pd.DataFrame(recs)
    T.to_csv(OUT / "december_cells_mean_shap.csv", index=False)
    summ = pd.DataFrame([{"cell": n, "n_cell_in_december": int(cells[n].sum()), "n_explained": int((labels == n).sum()),
                          "mean_p_december_stage": float(p_dec[labels == n].mean()),
                          "median_p_december_stage": float(np.median(p_dec[labels == n])),
                          "sum_shap_p_mean": float(vals[labels == n, :, 0].sum(1).mean()),
                          "base_value_p": float(base[0, 0])} for n in cells])
    summ.to_csv(OUT / "december_cells_summary.csv", index=False)
    # cosine similarity of mean SHAP profiles between cells (are spike churners explained like loyal users?)
    prof = {n: T[T.cell == n].set_index("feature").mean_shap_p.reindex(core.NAMES).to_numpy() for n in cells}
    cos = {f"{a}~{b}": float(prof[a] @ prof[b] / np.linalg.norm(prof[a]) / np.linalg.norm(prof[b]))
           for i, a in enumerate(cells) for b in list(cells)[i + 1:]}

    # ---------------- Q2: February method-41 auto-renew users, final vs December-stage model
    g = np.array(des["global_rows_feb"])
    Zg = d["Z_feb"][g]
    arg, m41g = _auto41(Zg)
    sel = arg & m41g
    oth = arg & ~m41g
    pos = core.explained_index(des, g)
    sh_final = np.load(X.OUT / X.REFERENCE / "shap_main.npz")["values"][pos, :, 0] \
        if (X.OUT / X.REFERENCE / "shap_main.npz").exists() else compute.shap_values(final, Zg, bg_final, X.SEED)[0][:, :, 0]
    take = np.where(sel | oth)[0]
    sh_dec = compute.shap_values(decm, Zg[take], bg_dec, X.SEED)[0][:, :, 0]
    pf, pd_ = final.p(Zg[take]), decm.p(Zg[take])
    q2 = []
    for name, m in (("feb_auto_renew_method41", sel[take]), ("feb_auto_renew_other_methods", oth[take])):
        q2.append({"group": name, "n": int(m.sum()),
                   "mean_shap_payment_method_final": float(sh_final[take][m, PM].mean()),
                   "mean_shap_payment_method_december_stage": float(sh_dec[m, PM].mean()),
                   "mean_abs_shap_payment_method_final": float(np.abs(sh_final[take][m, PM]).mean()),
                   "mean_abs_shap_payment_method_december_stage": float(np.abs(sh_dec[m, PM]).mean()),
                   "mean_p_final": float(pf[m].mean()), "mean_p_december_stage": float(pd_[m].mean()),
                   "rank_payment_method_final": int(pd.Series(-np.abs(sh_final[take][m]).mean(0)).rank().iloc[PM]),
                   "rank_payment_method_december_stage": int(pd.Series(-np.abs(sh_dec[m]).mean(0)).rank().iloc[PM])})
    pd.DataFrame(q2).to_csv(OUT / "february_method41_final_vs_december_stage.csv", index=False)
    (OUT / "december_diagnostic.json").write_text(json.dumps(
        {"cells_cosine_similarity_of_mean_shap": cos, "background_december_stage": "100 Aug-Oct 2016 rows (seed 42)",
         "model_december_stage": "outputs/models/kkbox/validation/catboost.joblib (Aug-Oct fit; hash in "
                                 "run_logs/xai_kkbox_pre_run_sha256.txt)", "q2_rows": int(len(take))}, indent=2))
    print(summ.round(4).to_string(index=False))
    print(json.dumps(cos, indent=1))
    print(pd.DataFrame(q2).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
