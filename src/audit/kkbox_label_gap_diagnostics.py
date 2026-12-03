"""Diagnostics for gaps between reconstructed and official Feb-2017 KKBox labels (read-only).
Run: python -m src.audit.kkbox_label_gap_diagnostics"""
import pandas as pd, numpy as np, json
from src.utils.paths import KKBOX_FILES, AUDIT_DIR
from src.audit.kkbox_audit import label_cohort, _sorted
parts=[c[c.transaction_date>=20161201] for c in pd.read_csv(KKBOX_FILES["transactions"], chunksize=3_000_000)]
v1=pd.concat(parts); v2=pd.read_csv(KKBOX_FILES["transactions_v2"])
T=pd.concat([v1,v2]).drop_duplicates()
off=pd.read_csv(KKBOX_FILES["train"]).set_index("msno").is_churn
rec=label_cohort(T,201702)
miss=off.index.difference(rec.index)
jan=T[(T.transaction_date>=20170101)&(T.transaction_date<=20170131)]
r={}
r["missing_n"]=len(miss)
r["missing_with_any_jan_txn"]=int(pd.Index(miss).isin(jan.msno).sum())
r["missing_with_any_txn_dec_to_mar"]=int(pd.Index(miss).isin(T.msno).sum())
last=_sorted(jan[jan.msno.isin(miss)]).groupby("msno").membership_expire_date.last()
r["missing_lastexpire_month_dist"]=(last//100).value_counts().head(8).to_dict()
# expiry month of last v1-only (pre-refresh) history
lastv1=_sorted(v1[(v1.transaction_date<=20170131)&(v1.msno.isin(miss))]).groupby("msno").membership_expire_date.last()
r["missing_lastexpire_v1only_month_dist"]=(lastv1//100).value_counts().head(8).to_dict()
# disagreements: official churn=1, reconstructed=0
inter=rec.index.intersection(off.index)
dis=rec.loc[inter][(off.loc[inter]==1)&(rec.loc[inter,"is_churn"]==0)]
r["disagree_off1_rec0_n"]=len(dis)
r["disagree_gap_days_quantiles"]=dis.gap_days.quantile([0,.1,.5,.9,1]).to_dict()
r["disagree_renew_month_dist"]=(dis.renew_date//100).value_counts().to_dict()
# is the renewal that 'saves' them only in v2 (refresh) data?
v2key=set(zip(v2.msno,v2.transaction_date)); 
r["disagree_renewal_row_only_in_v2"]=float(np.mean([(m,int(d)) in v2key for m,d in zip(dis.index,dis.renew_date)]))
agree0=rec.loc[inter][(off.loc[inter]==0)&(rec.loc[inter,"is_churn"]==0)]
r["agree0_renewal_row_in_v2_share"]=float(np.mean([(m,int(d)) in v2key for m,d in zip(agree0.index[:200000],agree0.renew_date[:200000])]))
r["feb_recon_users_in_txn_v2"]=float(rec.index.isin(v2.msno).mean())
print(json.dumps(r,indent=1,default=str)); (AUDIT_DIR/"kkbox_label_gap_diagnostics.json").write_text(json.dumps(r,indent=1,default=str))
