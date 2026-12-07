"""Fit a source-specific intercept on early validation days and evaluate later days."""
from final_experiment import ROOT, DIR, interval
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score


def main():
    path = ROOT/"primary"
    d = pd.read_parquet(path/"validation.parquet",filters=[("is_rand","=",1),("group_conflict","=",False)])
    d = d[d.direction.isin(DIR)&d.long_view.isin([0,1])]
    enc,model = joblib.load(path/"GBDT_SFT.joblib")
    p = model.booster_.predict(enc.transform(d),num_threads=4)
    z = logit(np.clip(p,1e-12,1-1e-12))
    fit = d.date.between(20220427,20220429).to_numpy()
    check = d.date.between(20220430,20220501).to_numpy()
    assert np.all(fit^check)
    y = d.long_view.to_numpy()
    rate = y[fit].mean()
    shift = brentq(lambda a: expit(z[fit]+a).mean()-rate,-40,40)
    raw, corrected = p[check], expit(z[check]+shift)
    y = y[check]
    user = d.user_id.to_numpy()[check]
    err = (corrected-y)**2
    rows = []
    for baseline,q in [("uncalibrated",raw),("early_random_prevalence",np.full(len(y),rate))]:
        diff = (q-y)**2-err
        lo,hi = interval(diff,user)
        rows.append(dict(baseline=baseline,calibration_n=fit.sum(),calibration_rate=rate,
                         evaluation_n=len(y),evaluation_users=len(np.unique(user)),observed=y.mean(),
                         intercept_shift=shift,mean_prediction=corrected.mean(),baseline_mean=q.mean(),
                         brier=err.mean(),baseline_brier=((q-y)**2).mean(),brier_gain=diff.mean(),
                         low=lo,high=hi,auc=roc_auc_score(y,corrected),baseline_auc=roc_auc_score(y,q)))
    out = Path("results/exploratory")
    out.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/"validation_random_calibration.csv",index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    main()
