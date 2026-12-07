"""Temporal replications of the development-only ranker and calibration comparisons."""
from final_experiment import BOOST, DIR, ID, ROOT, BlockEncoder, interval
from model_features import INPUT
from pathlib import Path
import argparse
import gc
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

DATA = ROOT/"primary"
OUT = Path("results/exploratory")
KEY = ID+["video_id"]


def ranking_data(split, first, last):
    cols = list(dict.fromkeys(KEY+INPUT+["long_view","date"]))
    f = pd.read_parquet(DATA/(split+".parquet"),columns=cols,filters=[
        ("eligible_multidirection","=",True),("date",">=",first),("date","<=",last)])
    # Check both clocks at new internal fold boundaries; keep complete groups only.
    clock = pd.to_datetime(f.time_ms+28800000,unit="ms")
    lo = pd.Timestamp(str(first))
    hi = pd.Timestamp(str(last))+pd.Timedelta(days=1)
    f = f[clock.ge(lo)&clock.lt(hi)].sort_values(KEY,ignore_index=True)
    assert not f.duplicated(KEY).any()
    return f


def rank_models(train):
    enc = BlockEncoder("SFT").fit(train)
    x = enc.transform(train)
    y = train.long_view.to_numpy()
    sizes = train.groupby(ID,sort=False).size().to_numpy()
    assert min(sizes)>=2 and sum(sizes)==len(y)
    classifier = lgb.LGBMClassifier(**BOOST).fit(x,y)
    ranker = lgb.LGBMRanker(**BOOST,objective="lambdarank",lambdarank_truncation_level=4)
    ranker.fit(x,y,group=sizes)
    return enc,classifier,ranker


def evaluate_rank(models, f, sample):
    enc,classifier,ranker = models
    v = enc.transform(f)
    selected = {}
    for name,model in [("classifier",classifier),("ranker",ranker)]:
        pred = model.booster_.predict(v,num_threads=4)
        assert np.isfinite(pred).all()
        top = f[KEY+["long_view","date"]].assign(score=pred).sort_values(
            ["score","video_id"],ascending=[False,True]).drop_duplicates(ID).set_index(ID).sort_index()
        selected[name] = top
    a,b = selected["ranker"],selected["classifier"]
    assert a.index.equals(b.index) and a.date.equals(b.date)
    diff = a.long_view.astype(float)-b.long_view
    rows = []
    for day in [0]+sorted(a.date.unique()):
        mask = np.ones(len(a),bool) if day==0 else a.date.eq(day).to_numpy()
        u = a.index.get_level_values("user_id")[mask]
        lo,hi = interval(diff[mask],u)
        rows.append(dict(sample=sample,date=day,groups=len(u),users=u.nunique(),
                         ranker=a.long_view[mask].mean(),classifier=b.long_view[mask].mean(),
                         gain=diff[mask].mean(),low=lo,high=hi,same_video=a.video_id[mask].eq(b.video_id[mask]).mean()))
    return rows


def ranking():
    rows = []
    for end,evals in [
        (20220413,[("early_april","train",20220415,20220421)]),
        (20220420,[("late_april","train",20220422,20220426)]),
        (20220426,[("original_validation","validation",20220427,20220501),
                   ("may_followup","test",20220502,20220508)])]:
        training = ranking_data("train",20220408,end)
        models = rank_models(training)
        train_n = len(training)
        train_groups = len(training.drop_duplicates(ID))
        del training
        for sample,split,first,last in evals:
            f = ranking_data(split,first,last)
            records = evaluate_rank(models,f,sample)
            for row in records:
                row.update(train_end=end,train_n=train_n,train_groups=train_groups)
            if sample=="original_validation":
                old = pd.read_csv(OUT/"validation_group_ranker.csv").iloc[0]
                np.testing.assert_allclose(records[0]["gain"],old.difference,atol=1e-12)
            rows.extend(records)
            print(sample,records[0],flush=True)
            del f
        del models
        gc.collect()
    pd.DataFrame(rows).to_csv(OUT/"temporal_ranking.csv",index=False)


def intercept(f):
    return brentq(lambda shift: expit(f.z+shift).mean()-f.long_view.mean(),-40,40)


def calibration():
    enc,model = joblib.load(DATA/"GBDT_SFT.joblib")
    frames = []
    for split in ["validation","test"]:
        f = pd.read_parquet(DATA/(split+".parquet"),filters=[("is_rand","=",1),("group_conflict","=",False)])
        f = f[f.direction.isin(DIR)&f.long_view.isin([0,1])].copy()
        f["raw"] = model.booster_.predict(enc.transform(f),num_threads=4)
        frames.append(f[KEY+["date","long_view","raw"]])
    d = pd.concat(frames,ignore_index=True)
    assert not d.duplicated(KEY).any()
    d["day"] = pd.to_datetime(d.date.astype(str))
    d["z"] = logit(np.clip(d.raw,1e-12,1-1e-12))
    early = d[d.date.between(20220427,20220429)]
    shift = intercept(early)
    prior = pd.read_csv(OUT/"validation_random_calibration.csv").iloc[0]
    np.testing.assert_allclose(shift,prior.intercept_shift,atol=1e-10)
    d["fixed"] = expit(d.z+shift)
    d["constant"] = early.long_view.mean()
    may = d[d.date.between(20220502,20220508)].copy()
    outputs = []
    for day,f in may.groupby("day"):
        # Leave the entire day immediately before evaluation unused as a timing buffer.
        past = d[d.day.between(day-pd.Timedelta(days=4),day-pd.Timedelta(days=2))]
        assert past.day.nunique()==3
        alpha = intercept(past)
        may.loc[f.index,"rolling"] = expit(f.z+alpha)
        outputs.append(dict(date=day.date(),first=past.day.min().date(),last=past.day.max().date(),
                            rows=len(past),shift=alpha,fixed_shift=shift))
    assert may["rolling"].notna().all()
    rows = []
    for day in [0]+sorted(may.date.unique()):
        f = may if day==0 else may[may.date==day]
        y = f.long_view
        for name,base in [("fixed","raw"),("fixed","constant"),("rolling","fixed")]:
            a,b = f[name],f[base]
            diff = (b-y)**2-(a-y)**2
            lo,hi = interval(diff,f.user_id)
            rows.append(dict(date=day,method=name,baseline=base,n=len(f),users=f.user_id.nunique(),
                             rate=y.mean(),mean_prediction=a.mean(),baseline_mean=b.mean(),
                             brier=((a-y)**2).mean(),baseline_brier=((b-y)**2).mean(),
                             gain=diff.mean(),low=lo,high=hi,auc=roc_auc_score(y,a)))
    pd.DataFrame(outputs).to_csv(OUT/"temporal_calibration_fits.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"temporal_calibration.csv",index=False)
    print(pd.DataFrame(rows).query("date==0").to_string(index=False))


def plot_results():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rank = pd.read_csv(OUT/"temporal_ranking.csv").query("date==0")
    cal = pd.read_csv(OUT/"temporal_calibration.csv").query("date>0")
    fixed = cal.query("method=='fixed' and baseline=='raw'").sort_values("date")
    rolling = cal.query("method=='rolling'").sort_values("date")
    fig,(left,right) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    pos = np.arange(len(rank))
    left.errorbar(rank.gain*100,pos,xerr=np.stack([rank.gain-rank.low,rank.high-rank.gain])*100,
                  fmt="o",color="#19617d",capsize=3)
    left.set_yticks(pos,["Apr 15–21","Apr 22–26","Apr 27–May 1","May 2–8"])
    left.invert_yaxis()
    left.axvline(0,color="0.45",linestyle="--",linewidth=1)
    left.set(title="Group ranking vs. classification",xlabel="Top-1 long-watch gain (percentage points)")
    days = fixed.date%100
    for series,label,marker,color in [(fixed.rate,"Observed","o","#20252b"),
                                      (fixed.mean_prediction,"Fixed intercept","s","#19617d"),
                                      (rolling.mean_prediction,"Rolling intercept","^","#a75c15")]:
        right.plot(days,series.to_numpy()*100,marker=marker,color=color,label=label)
    right.set(title="Random-exposure calibration",xlabel="May 2022 (day)",ylabel="Long-watch rate (%)",
              xticks=days)
    right.legend(frameon=False,fontsize=8)
    for ax in (left,right):
        ax.grid(alpha=.2)
    fig.savefig(OUT/"temporal_followup.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment",choices=["ranking","calibration","plot"])
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.experiment=="ranking":
        ranking()
    elif args.experiment=="calibration":
        calibration()
    else:
        plot_results()
