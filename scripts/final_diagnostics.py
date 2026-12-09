"""Paired uncertainty, matched-cohort stability and auditable replay examples."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from evaluate_ablation import bootstrap
from final_experiment import ROOT, OUT, PROTOCOLS, ID, DIR, interval, picks


def verify_selector():
    rows = [(1,10,"return",.5,0),(1,11,"explore",.8,1),(1,12,"explore",.8,0),
            (2,20,"return",.4,0),(2,21,"explore",.1,0)]
    f = pd.DataFrame(rows,columns=["time_ms","video_id","direction","GBDT_SFT","long_view"])
    f = f.assign(user_id=1,GBDT_S=f.GBDT_SFT,eligible_multidirection=True)
    a,b = [picks(x,DIR) for x in [f,f.sample(frac=1,random_state=23)]]
    pd.testing.assert_frame_equal(a,b)
    assert list(a.full_dynamic_video_id)==[11,20]
    assert list(a.full_historical_video_id)==[10,20]
    assert list(a.all_zero)==[False,True]
    assert len(a)==2


def behavior():
    # Retrospective RQ1 conditions on the *actual previous group's* reaction.
    # Recover it even when the following request used a different timeout.
    from replay_protocols import group_facts
    cols = ID+["video_id","long_view","tag","play_time_ms","duration_ms"]
    raw = pd.read_parquet("data/processed/features/train.parquet",columns=cols,filters=[("tab","=",1)])
    raw.sort_values(ID+["video_id"],inplace=True,ignore_index=True)
    starts = np.flatnonzero(~raw.duplicated(ID))
    codes,values = pd.factorize(raw.tag.fillna(""))
    tags = [{int(s) for s in v.split(",") if s.strip() and int(s)>=0} for v in values]
    _,response = group_facts(raw,starts,np.r_[starts[1:],len(raw)],codes,tags)
    previous = pd.Series(np.r_[0,response[:-1]],index=pd.MultiIndex.from_frame(raw.iloc[starts][ID]))
    del raw
    result = []
    for name in PROTOCOLS:
        f = pd.read_parquet(ROOT/name/"train.parquet",columns=ID+["direction","topic_streak","long_view"],
                            filters=[("is_rand","=",0),("group_conflict","=",False),
                                     ("direction","=","continue"),("topic_streak",">=",3),("long_view","in",[0,1])])
        f["previous"] = previous.reindex(pd.MultiIndex.from_frame(f[ID])).to_numpy()
        for value,label in [(1,"long"),(2,"brief")]:
            d = f[f.previous==value]
            result.append(dict(protocol=name,previous=label,rows=len(d),users=d.user_id.nunique(),rate=d.long_view.mean()))
    pd.DataFrame(result).to_csv(OUT/"train_behavior_stability.csv",index=False)


def extra():
    primary = pd.read_parquet(ROOT/"primary/test_picks.parquet").set_index(ID)
    effects = []
    cases = []
    data = pd.read_parquet(ROOT/"primary/test_scores.parquet")
    for sign in [1,-1]:
        diff = primary.full_dynamic_long_view.astype(int)-primary.full_historical_long_view
        part = primary[diff==sign].sort_index()
        if part.empty:
            continue
        (u,t),g = next(part.iterrows())
        d = data[data.user_id.eq(u)&data.time_ms.eq(t)].copy()
        values = pd.read_parquet(ROOT/"primary/test.parquet",
                   filters=[("user_id","=",int(u)),("time_ms","=",int(t))],
                   columns=["video_id","tag","recent_feedback_n","recent_long_rate","topic_feedback_n","topic_long_rate",
                            "prior_topic_feedback","topic_recency_groups"])
        d = d.merge(values,on="video_id",validate="1:1")
        d["case"] = "win" if sign==1 else "loss"
        d["dynamic_pick"] = d.video_id.eq(g.full_dynamic_video_id)
        d["historical_pick"] = d.video_id.eq(g.full_historical_video_id)
        cases.append(d)
    if cases:
        pd.concat(cases).to_csv(OUT/"paired_examples.csv",index=False)
    for name in PROTOCOLS:
        g = pd.read_parquet(ROOT/name/"test_picks.parquet").set_index(ID)
        ids = primary.index.intersection(g.index)
        a,b = primary.loc[ids],g.loc[ids]
        def gain(x):
            return x.full_dynamic_long_view.astype(float)-x.full_historical_long_view
        shifted = gain(b)-gain(a)
        lo,hi = interval(shifted,ids.get_level_values("user_id"))
        effects.append(dict(protocol=name,groups=len(ids),default_gain=gain(a).mean(),variant_gain=gain(b).mean(),
                            change=shifted.mean(),low=lo,high=hi))
    pd.DataFrame(effects).to_csv(OUT/"matched_stability.csv",index=False)
    d = data[data.is_rand==0]
    y = d.long_view.to_numpy(dtype=float)
    user = pd.factorize(d.user_id)[0].astype(np.int32)
    sizes = np.bincount(user)
    weights = np.random.default_rng(671).multinomial(len(sizes),np.full(len(sizes),1/len(sizes)),size=500).astype(np.int32)
    table = []
    cal = []
    slices = []
    for family in ["GBDT","LR"]:
        reps,points = {},{}
        for block in ["S","SF","ST","SFT"]:
            name = family+"_"+block
            p = d[name].to_numpy()
            reps[block] = bootstrap(y,p,user,weights,sizes)
            points[block] = np.array([np.mean((p-y)**2),roc_auc_score(y,p)])
            cells = pd.DataFrame({"bin":np.minimum((20*p).astype(int),19),"score":p,"observed":y}).groupby("bin").agg(
                        n=("score","size"),mean_score=("score","mean"),long_rate=("observed","mean")).reset_index()
            cal.append(cells.assign(model=name))
            for label,mask in [("duration_le18s",d.static_duration_ms.between(1,18000)),
                               ("duration_gt18s",d.static_duration_ms.gt(18000)),
                               ("streak_1_2",d.topic_streak.between(1,2)),("streak_3plus",d.topic_streak.ge(3))]:
                if mask.any():
                    slices.append(dict(model=name,slice=label,n=mask.sum(),users=d.user_id[mask].nunique(),
                                       brier=np.mean((p[mask]-y[mask])**2),auc=roc_auc_score(y[mask],p[mask])))
        for model,base in [("SF","S"),("ST","S"),("SFT","S"),("SFT","ST"),("SFT","SF")]:
            delta = (points[model]-points[base])*[-1,1]
            lo,hi = np.quantile((reps[model]-reps[base])*[-1,1],[.025,.975],axis=0)
            table.append(dict(family=family,model=model,baseline=base,brier_gain=delta[0],brier_low=lo[0],
                              brier_high=hi[0],auc_gain=delta[1],auc_low=lo[1],auc_high=hi[1]))
    pd.DataFrame(table).to_csv(OUT/"paired_test_prediction.csv",index=False)
    pd.DataFrame(slices).to_csv(OUT/"test_prediction_slices.csv",index=False)
    cal = pd.concat(cal)
    cal.to_csv(OUT/"test_calibration.csv",index=False)
    fig,ax = plt.subplots(figsize=(5,4))
    ax.plot([0,1],[0,1],color="0.6",linestyle="--")
    for name in ["GBDT_S","GBDT_SF","GBDT_SFT"]:
        cells = cal[(cal.model==name)&(cal.n>=200)]
        ax.plot(cells.mean_score,cells.long_rate,label=name,marker=".",linewidth=1.2)
    ax.set(xlabel="Mean predicted probability",ylabel="Observed long-watch rate",title="Test calibration on standard exposures")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT/"test_calibration.png",dpi=170)
    plt.close(fig)


def rollup():
    rows = []
    for name,(gap,window,delayed) in PROTOCOLS.items():
        for split in ["validation","test"]:
            m = pd.read_csv(OUT/(name+"_"+split+"_metrics.csv"))
            m = m.query("source=='standard' and direction=='all'").set_index("model")
            s = pd.read_csv(OUT/(name+"_"+split+"_policies.csv"))
            s = s.query("slice=='all' and baseline=='full_historical'").iloc[0]
            rows.append(dict(protocol=name,split=split,gap_minutes=gap,window=window,delayed=delayed,
                       exposures=m.loc["GBDT_S","n"],groups=s.groups,users=s.users,coverage=s.coverage,
                       brier_S=m.loc["GBDT_S","brier"],brier_SF=m.loc["GBDT_SF","brier"],
                       brier_ST=m.loc["GBDT_ST","brier"],brier_SFT=m.loc["GBDT_SFT","brier"],
                       add_F_given_T_brier=m.loc["GBDT_ST","brier"]-m.loc["GBDT_SFT","brier"],
                       add_T_given_F_brier=m.loc["GBDT_SF","brier"]-m.loc["GBDT_SFT","brier"],
                       full_auc=m.loc["GBDT_SFT","auc"],dynamic=s.selected_rate,historical=s.baseline_rate,
                       gain=s.gain,low=s.low,high=s.high))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"sensitivity_summary.csv",index=False)
    df = df[df.split=="test"].iloc[::-1]
    fig,ax = plt.subplots(figsize=(9.2,3.5))
    y = np.arange(len(df))
    ax.axvline(0,color="0.6",linestyle="--")
    ax.errorbar(df.gain*100,y,xerr=100*np.stack([df.gain-df.low,df.high-df.gain]),
                fmt="o",color="#00695c",capsize=3)
    labels = {"primary":"30 min / 5 groups (primary)","gap15":"15 min / 5 groups",
              "gap60":"60 min / 5 groups","window3":"30 min / 3 groups",
              "window10":"30 min / 10 groups","immediate":"30 min / 5 groups, immediate feedback"}
    ax.set_yticks(y,df.protocol.map(labels))
    ax.set(xlabel="Paired difference in selected long-watch rate (percentage points)",
           title="Dynamic versus historical direction choice on the test set")
    ax.grid(axis="x",alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/"test_direction_stability.png",dpi=170,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase",choices=["development","test"])
    phase = ap.parse_args().phase
    verify_selector()
    if phase=="development":
        behavior()
    else:
        extra()
        rollup()
