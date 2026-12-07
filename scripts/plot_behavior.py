"""RQ1 descriptive estimates on standard training exposures of the preselected tab."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.ticker import PercentFormatter

RESULT = Path("results/directions")
OUT = Path("results/behavior")
DIRS = ["continue", "return", "explore"]
FOCAL = ["long", "brief"]
COLORS = ["#06685B", "#A74317"]
KEYS = ["duration_band", "direction", "prior_topic_feedback", "streak"]


def estimate(tab):
    cols = ["user_id","direction","topic_streak","prior_topic_feedback","long_view",
            "group_conflict","static_duration_ms","is_rand","ambiguous_cross_tab"]
    e = pd.read_parquet("data/processed/features/train.parquet",columns=cols,filters=[("tab","=",tab)])
    base = e.loc[e.is_rand.eq(0) & ~e.group_conflict & e.direction.isin(DIRS) &
                 e.long_view.isin([0,1]) & ~e.ambiguous_cross_tab].copy()
    base["streak"] = base.topic_streak.clip(upper=3)
    assert base.streak.between(1,3).all()
    base["duration_band"] = np.select(
        [base.static_duration_ms.between(1,18000),base.static_duration_ms.gt(18000)],
        ["≤18s",">18s"],default="missing/invalid")
    grouped = base.groupby(["user_id",*KEYS]).long_view.agg(n="size",y="sum").reset_index()
    pooled = grouped.groupby(["user_id",*KEYS[1:]])[["n","y"]].sum().reset_index()
    pooled["duration_band"] = "all"
    rows = pd.concat([grouped,pooled],ignore_index=True)
    counts = rows.pivot_table(index="user_id",columns=KEYS,values="n",fill_value=0)
    positives = rows.pivot_table(index="user_id",columns=KEYS,values="y",fill_value=0).reindex_like(counts)
    rng = np.random.default_rng(671)
    nusers = len(counts)
    weights = rng.multinomial(nusers,np.full(nusers,1/nusers),size=1000)
    n = counts.to_numpy(dtype=float)
    y = positives.to_numpy(dtype=float)
    totals = weights @ n
    sampled = np.divide(weights @ y,totals,out=np.full_like(totals,np.nan),where=totals>0)
    intervals = np.nanpercentile(sampled,[2.5,97.5],axis=0)
    summary = pd.DataFrame({"exposures":n.sum(0).astype(int),"users":(n>0).sum(0),
        "long_views":y.sum(0).astype(int),"rate":y.sum(0)/n.sum(0),
        "ci_low":intervals[0],"ci_high":intervals[1]},index=counts.columns).reset_index()
    summary.loc[summary.users.lt(2),["ci_low","ci_high"]] = np.nan
    assert summary.loc[summary.duration_band.eq("all"),"exposures"].sum()==len(base)
    return summary


def plot(summary,tab,bands,path):
    figure, axes = plt.subplots(len(bands),3,figsize=(16,5.8 if len(bands)==1 else 9.2),
                                squeeze=False,sharey=True)
    figure.subplots_adjust(left=.066,right=.986,top=.79 if len(bands)==1 else .85,
                           bottom=.31 if len(bands)==1 else .20,hspace=.91,wspace=.17)
    plotted = summary[summary.duration_band.isin(bands) & summary.prior_topic_feedback.isin(FOCAL)]
    ceiling = min(1,max(.05,np.ceil(plotted.ci_high.max()*20)/20))
    for row,band in enumerate(bands):
        for col,direction in enumerate(DIRS):
            ax = axes[row,col]
            values = []
            for j,feedback in enumerate(FOCAL):
                pts = plotted.loc[(plotted.direction==direction)&(plotted.duration_band==band)&
                                  (plotted.prior_topic_feedback==feedback)].set_index("streak").reindex([1,2,3])
                x = np.arange(1,4)+(j-.5)*.05
                ax.plot(x,pts.rate,color=COLORS[j],marker=["o","s"][j],lw=2.4,
                        label=["Prior long watch","Prior brief play"][j])
                ax.vlines(x,pts.ci_low,pts.ci_high,color=COLORS[j],linewidth=2)
                for edge in [pts.ci_low,pts.ci_high]:
                    ax.hlines(edge,x-.045,x+.045,color=COLORS[j],linewidth=1.4)
                values.append([f"{int(n):,} / {int(u):,}" if pd.notna(n) else "0 / 0"
                               for n,u in zip(pts.exposures,pts.users)])
            ax.set(xlim=(.65,3.35),ylim=(0,ceiling),xticks=[1,2,3],xticklabels=["1","2","3+"])
            ax.set_title(direction.capitalize() if band=="all" else f"{direction.capitalize()}   ·   {band}",
                         loc="left",fontweight="bold",fontsize=14)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
            ax.grid(axis="y",color="#dfe5e4")
            ax.spines[["top","right"]].set_visible(False)
            ax.set_xlabel("Consecutive prior groups with the same dominant topic",fontsize=9)
            if col==0:
                ax.set_ylabel("Observed long-watch rate")
            table = ax.table(cellText=values,bbox=[0,-.39,1,.20],cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            for (r,_),cell in table.get_celld().items():
                cell.set_linewidth(0)
                cell.set_text_props(color=COLORS[r])
    figure.suptitle("Does long watching persist as a topic repeats?",x=.065,y=.99,ha="left",
                    fontweight="bold",fontsize=21)
    figure.text(.066,.912 if len(bands)==1 else .942,
                f"KuaiRand-1K   |   Tab {tab}   |   Standard training exposures   |   "+
                ("All video lengths" if bands==["all"] else "By candidate video length"),fontsize=12)
    figure.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.96),
                  ncol=2,frameon=False)
    figure.text(.066,.035,"Counts under each panel are exposures / distinct users. Colors match the curves.  "+
                "Bars show 95% user-bootstrap intervals (1,000 resamples).",fontsize=10)
    figure.savefig(path,dpi=150,facecolor="white")
    plt.close(figure)


def main():
    tab = json.loads((RESULT/"main_tab.json").read_text())["tab"]
    OUT.mkdir(parents=True,exist_ok=True)
    summary = estimate(tab)
    summary.to_csv(OUT/"behavior_cells.csv",index=False)
    plot(summary,tab,["all"],OUT/"behavior.png")
    plot(summary,tab,["≤18s",">18s"],OUT/"behavior_by_duration.png")
    rows = []
    for name in ["train","validation","test"]:
        file = Path("data/processed/features")/(name+".parquet")
        t = pq.read_table(file,columns=["is_rand","direction","group_conflict","eligible_multidirection",
                                        "user_id","time_ms","ambiguous_cross_tab"],filters=[("tab","=",tab)]).to_pandas()
        for source,p in t.groupby("is_rand"):
            rows.append({"split":name,"is_rand":source,"candidate_rows":len(p),"users":p.user_id.nunique(),
                         **p.direction.value_counts().to_dict(),"conflicting_group_rows":p.group_conflict.sum(),
                         "eligible_groups":len(p.loc[p.eligible_multidirection,["user_id","time_ms"]].drop_duplicates())})
    pd.DataFrame(rows).fillna(0).to_csv(RESULT/"main_tab_splits.csv",index=False)


if __name__ == "__main__":
    main()
