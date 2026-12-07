"""Validation comparison and exact tie-aware AUC for paired user bootstrap draws."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ART = Path("data/processed/models")
OUT = Path("results/modeling")
DRAWS = 500
SEED = 671


def bootstrap(y, p, user, draws, sizes):
    squared = np.bincount(user,weights=(p-y)**2,minlength=len(sizes))
    brier = (draws @ squared)/(draws @ sizes)
    if p.min()==p.max():
        return np.column_stack((brier,np.full(len(draws),.5)))
    # For every positive, count the weighted negatives below it, giving ties half credit.
    order = np.argsort(p[y==0],kind="stable")
    neg = p[y==0][order]
    neg_user = user[y==0][order]
    pos_user = user[y==1]
    left = np.searchsorted(neg,p[y==1],side="left")
    right = np.searchsorted(neg,p[y==1],side="right")
    auc = np.empty(len(draws))
    prefix = np.zeros(len(neg)+1,dtype=np.int64)
    for i,w in enumerate(draws):
        np.cumsum(w[neg_user],dtype=np.int64,out=prefix[1:])
        wp = w[pos_user]
        auc[i] = np.sum(wp*(prefix[left]+prefix[right]),dtype=np.int64)/(2.*wp.sum()*prefix[-1])
    np.testing.assert_allclose(auc[0],roc_auc_score(y,p,sample_weight=draws[0][user]),rtol=1e-12)
    return np.column_stack((brier,auc))


def calibration_plot(table):
    colors = ["#545B61","#1D73A2","#B46616","#137651"]
    fig,axes = plt.subplots(1,2,figsize=(11.5,5.4),sharex=True,sharey=True)
    for family,ax in zip(["LR","GBDT"],axes):
        ax.plot([0,1],[0,1],linestyle="--",color="#a6aaa9",linewidth=1)
        for name,color in zip(["S","SF","ST","SFT"],colors):
            cells = table[(table.model==family+"_"+name)&(table.n>=200)]
            ax.plot(cells.mean_prediction,cells.observed_rate,color=color,marker="o",
                    markersize=3,label=" + ".join(name))
        base = table[table.model=="constant"].iloc[0]
        ax.scatter(base.mean_prediction,base.observed_rate,color="black",marker="x",s=48,label="Constant")
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability")
        ax.set_title("Logistic regression" if family=="LR" else "Gradient-boosted trees",loc="left")
        ax.set_aspect("equal")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Observed long-watch rate")
    axes[1].legend(frameon=False,loc="lower right")
    fig.suptitle("Calibration on future standard exposures",x=.07,ha="left",fontweight="bold",fontsize=17)
    fig.text(.07,.025,"Validation only · Tab 1 · Equal-width probability bins (0.05) · Drawn bins have at least 200 exposures",
             fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.96])
    fig.savefig(OUT/"validation_calibration.png",dpi=160)
    plt.close(fig)


def main():
    df = pd.read_parquet(ART/"validation_predictions.parquet")
    conf = json.loads((OUT/"config.json").read_text())
    labels = ["constant"]+[f"{family}_{block}" for family in ["LR","GBDT"] for block in ["S","SF","ST","SFT"]]
    y = df.long_view.to_numpy(dtype=np.float64)
    assert len(df)==conf["validation_rows"] and df[labels].notna().all().all()
    user = pd.factorize(df.user_id)[0].astype("int32")
    sizes = np.bincount(user)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(sizes),np.full(len(sizes),1/len(sizes)),size=DRAWS).astype(np.int32)
    rows,cells,reps,points = [],[],{},{}
    for model in labels:
        p = df[model].to_numpy(dtype=np.float64)
        for direction in ["all","continue","return","explore"]:
            match = np.ones(len(y),dtype=bool) if direction=="all" else df.direction.eq(direction).to_numpy()
            actual, score = y[match],p[match]
            brier = np.mean((score-actual)**2)
            auc = roc_auc_score(actual,score)
            rows.append({"model":model,"direction":direction,"n":len(score),"users":len(np.unique(user[match])),
                         "positive_rate":actual.mean(),"brier":brier,"roc_auc":auc})
            if direction=="all":
                points[model] = np.array([brier,auc])
        bins = np.minimum((20*p).astype(int),19)
        for k in np.unique(bins):
            m = bins==k
            cells.append({"model":model,"lower":k/20,"upper":(k+1)/20,"n":int(m.sum()),
                          "mean_prediction":p[m].mean(),"observed_rate":y[m].mean()})
        reps[model] = bootstrap(y,p,user,draws,sizes)
        print("Evaluated",model,flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"validation_metrics.csv",index=False)
    best = metrics.query("direction == 'all' and model != 'constant'").sort_values(
        ["brier","model"]).iloc[0]
    selection = {"criterion":"lowest overall validation Brier","model":best.model,
                 "brier":float(best.brier),"roc_auc":float(best.roc_auc),
                 "validation_rows":int(best.n),"validation_users":int(best.users)}
    (OUT/"selected_model.json").write_text(json.dumps(selection,indent=2))
    table = pd.DataFrame(cells)
    table.to_csv(OUT/"calibration_bins.csv",index=False)
    calibration_plot(table)
    comparisons = [(m,"constant","vs constant") for m in labels[1:]]
    for fam in ["LR","GBDT"]:
        comparisons.extend([(fam+"_"+m,fam+"_S","vs static") for m in ["SF","ST","SFT"]])
        comparisons.extend([(fam+"_SFT",fam+"_ST","increment of F given T"),
                            (fam+"_SFT",fam+"_SF","increment of T given F")])
    comparisons.append(("GBDT_SFT","LR_SFT","full model families"))
    results = []
    for m,b,note in comparisons:
        delta = (points[m]-points[b])*[-1,1]
        intervals = np.quantile((reps[m]-reps[b])*[-1,1],[.025,.975],axis=0)
        results.append(dict(model=m,baseline=b,comparison=note,brier_gain=delta[0],
                            brier_low=intervals[0,0],brier_high=intervals[1,0],auc_gain=delta[1],
                            auc_low=intervals[0,1],auc_high=intervals[1,1],bootstrap_draws=DRAWS,seed=SEED))
    pd.DataFrame(results).to_csv(OUT/"paired_comparisons.csv",index=False)
    print(metrics.query("direction=='all'").sort_values("brier").to_string(index=False))


if __name__=="__main__":
    main()
