"""Validate and freeze direction policies, then run a single held-out evaluation."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import warnings

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "4"
import joblib
import lightgbm
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from model_features import BlockEncoder
from replay_protocols import ROOT, PROTOCOLS, ID, DIRECTIONS
from train_ablation import BOOST, LOGISTIC, SEED

OUT = Path("results/final")
LOCK = OUT/"protocol_lock.json"
DIR = DIRECTIONS[1:]
META = ID+["video_id","direction","long_view","is_rand","eligible_multidirection",
           "static_duration_ms","topic_streak"]
RULES = dict(primary="GBDT_SFT highest score vs training direction rank; same GBDT_SFT within direction",
             rows="tab 1, known direction, nonconflicting, valid long_view; ordinary for main analysis",
             eligible="all candidates standard, known, valid, nonconflicting, >=2 directions; zero-hit groups retained",
             ties="lowest video_id; tied training rates in continue,return,explore order",
             exposure_model="lowest primary validation Brier; alphabetical ties",
             precision="paired 95% user bootstrap interval half-width <=0.03; at least 30 users per direction combination",
             bootstrap="2000 paired user draws, group-weighted percentile interval; seed 671",
             feedback="primary excludes last group and requires total prior group playback to fit elapsed time",
             sensitivities=PROTOCOLS, splits=["20220408-20220426","20220427-20220501","20220502-20220508"])


def hashed(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name, split):
    f = pd.read_parquet(ROOT/name/(split+".parquet"))
    denom = len(f.drop_duplicates(ID))
    valid = f.direction.isin(DIR) & ~f.group_conflict & f.long_view.isin([0,1])
    if split!="test":
        valid &= f.is_rand.eq(0)
    return f.loc[valid].reset_index(drop=True), denom


def fit(name):
    path = ROOT/name
    train,_ = read(name,"train")
    y = train.long_view.to_numpy()
    rates = train.groupby("direction",observed=True).long_view.mean().to_dict()
    order = sorted(DIR,key=lambda d:(-rates[d],DIR.index(d)))
    info = dict(rank=order, rates=rates, prevalence=float(y.mean()), train_n=len(y))
    for block in ["S","SF","ST","SFT"]:
        families = ["GBDT","LR"] if name=="primary" else ["GBDT"]
        enc = X = None
        for family in families:
            dest = path/(family+"_"+block+".joblib")
            if dest.exists():
                continue
            if enc is None:
                enc = BlockEncoder(block).fit(train)
                X = enc.transform(train)
            if family=="GBDT":
                model = lightgbm.LGBMClassifier(**BOOST).fit(X,y)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("error",ConvergenceWarning)
                    model = LogisticRegression(**{**LOGISTIC,"solver":"newton-cg","max_iter":200}).fit(X.astype("float64"),y)
            tmp = dest.with_suffix(".tmp")
            joblib.dump((enc,model),tmp,compress=3)
            tmp.replace(dest)
            print("fit",name,dest.stem,flush=True)
        del X,enc
        gc.collect()
    return info


def predictions(name,split,info):
    path = ROOT/name
    x,denom = read(name,split)
    assert not x.duplicated(ID+["video_id"]).any()
    p = x[META].copy()
    p["constant"] = info["prevalence"]
    for dest in sorted(path.glob("*.joblib")):
        enc,model = joblib.load(dest)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="X does not have valid feature names")
            p[dest.stem] = model.predict_proba(enc.transform(x))[:,1]
        assert p[dest.stem].between(0,1).all()
    p.to_parquet(path/(split+"_scores.parquet"),index=False,compression="zstd")
    return p,denom


def metrics(p):
    rows = []
    for rand,f in p.groupby("is_rand",observed=True):
        for key in ["all"]+DIR:
            d = f if key=="all" else f[f.direction==key]
            if d.empty:
                continue
            y = d.long_view
            for col in p.columns[len(META):]:
                rows.append(dict(source="random" if rand else "standard",direction=key,model=col,n=len(d),
                                 users=d.user_id.nunique(),rate=y.mean(),brier=((y-d[col])**2).mean(),
                                 auc=roc_auc_score(y,d[col]) if y.nunique()==2 else np.nan))
    return pd.DataFrame(rows)


def picks(p,order):
    d = p.loc[p.eligible_multidirection].copy()
    d["rank"] = d.direction.astype(object).map({s:i for i,s in enumerate(order)})
    counts = d.groupby(ID+["direction"],observed=True).size().unstack(fill_value=0).reindex(columns=DIR,fill_value=0)
    g = counts.copy()
    g["n_candidates"] = counts.sum(axis=1)
    g["composition"] = (counts.gt(0)*[1,2,4]).sum(axis=1).map(
        {i:"+".join(s for j,s in enumerate(DIR) if i & (1<<j)) for i in (3,5,6,7)})
    assert g.composition.notna().all()
    g["all_zero"] = d.groupby(ID,sort=False).long_view.max().eq(0)
    for score,stem in [("GBDT_SFT","full"),("GBDT_S","static")]:
        for historical in [False,True]:
            cols = (["rank"] if historical else [])+[score,"video_id"]
            top = d.sort_values(cols,ascending=([True] if historical else [])+[False,True]).drop_duplicates(ID).set_index(ID)
            key = stem+("_historical" if historical else "_dynamic")
            for c in ["video_id","direction","long_view"]:
                g[key+"_"+c] = top[c]
        same = g[stem+"_dynamic_direction"]==g[stem+"_historical_direction"]
        assert (g.loc[same,stem+"_dynamic_video_id"]==g.loc[same,stem+"_historical_video_id"]).all()
    return g.reset_index()


def interval(difference, user):
    u, inverse = np.unique(user,return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.bincount(inverse,weights=difference)
    draws = np.random.default_rng(SEED).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
    vals = (draws @ sums)/(draws @ sizes)
    return tuple(np.quantile(vals,[.025,.975]))


def summary(g,denom):
    rows = []
    slices = [("all",g)] + list(g.groupby("composition",sort=True))
    for equal,group in g.groupby(g[DIR].replace(0,np.nan).nunique(axis=1)==1):
        slices.append(("equal_direction_counts" if equal else "unequal_direction_counts",group))
    for key,f in slices:
        for stem,base in [("full_dynamic","full_historical"),("full_dynamic","static_dynamic"),
                          ("full_dynamic","static_historical")]:
            y,z = f[stem+"_long_view"],f[base+"_long_view"]
            delta = y.astype(float)-z
            lo,hi = interval(delta,f.user_id)
            row = dict(slice=key,policy=stem,baseline=base,groups=len(f),users=f.user_id.nunique(),
                       all_tab1_groups=denom,coverage=len(f)/denom,zero_groups=int(f.all_zero.sum()),
                       selected_rate=y.mean(),baseline_rate=z.mean(),gain=delta.mean(),low=lo,high=hi,
                       half_width=(hi-lo)/2,same_video=(f[stem+"_video_id"]==f[base+"_video_id"]).mean(),
                       user_equal_gain=delta.groupby(f.user_id).mean().mean())
            for direction in DIR:
                row["select_"+direction] = (f[stem+"_direction"]==direction).mean()
                row["baseline_"+direction] = (f[base+"_direction"]==direction).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate(name,split,info):
    p,denom = predictions(name,split,info)
    m = metrics(p)
    g = picks(p,info["rank"])
    g.to_parquet(ROOT/name/(split+"_picks.parquet"),index=False,compression="zstd")
    s = summary(g,denom)
    for table,key in [(m,"metrics"),(s,"policies")]:
        table.to_csv(OUT/(name+"_"+split+"_"+key+".csv"),index=False)
    print(split,name,s.iloc[0][["groups","gain","low","high"]].to_dict(),flush=True)
    return m,s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase",choices=["validation","test"])
    phase = ap.parse_args().phase
    OUT.mkdir(exist_ok=True,parents=True)
    scripts = [Path("scripts")/n for n in ["final_experiment.py","replay_protocols.py","model_features.py","train_ablation.py"]]
    sources = {s.name:hashed(s) for s in scripts}
    if phase=="validation":
        if LOCK.exists():
            raise RuntimeError("Protocol already frozen.")
        frozen = {}
        for name in PROTOCOLS:
            info = fit(name)
            m,s = evaluate(name,"validation",info)
            valid = m.query("source=='standard' and direction=='all' and model!='constant'")
            info["best_brier"] = valid.sort_values(["brier","model"]).iloc[0].model
            main = s.iloc[0]
            combos = s[s.slice.str.contains(r"\+",regex=True)]
            info["precision_pass"] = bool(main.half_width<=.03 and combos.users.min()>=30 and combos.slice.nunique()==4)
            info["validation_groups"] = int(main.groups)
            info["validation_half_width"] = float(main.half_width)
            info["models"] = {f.name:hashed(f) for f in sorted((ROOT/name).glob("*.joblib"))}
            frozen[name] = info
        lock = dict(locked_at=datetime.now(timezone.utc).isoformat(),rules=RULES,protocols=frozen,source_sha256=sources)
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(lock,f,indent=2)
        print("locked",flush=True)
    else:
        lock = json.loads(LOCK.read_text())
        assert sources==lock["source_sha256"]
        for name,info in lock["protocols"].items():
            assert info["models"]=={f.name:hashed(f) for f in sorted((ROOT/name).glob("*.joblib"))}
            evaluate(name,"test",info)


if __name__=="__main__":
    main()
