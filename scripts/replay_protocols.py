"""Replay tab 1 with alternative session and feedback definitions, one user partition at a time."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build_features import SPLITS, RAW, LOGS, DIRECTIONS, FEEDBACK

ROOT = Path("data/processed/final_experiment")
PROTOCOLS = {"primary":(30,5,True), "gap15":(15,5,True), "gap60":(60,5,True),
             "window3":(30,3,True), "window10":(30,10,True), "immediate":(30,5,False)}
ID = ["user_id","time_ms"]
STATIC = ["user_id","time_ms","video_id","date","tag","video_type","static_duration_ms",
          "age_days","exposure_hour","long_view","is_rand","group_conflict"]


def clocks():
    """Build only session boundaries; uses no feedback, including on holdout rows."""
    pieces = []
    for f in LOGS:
        for c in pd.read_csv(RAW/f,usecols=ID+["tab","date"],chunksize=400000):
            pieces.append(c.drop_duplicates())
    x = pd.concat(pieces,ignore_index=True).drop_duplicates()
    ends = [pd.Timestamp(s,tz="Asia/Shanghai").value//1_000_000 for s in
            ["2022-04-08","2022-04-27","2022-05-02","2022-05-09"]]
    x["bad"] = (np.searchsorted(ends,x.time_ms,side="right") !=
                np.searchsorted([20220408,20220427,20220502,20220509],x.date,side="right"))
    g = x.groupby(ID,sort=True).agg(tab=("tab","min"),tab_max=("tab","max"),
        dmin=("date","min"),dmax=("date","max"),bad=("bad","max")).reset_index()
    invalid = (g.bad | g.tab.ne(g.tab_max) | g.dmin.ne(g.dmax)).to_numpy()
    u,t,k = (g[n].to_numpy() for n in ["user_id","time_ms","tab"])
    for gap in [15,30,60]:
        start = np.r_[True,(u[1:]!=u[:-1])|(k[1:]!=k[:-1])|invalid[1:]|invalid[:-1]|
                      (np.diff(t)>gap*60000)]
        g[str(gap)] = np.where(invalid,-1,t[np.maximum.accumulate(np.where(start,np.arange(len(t)),0))])
    return g.set_index(ID)[["15","30","60"]]


def group_facts(e, starts, ends, codes, tags):
    y,play,dur = (e[n].to_numpy() for n in ["long_view","play_time_ms","duration_ms"])
    dom = np.full(len(starts),-1,dtype=int)
    response = np.zeros(len(starts),dtype=int)
    for j,(a,b) in enumerate(zip(starts,ends)):
        votes = Counter(t for code in codes[a:b] for t in tags[code])
        if not votes:
            continue
        topic = min(votes,key=lambda t:(-votes[t],t))
        dom[j] = topic
        valid = [i for i in range(a,b) if topic in tags[codes[i]] and y[i]>=0]
        if valid:
            response[j] = (1 if any(y[i]==1 for i in valid) else
                           2 if any(0<play[i]<min(3000,dur[i]) for i in valid) else
                           3 if all(play[i]==0 for i in valid) else 4)
    return dom,response


def replay(e, clock):
    e = e.sort_values(ID+["video_id"],ignore_index=True)
    starts = np.flatnonzero(~e.duplicated(ID))
    ends = np.r_[starts[1:],len(e)]
    sizes = ends-starts
    idx = np.arange(len(starts))
    group = np.repeat(idx,sizes)
    instants = e.iloc[starts]
    bounds = clock.reindex(pd.MultiIndex.from_frame(instants[ID]))
    assert not bounds.isna().any().any()
    np.testing.assert_array_equal(bounds["30"],instants.session_start_ms)
    codes,values = pd.factorize(e.tag.fillna(""))
    tags = [sorted({int(s) for s in v.split(",") if s.strip() and int(s)>=0}) for v in values]
    assert all(not s or max(s)<128 for s in tags)
    masks = [np.array([sum(1<<(i%64) for i in s if i//64==k) for s in tags],
                      dtype=np.uint64)[codes] for k in [0,1]]
    dom,resp = group_facts(e,starts,ends,codes,tags)
    y = e.long_view.to_numpy()
    p = e.play_time_ms.to_numpy()
    ts = instants.time_ms.to_numpy()
    uid = instants.user_id.to_numpy()
    # Upper playback-duration proxy. True client feedback timestamps are unavailable.
    settle = ts+np.add.reduceat(np.maximum(p,0).astype(np.int64),starts)
    complete = np.logical_and.reduceat((p>=0)&(y>=0),starts)
    ng = np.add.reduceat((y>=0).astype(int),starts)
    lg = np.add.reduceat((y==1).astype(int),starts)
    lags = []
    for lag in range(1,11):
        old = np.maximum(group-lag,0)
        # Cross-product with only the items of one preceding group; count a multi-tag item once.
        count = sizes[old]
        src = np.repeat(starts[old]-np.cumsum(count)+count,count)+np.arange(count.sum())
        dst = np.repeat(np.arange(len(e)),count)
        match = np.zeros(len(src),dtype=bool)
        for mask in masks:
            match |= (mask[dst]&mask[src])!=0
        s,d = src[match],dst[match]
        lags.append(tuple(np.bincount(a,minlength=len(e)).astype(np.int32)
                          for a in [d,d[y[s]>=0],d[y[s]==1]]))
    base = e[STATIC].copy()
    localday = pd.to_datetime(e.time_ms+28800000,unit="ms").dt.normalize()
    base["age_days"] += (localday-pd.to_datetime(e.date.astype(str))).dt.days
    base["exposure_hour"] = ((e.time_ms//3600000+8)%24).astype(int)
    for name,(gap,k,conservative) in PROTOCOLS.items():
        sid = bounds[str(gap)].to_numpy()
        boundary = np.r_[True,(sid[1:]!=sid[:-1])|(uid[1:]!=uid[:-1])|(sid[1:]<0)]
        stretch = idx-np.maximum.accumulate(np.where(boundary,idx,0))
        prior = np.maximum(idx-1,0)
        current = np.where(stretch>0,dom[prior],-1)
        new_topic = boundary | np.r_[True,dom[1:]!=dom[:-1]]
        run = idx-np.maximum.accumulate(np.where(new_topic,idx,0))+1
        streak = np.where(current>=0,run[prior],0)
        hits = np.zeros(len(e),np.int32)
        pos = hits.copy()
        recency = np.full(len(e),-1,np.int16)
        n = np.zeros(len(starts),np.int32)
        npos = n.copy()
        last_feedback = n.copy()
        assigned = np.zeros(len(n),bool)
        switches,pairs = n.copy(),n.copy()
        for lag,(overlap,h,l) in enumerate(lags[:k],1):
            older = np.maximum(idx-lag,0)
            visible = stretch>=lag
            recency[(recency<0)&visible[group]&(overlap>0)] = lag
            if lag>1:
                nxt = np.minimum(older+1,len(dom)-1)
                pair = visible & (dom[older]>=0)&(dom[nxt]>=0)
                pairs += pair
                switches += pair & (dom[older]!=dom[nxt])
            ready = visible.copy()
            if conservative:
                ready &= (lag>=2)&complete[older]&(settle[older]<=ts)
            use = ready & ~assigned
            last_feedback[use] = resp[older[use]]
            assigned |= ready
            n += ready*ng[older]
            npos += ready*lg[older]
            hits += ready[group]*h
            pos += ready[group]*l
        cur = current[group]
        bit = np.left_shift(np.uint64(1),np.maximum(cur,0).astype(np.uint64)%np.uint64(64))
        cont = ((np.where(cur>=64,masks[1],masks[0])&bit)!=0)
        direction = np.where((cur<0)|((masks[0]|masks[1])==0),0,
                             np.where(cont,1,np.where(recency>0,2,3)))
        eligible = (np.minimum.reduceat(direction,starts)>0)&(
            np.minimum.reduceat(direction,starts)!=np.maximum.reduceat(direction,starts))&(
            np.logical_and.reduceat((y>=0)&~e.group_conflict.to_numpy()&e.is_rand.eq(0).to_numpy(),starts))
        f = base.copy()
        f["direction"] = pd.Categorical.from_codes(direction,DIRECTIONS)
        f["eligible_multidirection"] = eligible[group]
        f["topic_streak"] = streak[group]
        f["switch_rate"] = np.divide(switches,pairs,out=np.full(len(n),np.nan),where=pairs>0)[group]
        f["topic_recency_groups"] = recency
        f["recent_feedback_n"] = n[group]
        f["recent_long_rate"] = np.divide(npos,n,out=np.full(len(n),np.nan),where=n>0)[group]
        f["topic_feedback_n"] = hits
        f["topic_long_rate"] = np.divide(pos,hits,out=np.full(len(hits),np.nan),where=hits>0)
        f["prior_topic_feedback"] = pd.Categorical.from_codes(last_feedback[group],FEEDBACK)
        if name=="immediate":
            for col in ["direction","eligible_multidirection","topic_streak","recent_feedback_n",
                        "topic_feedback_n","topic_recency_groups","switch_rate","recent_long_rate",
                        "topic_long_rate","prior_topic_feedback"]:
                if col in ["direction","prior_topic_feedback"]:
                    assert np.array_equal(f[col].to_numpy(),e[col].to_numpy()),col
                else:
                    np.testing.assert_allclose(f[col],e[col],equal_nan=True,err_msg=col)
        yield name,f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["development","holdout"])
    phase = parser.parse_args().phase
    if phase=="holdout" and not Path("results/final/protocol_lock.json").exists():
        raise RuntimeError("Validate and freeze the protocol before opening holdout.")
    outputs = ["train","validation"] if phase=="development" else ["test"]
    inputs = outputs if phase=="development" else ["train","validation","test"]
    clock = clocks()
    files = {k:pq.ParquetFile(Path("data/processed/features")/(k+".parquet")) for k in inputs}
    with ExitStack() as stack:
        writers = {}
        for i in range(files["train"].num_row_groups):
            chunks = []
            for k,file in files.items():
                part = file.read_row_group(i).to_pandas()
                assert (part.user_id//32==i).all()
                chunks.append(part.loc[part.tab.eq(1)])
            events = pd.concat(chunks,ignore_index=True)
            if phase=="holdout":
                # Include the whole longest session crossing the test boundary.
                first = events.loc[events.date>=20220502,ID].groupby("user_id").time_ms.min()
                cut = clock["60"].reindex(pd.MultiIndex.from_arrays([first.index,first])).to_numpy()
                threshold = pd.Series(np.where(cut<0,first,cut),index=first.index)
                events = events.loc[events.time_ms.ge(events.user_id.map(threshold))]
            for name,f in replay(events,clock):
                for split in outputs:
                    a,b = SPLITS[split]
                    rows = f[f.date.between(a,b)]
                    if rows.empty:
                        continue
                    key = name,split
                    path = ROOT/name
                    path.mkdir(exist_ok=True,parents=True)
                    table = pa.Table.from_pandas(rows,preserve_index=False)
                    if key not in writers:
                        writers[key] = stack.enter_context(pq.ParquetWriter(path/(split+".tmp"),table.schema,compression="zstd"))
                    writers[key].write_table(table)
            print(phase,i,flush=True)
    for name,split in writers:
        (ROOT/name/(split+".tmp")).replace(ROOT/name/(split+".parquet"))


if __name__=="__main__":
    main()
