"""Build chronological, pre-exposure features and measure training-only direction coverage."""
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sessions import BASIC, LOGS, assign_sessions

RAW = Path("data/raw/csv")
OUT = Path("data/processed/features")
RESULT = Path("results/directions")
SPLITS = {"train": (20220408, 20220426), "validation": (20220427, 20220501),
          "test": (20220502, 20220508)}
KEY = ["user_id", "time_ms", "tab", "video_id"]
DIRECTIONS = ["unknown", "continue", "return", "explore"]
FEATURES = ["session_start_ms", "previous_time_ms", "history_groups", "current_topic",
            "topic_streak", "switch_rate", "recent_feedback_n", "recent_long_rate",
            "prior_topic_feedback", "direction", "topic_feedback_n", "topic_long_rate",
            "topic_recency_groups", "group_conflict", "eligible_multidirection"]
FEEDBACK = ["unknown", "long", "brief", "zero", "other"]


def partition_raw(folder):
    """Keep an entire user's timeline together, across files and split boundaries."""
    with ExitStack() as stack:
        writers = {}
        for filename in LOGS:
            for raw in pd.read_csv(RAW / filename, chunksize=250000):
                raw["signature"] = pd.util.hash_pandas_object(raw, index=False).to_numpy()
                cols = KEY + ["date", "hourmin", "long_view", "is_rand", "duration_ms",
                              "play_time_ms", "signature"]
                for key, part in raw[cols].groupby(raw.user_id // 32):
                    t = pa.Table.from_pandas(part, preserve_index=False)
                    if key not in writers:
                        writers[key] = stack.enter_context(pq.ParquetWriter(folder/f"{key:02}.parquet", t.schema))
                    writers[key].write_table(t)


def video_metadata():
    meta = pd.read_csv(RAW/BASIC, usecols=["video_id","tag","video_duration","video_type","upload_dt"],
                       dtype={"tag":"string","video_type":"category"}).set_index("video_id")
    assert meta.index.is_unique
    meta["upload_dt"] = pd.to_datetime(meta.upload_dt, errors="coerce")
    return meta


def previous_response(items, topic):
    relevant = [(target, play, duration) for tags,target,play,duration in items
                if topic in tags and target >= 0]
    if not relevant:
        return 0
    if any(target == 1 for target,_,_ in relevant):
        return 1
    if any(0 < play < min(3000, duration) for _,play,duration in relevant):
        return 2
    return 3 if all(play == 0 for _,play,_ in relevant) else 4


def generate(e, tagsets):
    """Score all items against one frozen five-group window, then advance history."""
    user,ts,tab,sid,code,y,play,duration,rnd,conf = (e[c].to_numpy() for c in
        ["user_id","time_ms","tab","sid","code","long_view","play_time_ms","duration_ms",
         "is_rand","conflict"])
    boundaries = np.r_[0,np.flatnonzero((user[1:] != user[:-1]) | (ts[1:] != ts[:-1]) |
                                        (tab[1:] != tab[:-1]))+1,len(e)]
    out = []
    history = deque(maxlen=5)
    streak = 0
    start = -1
    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
        if lo == 0 or sid[lo] < 0 or sid[lo] != sid[lo-1]:
            history.clear()
            streak = 0
            start = int(ts[lo]) if sid[lo] >= 0 else -1
        prev = history[-1][0] if history else -1
        prev_ts = history[-1][1] if history else -1
        last_response = history[-1][3] if history else 0
        past = [(s,yv,lag) for lag,(_,_,items,_) in enumerate(reversed(history),1)
                for s,yv,_,_ in items]
        total = sum(yv>=0 for _,yv,_ in past)
        rate = sum(yv==1 for _,yv,_ in past)/total if total else np.nan
        topics = [group[0] for group in history]
        pairs = [(a,b) for a,b in zip(topics,topics[1:]) if min(a,b)>=0]
        switch = sum(a!=b for a,b in pairs)/len(pairs) if pairs else np.nan
        common = (start,prev_ts,len(history),prev,streak,switch,total,rate,last_response)
        items, scores, cache = [], [], {}
        for i in range(lo,hi):
            s = tagsets[code[i]]
            if s not in cache:
                matches = [(yv,lag) for tags,yv,lag in past if not tags.isdisjoint(s)]
                n = sum(yv>=0 for yv,_ in matches)
                direction = 0 if prev<0 or not s else 1 if prev in s else 2 if matches else 3
                cache[s] = (direction,n,sum(yv==1 for yv,_ in matches)/n if n else np.nan,
                            min((lag for _,lag in matches),default=-1))
            scores.append(cache[s])
            items.append((s,int(y[i]),int(play[i]),int(duration[i])))
        directions = {v[0] for v in scores}
        conflict = bool(conf[lo:hi].any())
        eligible = (len(directions)>=2 and 0 not in directions and not conflict
                    and not rnd[lo:hi].any() and all(v[1] in (0,1) for v in items))
        out.extend(common + score + (conflict,eligible) for score in scores)
        if sid[lo]>=0:
            votes = Counter(tag for tags,_,_,_ in items for tag in tags)
            dominant = min(votes,key=lambda t:(-votes[t],t)) if votes else -1
            streak = 0 if dominant<0 else streak+1 if dominant==prev else 1
            history.append((dominant,int(ts[lo]),items,previous_response(items,dominant)))
    return pd.DataFrame.from_records(out,columns=FEATURES)


def prepare(part, meta):
    e = pd.read_parquet(part)
    # Use date as the split contract. Guard against request timestamps that
    # precede the logged response date at a holdout boundary.
    boundaries = [pd.Timestamp(day, tz="Asia/Shanghai").value // 1_000_000
                  for day in ["2022-04-08", "2022-04-27", "2022-05-02", "2022-05-09"]]
    stamp_split = np.searchsorted(boundaries, e.time_ms, side="right") - 1
    date_split = np.searchsorted([20220408,20220427,20220502,20220509],e.date,side="right") - 1
    instants = e.groupby(["user_id","time_ms"],sort=False)
    e["bad_clock"] = stamp_split != date_split
    e["quarantine"] = instants.date.transform("nunique").gt(1) | instants.bad_clock.transform("any")
    rejected = e.loc[e.quarantine].groupby(["date","tab"]).size().rename("excluded_raw_rows").reset_index()
    e["conflict"] = False
    dups = e.duplicated(KEY,keep=False)
    if dups.any():
        e.loc[dups,"conflict"] = e.loc[dups].groupby(KEY).signature.transform("nunique").gt(1)
    e["raw_rows"] = 1
    if dups.any():
        e.loc[dups,"raw_rows"] = e.loc[dups].groupby(KEY).signature.transform("size")
    e = e.drop_duplicates(KEY).drop(columns="signature").copy()
    e.loc[e.conflict,["long_view","play_time_ms"]] = -1
    assign_sessions(e)
    # A removed instant is also a history boundary, even if its neighbours
    # have the same tab. IDs need only be unique within this user partition.
    base_id = e.session_id.fillna(-1).to_numpy(dtype="int32")
    new_sid = np.cumsum(np.r_[True,(base_id[1:] != base_id[:-1]) | e.quarantine.to_numpy()[:-1]])
    e["sid"] = np.where(base_id<0,-1,new_sid)
    e = e.loc[~e.quarantine].drop(columns=["quarantine","bad_clock"]).reset_index(drop=True)
    m = meta.reindex(e.video_id)
    e["tag"] = m.tag.fillna("").replace("-1","").to_numpy()
    e["static_duration_ms"] = m.video_duration.to_numpy()
    e["video_type"] = m.video_type.astype("string").fillna("unknown").to_numpy()
    dates = pd.to_datetime(e.date.astype(str),format="%Y%m%d")
    e["age_days"] = (dates - m.upload_dt.to_numpy()).dt.days.astype("float32")
    e["exposure_hour"] = e.hourmin // 100
    e["code"], values = pd.factorize(e.tag)
    tagsets = [frozenset(int(i) for i in v.split(",") if i.strip() and int(i)>=0) for v in values]
    f = generate(e,tagsets)
    return pd.concat([e.drop(columns=["sid","code","session_id","hourmin"]),f],axis=1), rejected


def cover(part):
    g = part.assign(known=part.direction.where(part.direction>0)).groupby(KEY[:3],sort=False)
    tbl = g.agg(raw=("raw_rows","sum"),videos=("video_id","size"),dirs=("known","nunique"),
                eligible=("eligible_multidirection","first"),ambiguous=("ambiguous_cross_tab","first"))
    tbl = tbl.reset_index()
    tbl["single"] = tbl.videos.eq(1)
    tbl["multi"] = tbl.dirs.ge(2)
    tbl["eligible_user"] = tbl.user_id.where(tbl.eligible)
    return tbl.groupby("tab").agg(raw_rows=("raw","sum"),users=("user_id","nunique"),
        groups=("time_ms","size"),single_video_groups=("single","sum"),
        ambiguous_groups=("ambiguous","sum"),multidirection_groups=("multi","sum"),
        eligible_groups=("eligible","sum"),eligible_users=("eligible_user","nunique"))


def verify_example(part):
    expected = pd.read_csv("results/session_2136_example.csv")
    g = expected[["user_id","time_ms","video_id","example_direction"]].merge(
        part, on=["user_id","time_ms","video_id"],validate="one_to_one")
    assert len(g)==7
    expected_direction = [0,3,2,1,3,1,2]
    expected_n = [0,0,1,2,0,1,2]
    expected_streak = [0,1,1,1,2,1,2]
    assert g.direction.tolist()==expected_direction and g.topic_feedback_n.tolist()==expected_n
    assert g.topic_streak.tolist()==expected_streak
    assert g.current_topic.tolist()==[-1,39,12,39,39,9,9]
    assert np.allclose(g.topic_long_rate,[np.nan,np.nan,1,.5,np.nan,0,0],equal_nan=True)
    g["computed_direction"] = g.direction.map(dict(enumerate(DIRECTIONS)))
    g[["user_id","time_ms","video_id","tag","current_topic","topic_streak","history_groups",
       "topic_feedback_n","topic_long_rate","example_direction","computed_direction","long_view"]
      ].to_csv(RESULT/"hand_check.csv",index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    coverage, manifest, excluded = [], [], []
    with TemporaryDirectory(dir=OUT) as scratch, ExitStack() as stack:
        tmp = Path(scratch)
        partition_raw(tmp)
        print("Raw timelines partitioned",flush=True)
        meta = video_metadata()
        writers = {}
        for path in sorted(tmp.glob("*.parquet")):
            e, rejected = prepare(path,meta)
            excluded.append(rejected)
            if e.user_id.eq(10).any():
                verify_example(e)
            assert ((e.previous_time_ms==-1) | (e.previous_time_ms<e.time_ms)).all()
            assert not e.groupby(KEY[:3],sort=False).date.nunique().gt(1).any()
            for name,(first,last) in SPLITS.items():
                p = e.loc[e.date.between(first,last)].copy()
                if p.empty:
                    continue
                if name=="train":
                    coverage.append(cover(p))
                manifest.append((name,len(p),int(p.raw_rows.sum()),int(p.date.min()),int(p.date.max())))
                p["direction"] = p.direction.map(dict(enumerate(DIRECTIONS)))
                p["prior_topic_feedback"] = p.prior_topic_feedback.map(dict(enumerate(FEEDBACK)))
                t = pa.Table.from_pandas(p,preserve_index=False)
                if name not in writers:
                    writers[name] = stack.enter_context(pq.ParquetWriter(OUT/(name+".tmp"),t.schema,compression="zstd"))
                writers[name].write_table(t)
            print("Completed user partition",path.stem,flush=True)
    coverage = pd.concat(coverage).groupby(level=0).sum().reindex(range(15),fill_value=0)
    coverage["single_video_pct"] = 100*coverage.single_video_groups/coverage.groups
    coverage["eligible_pct"] = 100*coverage.eligible_groups/coverage.groups
    coverage.to_csv(RESULT/"coverage_by_tab.csv")
    tab = int(coverage.sort_values(["eligible_users","eligible_groups"],ascending=False,kind="stable").index[0])
    manifest = pd.DataFrame(manifest,columns=["split","candidate_rows","raw_rows","first","last"])
    dates = manifest.groupby("split").agg(candidate_rows=("candidate_rows","sum"),
        raw_rows=("raw_rows","sum"),first=("first","min"),last=("last","max"))
    quarantine = pd.concat(excluded).groupby(["date","tab"],as_index=False).excluded_raw_rows.sum()
    quarantine.to_csv(RESULT/"excluded_time_anomalies.csv",index=False)
    for name,(first,last) in SPLITS.items():
        dates.loc[name,"excluded_raw_rows"] = quarantine.loc[quarantine.date.between(first,last),"excluded_raw_rows"].sum()
    dates["excluded_raw_rows"] = dates.excluded_raw_rows.astype(int)
    dates["source_rows"] = dates.raw_rows + dates.excluded_raw_rows
    dates.to_csv(RESULT/"splits.csv")
    prep = json.loads(Path("results/preparation.json").read_text())
    assert dates.loc["train","source_rows"]==prep["rows"]
    assert dates.source_rows.sum()==sum(v["all_rows"] for v in prep["source_counts"].values())
    for name in SPLITS:
        assert pq.ParquetFile(OUT/(name+".tmp")).metadata.num_rows==dates.loc[name,"candidate_rows"]
    for name in SPLITS:
        (OUT/(name+".tmp")).replace(OUT/(name+".parquet"))
    (RESULT/"main_tab.json").write_text(json.dumps({"tab":tab,"rule":"training eligible users, then eligible groups, then lowest tab"}))
    print(coverage.to_string(),flush=True)


if __name__ == "__main__":
    main()
