"""Verify and export real tab-1 test sessions. Run from the repository root."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PRIMARY = Path("data/processed/final_experiment/primary")
FEATURES = Path("data/processed/features/test.parquet")
LOCK = Path("results/final/protocol_lock.json")
EXAMPLES = Path("results/final/paired_examples.csv")
OUTPUT = Path("results/demo")
GROUP = ["user_id", "time_ms"]
SESSION = ["user_id", "session_start_ms"]
KEY = GROUP + ["video_id"]
START = pd.Timestamp("2022-05-02T00:00:00+08:00").value // 10**6
END = pd.Timestamp("2022-05-09T00:00:00+08:00").value // 10**6
DIRECTIONS = ("continue", "return", "explore")
RATES = ("switch_rate", "recent_long_rate", "topic_long_rate")
CHECKS = "1:1 rows; current and dominant topics; directions; all 8 history features; score coverage; eligibility; both picks"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tags(value):
    return {int(t) for t in str(value).split(",") if t.strip() and int(t) >= 0} if pd.notna(value) else set()


def dominant(rows):
    votes = Counter(t for r in rows for t in r["tags"])
    return min(votes, key=lambda t: (-votes[t], t)) if votes else -1


def usable(rows, timestamp, lag):
    return (2 <= lag <= 5 and all(r["play_time_ms"] >= 0 and r["long_view"] >= 0 for r in rows)
            and rows[0]["time_ms"] + sum(max(0, r["play_time_ms"]) for r in rows) <= timestamp)


def reaction(rows, topic):
    relevant = [r for r in rows if topic in r["tags"] and r["long_view"] >= 0]
    if not relevant:
        return "unknown"
    if any(r["long_view"] == 1 for r in relevant):
        return "long"
    if any(0 < r["play_time_ms"] < min(3000, r["duration_ms"]) for r in relevant):
        return "brief"
    return "zero" if all(r["play_time_ms"] == 0 for r in relevant) else "other"


def picks(rows, rank):
    def by_score(r):
        return -r["GBDT_SFT"], r["video_id"]
    preferred = min(rows, key=lambda r: rank.index(r["direction"]))["direction"]
    return (min(rows, key=by_score),
            min((r for r in rows if r["direction"] == preferred), key=by_score))


def selection(groups, saved, examples):
    g = groups.merge(saved[GROUP+["composition", "full_dynamic_video_id", "full_historical_video_id"]],
                     on=GROUP, how="left", validate="1:1")
    selected = {}
    for case in ("win", "loss"):
        target = examples.loc[examples.case == case, GROUP].drop_duplicates()
        require(len(target) == 1, f"Expected exactly one {case} group")
        match = target.merge(g, on=GROUP, validate="1:1")
        require(len(match) == 1, f"Missing featured {case} group")
        r = match.iloc[0]
        key = int(r.user_id), int(r.session_start_ms)
        require(START <= key[1] < END, f"Featured {case} session {key} starts outside the test period")
        selected.setdefault(key, {})[case.title()+" example"] = int(r.time_ms)
    g["eligible"] = g.composition.notna()
    g["three"] = g.composition.eq("continue+return+explore")
    g["disagree"] = g.eligible & g.full_dynamic_video_id.ne(g.full_historical_video_id)
    stats = g.groupby(SESSION, sort=True).agg(n=("time_ms","size"), eligible=("eligible","sum"),
                                                three=("three","any"), disagree=("disagree","any")).reset_index()
    pool = stats[stats.session_start_ms.between(START, END-1) & stats.n.between(8,40)
                 & stats.eligible.ge(3) & stats.three & stats.disagree].sort_values(SESSION)
    featured_count = len(selected)
    used = {uid for uid,_ in selected}
    for pos in np.random.default_rng(671).permutation(len(pool)):
        r = pool.iloc[pos]
        key = int(r.user_id), int(r.session_start_ms)
        if key[0] in used:
            continue
        selected[key] = {}
        used.add(key[0])
        if len(selected) == featured_count+6:
            break
    require(len(selected) == featured_count+6, "Fewer than six distinct qualifying sample users")
    return selected


def read_session(key, last):
    uid, start = key
    require(START <= start < END, f"Session {key} outside test")
    bounds = [("user_id","=",uid), ("time_ms",">=",start), ("time_ms","<=",last)]
    raw = pd.read_parquet(FEATURES, filters=[("user_id","=",uid), ("tab","=",1),
                          ("session_start_ms","=",start)], columns=KEY+["current_topic","play_time_ms",
                          "duration_ms","tag","is_rand","long_view","group_conflict","static_duration_ms"])
    primary = pd.read_parquet(PRIMARY/"test.parquet", filters=bounds)
    merged = raw.merge(primary, on=KEY, how="outer", validate="1:1", indicator=True, suffixes=("", "_stored"))
    require(merged._merge.eq("both").all() and raw.time_ms.min()==start, f"Incomplete feature join {key}")
    for col in ("tag","long_view","is_rand","group_conflict","static_duration_ms"):
        a,b = merged[col],merged[col+"_stored"]
        require((a.eq(b)|(a.isna()&b.isna())).fillna(False).all(), f"Source mismatch {key} {col}")
    scores = pd.read_parquet(PRIMARY/"test_scores.parquet", filters=bounds, columns=KEY+["GBDT_SFT","GBDT_S"])
    joined = merged.drop(columns="_merge").merge(scores, on=KEY, how="outer", validate="1:1", indicator=True)
    expected = joined.direction.isin(DIRECTIONS) & joined.long_view.isin([0,1]) & joined.group_conflict.eq(False)
    require(not joined._merge.eq("right_only").any() and expected.equals(joined._merge.eq("both")),
            f"Score keys differ {key}")
    require(joined.loc[expected,["GBDT_SFT","GBDT_S"]].apply(lambda s: s.between(0,1)).all().all(),
            f"Invalid probabilities {key}")
    return joined.sort_values(KEY)


def share(rows):
    return sum(r["long_view"] == 1 for r in rows)/len(rows) if rows else np.nan


def export_session(key, frame, saved, featured, rank):
    history, topics, groups = [], [], []
    eligible_count = 0
    for ts, part in frame.groupby("time_ms", sort=True):
        rows = part.to_dict("records")
        for row in rows:
            row["tags"] = tags(row["tag"])
        current = topics[-1] if topics else -1
        streak = 0
        for old_topic in reversed(topics):
            if current < 0 or current != old_topic:
                break
            streak += 1
        window = list(range(max(0,len(history)-5),len(history)))
        ready = [i for i in window if usable(history[i], ts, len(history)-i)]
        prior = reaction(history[ready[-1]], topics[ready[-1]]) if ready else "unknown"
        pairs = [topics[i]!=topics[j] for i,j in zip(window,window[1:]) if min(topics[i],topics[j])>=0]
        available = [r for i in ready for r in history[i]]
        group_features = dict(recent_feedback_n=len(available), recent_long_rate=share(available),
                              prior_topic_feedback=prior, switch_rate=np.mean(pairs) if pairs else np.nan)
        cards = []
        for r in rows:
            location = (key[0], ts, r["video_id"])
            lags = [len(history)-i for i in window if any(r["tags"] & v["tags"] for v in history[i])]
            matched = [v for v in available if r["tags"] & v["tags"]]
            direction = ("unknown" if current<0 or not r["tags"] else "continue" if current in r["tags"]
                         else "return" if lags else "explore")
            expected = dict(current_topic=current, topic_streak=streak, direction=direction,
                            **group_features,
                            topic_feedback_n=len(matched), topic_long_rate=share(matched),
                            topic_recency_groups=min(lags, default=-1))
            for col,value in expected.items():
                ok = np.allclose(r[col],value,equal_nan=True) if col in RATES else r[col]==value
                require(ok, f"{location} {col}: recomputed {value}, stored {r[col]}")
            card = {c: (None if pd.isna(r[c]) else r[c]) for c in (
                "video_id","direction","static_duration_ms","GBDT_SFT","GBDT_S","topic_feedback_n",
                "topic_long_rate","topic_recency_groups","is_rand","long_view","play_time_ms")}
            card["tags"] = sorted(r["tags"])
            cards.append(card)
        dirs = {r["direction"] for r in rows}
        reasons = []
        if len(dirs)==1 and "unknown" not in dirs:
            reasons.append("Single direction")
        if "unknown" in dirs:
            reasons.append("Unknown direction")
        if any(r["is_rand"] for r in rows):
            reasons.append("Random exposure")
        if any(r["group_conflict"] for r in rows):
            reasons.append("Conflict")
        if any(r["long_view"] not in (0,1) for r in rows):
            reasons.append("Invalid label")
        eligible = not reasons
        index = key[0], ts
        require(part.eligible_multidirection.eq(eligible).all() and (index in saved.index)==eligible,
                f"Eligibility mismatch {index}")
        chosen = {}
        if eligible:
            eligible_count += 1
            for policy, r in zip(("dynamic","historical"), picks(rows,rank)):
                for col in ("video_id","direction","long_view"):
                    require(saved.at[index,"full_"+policy+"_"+col]==r[col], f"{index} {policy} {col} mismatch")
                chosen[policy] = r["video_id"]
        topic = dominant(rows)
        groups.append(dict(time=int(ts), current=current, dominant=topic, streak=streak, usable=ready,
                           usable_groups=len(ready), **{k:None if pd.isna(v) else v for k,v in group_features.items()},
                           videos=cards, picks=chosen, reasons=reasons))
        history.append(rows)
        topics.append(topic)
    bookmarks = {name:next(i for i,g in enumerate(groups) if g["time"]==ts) for name,ts in featured.items()}
    for name,i in bookmarks.items():
        g = groups[i]
        feedback = {v["video_id"]:v["long_view"] for v in g["videos"]}
        delta = feedback[g["picks"]["dynamic"]]-feedback[g["picks"]["historical"]]
        require(delta==(1 if name=="Win example" else -1), f"Featured result mismatch: {name}")
    return dict(user=key[0], start=key[1], bookmarks=bookmarks, groups=groups), eligible_count


def main():
    files = [FEATURES, PRIMARY/"test.parquet", PRIMARY/"test_scores.parquet", PRIMARY/"test_picks.parquet", LOCK, EXAMPLES]
    missing = [str(file) for file in files if not file.is_file()]
    if missing:
        raise FileNotFoundError("Missing dashboard inputs: " + ", ".join(missing))
    protocol = json.loads(LOCK.read_text())["protocols"]["primary"]
    rank = protocol["rank"]
    group_keys = pd.read_parquet(FEATURES,columns=GROUP+["session_start_ms"],filters=[("tab","=",1)]).drop_duplicates()
    saved = pd.read_parquet(PRIMARY/"test_picks.parquet")
    selected = selection(group_keys,saved,pd.read_csv(EXAMPLES))
    ends = group_keys.groupby(SESSION).time_ms.max()
    saved = saved.set_index(GROUP,verify_integrity=True)
    sessions, manifest = [], []
    for key, featured in selected.items():
        frame = read_session(key,int(ends.at[key]))
        session, count = export_session(key,frame,saved,featured,rank)
        reason = " / ".join(featured) or "Seed 671 sample: 8-40 groups, 3+ eligible, all three directions present together, picks disagree in at least one group"
        sessions.append(session)
        manifest.append(dict(user_id=key[0],session_start_ms=key[1],selection_reason=reason,groups=len(session["groups"]),
                             eligible_groups=count,rows=len(frame),checks_passed=CHECKS))
    payload = json.dumps(dict(sessions=sessions,rank=rank,rates=protocol["rates"]),separators=(",",":"),
                         allow_nan=False).replace("<","\\u003c")
    html = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8").replace("__REPLAY_JSON__",payload)
    size = len(html.encode("utf-8"))
    require(size<3_000_000, f"Replay exceeds 3 MB: {size} bytes")
    OUTPUT.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp)
        (folder/"replay.html").write_text(html,encoding="utf-8",newline="\n")
        pd.DataFrame(manifest).to_csv(folder/"replay_sessions.csv",index=False,lineterminator="\n")
        for name in ("replay.html","replay_sessions.csv"):
            (folder/name).replace(OUTPUT/name)
    print(pd.DataFrame(manifest)[["user_id","session_start_ms","groups","eligible_groups","rows"]].to_string(index=False))
    print(f"Verified {len(sessions)} complete sessions: {CHECKS}. HTML {size:,} bytes.")


if __name__ == "__main__":
    main()
