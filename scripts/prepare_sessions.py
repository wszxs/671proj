"""Prepare tagged, sessionized KuaiRand-1K training exposures."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

MD5 = "6b0b9c8222d67fcd4c676218edca3f1f"
LOGS = ["log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv",
        "log_random_4_22_to_5_08_1k.csv"]
BASIC = "video_features_basic_1k.csv"
START, END = 20220408, 20220426


def unpack(archive, dest):
    h = hashlib.md5()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    if h.hexdigest() != MD5:
        raise ValueError("Archive differs from the official Zenodo MD5")
    dest.mkdir(exist_ok=True, parents=True)
    wanted = {"KuaiRand-1K/data/" + f for f in [*LOGS, BASIC]}
    with tarfile.open(archive, "r|gz") as src:
        for m in src:
            if m.name in wanted and m.isfile():
                p = dest / Path(m.name).name
                tmp = p.with_suffix(".tmp")
                with src.extractfile(m) as inp, tmp.open("wb") as out:
                    shutil.copyfileobj(inp, out, 2**20)
                if tmp.stat().st_size != m.size:
                    raise IOError(m.name)
                tmp.replace(p)
                wanted.remove(m.name)
    if wanted:
        raise ValueError(f"Missing files: {wanted}")

def load_training(root):
    cols = ["date", "user_id", "time_ms", "tab", "video_id", "is_rand",
            "play_time_ms", "duration_ms", "long_view"]
    dtype = {c:"int32" for c in ("date", "user_id", "video_id")}
    dtype.update(time_ms="int64", tab="int8", is_rand="int8", long_view="int8")
    counts, frames = {}, []
    for name in LOGS:
        total = kept = 0
        for chunk in pd.read_csv(root / name, usecols=cols, dtype=dtype, chunksize=200_000):
            total += len(chunk)
            chunk = chunk.loc[chunk.date.between(START, END)].copy()
            if chunk.empty:
                continue
            if not chunk.is_rand.eq(int(name.startswith("log_random"))).all():
                raise ValueError(f"Unexpected exposure source: {name}")
            kept += len(chunk)
            frames.append(chunk)
        counts[name] = {"all_rows":total, "training_rows":kept}
    return pd.concat(frames, ignore_index=True), counts


def attach_tags(events, root):
    meta = pd.read_csv(root / BASIC, usecols=["video_id","tag"],
                       dtype={"video_id":"int32","tag":"string"})
    if not meta.video_id.is_unique:
        raise ValueError("Duplicate video metadata keys")
    idx = pd.Index(meta.video_id).get_indexer(events.video_id)
    codes, values = pd.factorize(meta.tag.replace("-1", pd.NA))
    joined_codes = np.where(idx >= 0, codes[idx], -1)
    events["tag"] = pd.Categorical.from_codes(joined_codes, categories=values)
    return {"metadata_videos":len(meta), "unmatched_exposures":int((idx<0).sum()),
            "missing_tag_exposures":int((joined_codes<0).sum())}


def assign_sessions(events):
    """Ambiguous cross-tab instants have no session; split on both sides."""
    events.sort_values(["user_id","time_ms","tab","video_id"],kind="stable",
                       ignore_index=True,inplace=True)
    user, time, tab = (events[c].to_numpy() for c in ["user_id","time_ms","tab"])
    start_instant = np.r_[True,(user[1:]!=user[:-1]) | (time[1:]!=time[:-1])]
    starts = np.flatnonzero(start_instant)
    ends = np.r_[starts[1:],len(user)]
    # Tabs are sorted within each instant, so endpoints suffice.
    ambiguous = np.repeat(tab[starts]!=tab[ends-1], ends-starts)
    starts_session = np.r_[True,(user[1:]!=user[:-1]) | (tab[1:]!=tab[:-1]) |
                           (time[1:]-time[:-1]>1_800_000) | ambiguous[:-1]]
    starts_session &= ~ambiguous
    ids = pd.array(np.cumsum(starts_session,dtype=np.int32),dtype="Int32")
    ids[ambiguous] = pd.NA
    events["ambiguous_cross_tab"] = ambiguous
    events["session_id"] = ids
    return int(starts_session.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--raw",type=Path,default=Path("data/raw/csv"))
    parser.add_argument("--out",type=Path,default=Path("data/processed"))
    parser.add_argument("--summary",type=Path,default=Path("results/preparation.json"))
    args = parser.parse_args()
    unpack(args.archive,args.raw)
    events, counts = load_training(args.raw)
    checks = attach_tags(events,args.raw)
    sessions = assign_sessions(events)
    print(f"Writing {len(events):,} training exposures, {sessions:,} sessions",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    target = args.out/"train_exposures.parquet"
    tmp = target.with_suffix(".tmp")
    events.to_parquet(tmp,engine="pyarrow",compression="zstd",index=False)
    import pyarrow.parquet as pq
    file_rows = pq.ParquetFile(tmp).metadata.num_rows
    if file_rows!=sum(c["training_rows"] for c in counts.values()):
        raise ValueError("Joined output row count differs from training input")
    if events.session_id.nunique()!=sessions or not events.session_id.isna().equals(events.ambiguous_cross_tab):
        raise ValueError("Session IDs do not reconcile with boundary flags")
    index = events.groupby("session_id", sort=False).agg(
        user_id=("user_id", "first"), tab=("tab", "first"),
        start_ms=("time_ms", "min"), end_ms=("time_ms", "max"),
        exposures=("video_id", "size"),
    ).reset_index()
    if len(index) != sessions or index.exposures.sum() != file_rows-events.ambiguous_cross_tab.sum():
        raise ValueError("Session index does not reconcile with exposures")
    index_path = args.out/"train_sessions.parquet"
    index_tmp = index_path.with_suffix(".tmp")
    index.to_parquet(index_tmp, engine="pyarrow", compression="zstd", index=False)
    index_tmp.replace(index_path)
    tmp.replace(target)
    stats = {"source":"https://zenodo.org/records/10439422", "archive_md5_verified":MD5,
             "archive_bytes":args.archive.stat().st_size,"source_counts":counts,
             "date_min":int(events.date.min()),"date_max":int(events.date.max()),
             "rows":file_rows,"users":int(events.user_id.nunique()),**checks,
             "sessions":sessions,"ambiguous_rows":int(events.ambiguous_cross_tab.sum()),
             "parquet_bytes":target.stat().st_size}
    args.summary.parent.mkdir(parents=True,exist_ok=True)
    args.summary.write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2),flush=True)


if __name__ == "__main__":
    main()
