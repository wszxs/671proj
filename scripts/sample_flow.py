"""Count the sample flow from log rows to prediction and policy cohorts."""
from pathlib import Path
import json

import pandas as pd

from build_features import DIRECTIONS, SPLITS
from prepare_sessions import LOGS

OUT = Path("results/directions")
FINAL = Path("results/final")
GROUP = ["user_id", "time_ms", "tab"]
SESSION = ["user_id", "session_start_ms"]
SOURCES = {"all": None, "standard": 0, "random": 1}
KNOWN = DIRECTIONS[1:]
RULE = {
    "raw_log": "Raw log date in split; sessions count assigned, nonnegative session keys only.",
    "deduplicated": "All retained feature rows after time quarantine and duplicate-key merging.",
    "tab1": "Deduplicated and tab == 1.",
    "session_known": "Tab 1 and not ambiguous_cross_tab.",
    "known_direction": "Known session and direction in continue / return / explore.",
    "two_known_videos": "Known-direction rows in groups with at least two such videos.",
    "two_directions": "At least two different known directions among those videos.",
    "eligible": "Entire group standard, all directions known, valid labels, no conflict, at least two directions.",
    "prediction_sample": "Branch from known_direction: standard, no group conflict, long_view in {0,1}.",
}


def check(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name}: got {actual}, expected {expected}")


def load_raw():
    paths = [Path("data/raw/csv")/n for n in LOGS]
    if not any(p.is_file() for p in paths):
        return None
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError(f"Incomplete raw logs: {[str(p) for p in paths if not p.is_file()]}")
    parts = {s: [] for s in SPLITS}
    keys = GROUP + ["is_rand"]
    for path in paths:
        for chunk in pd.read_csv(path, usecols=keys+["date"], chunksize=400_000):
            assigned = 0
            for split, (a,b) in SPLITS.items():
                d = chunk[chunk.date.between(a,b)]
                if len(d):
                    parts[split].append(d.groupby(keys,sort=False).size().rename("n").reset_index())
                    assigned += len(d)
            check(assigned,len(chunk),f"{path.name} split assignment")
    return {s:pd.concat(chunks).groupby(keys,as_index=False,sort=False).n.sum() for s,chunks in parts.items()}


def split_flow(split, raw, published, main_tab, coverage, prediction_n):
    columns = GROUP+["video_id","session_start_ms","raw_rows","is_rand","ambiguous_cross_tab",
                     "direction","group_conflict","long_view","eligible_multidirection"]
    f = pd.read_parquet(Path("data/processed/features")/(split+".parquet"),columns=columns)
    check(f.duplicated(GROUP+["video_id"]).any(),False,f"{split} duplicate candidate")
    f["gid"] = f.groupby(GROUP,sort=False).ngroup()
    f["sid"] = f.groupby(SESSION,sort=False).ngroup().where(f.session_start_ms.ge(0),-1)
    flow, sizes = [], []
    def record(frame, stage, weights=None):
        for source,flag in SOURCES.items():
            d = frame if flag is None else frame.loc[frame.is_rand.eq(flag)]
            rows = len(d) if weights is None else int(d[weights].sum())
            flow.append(dict(split=split,source=source,stage=stage,rule=RULE[stage],rows=rows,
                             raw_rows=int(d.raw_rows.sum()) if weights is None else rows,
                             groups=d.gid.nunique(),sessions=d.sid[d.sid.ge(0)].nunique(),users=d.user_id.nunique()))
    if raw is None:
        for source in SOURCES:
            flow.append(dict(split=split,source=source,stage="raw_log",rule="Raw CSVs absent; only published all-source source_rows available.",
                             rows=int(published.source_rows) if source=="all" else None))
    else:
        keys = f[GROUP+["sid"]].drop_duplicates()
        r = raw.merge(keys,on=GROUP,how="left",validate="m:1")
        r["gid"] = r.groupby(GROUP,sort=False).ngroup()
        check(r.n.sum(),published.source_rows,f"{split} raw log")
        record(r,"raw_log","n")
    check(len(f),published.candidate_rows,f"{split} feature rows")
    check(f.raw_rows.sum(),published.raw_rows,f"{split} raw multiplicities")
    record(f,"deduplicated")
    tab = f[f.tab.eq(1)]
    record(tab,"tab1")
    known_session = tab[~tab.ambiguous_cross_tab]
    check(known_session.session_start_ms.ge(0).all(),True,f"{split} known session")
    record(known_session,"session_known")
    known = known_session[known_session.direction.isin(KNOWN)]
    record(known,"known_direction")
    two = known[known.groupby("gid").video_id.transform("size").ge(2)]
    record(two,"two_known_videos")
    multi = two[two.groupby("gid").direction.transform("nunique").ge(2)]
    record(multi,"two_directions")
    eligible = tab[tab.eligible_multidirection]
    check(eligible.index.isin(multi.index).all(),True,f"{split} eligible nesting")
    record(eligible,"eligible")
    pred = known[known.is_rand.eq(0)&~known.group_conflict&known.long_view.isin([0,1])]
    check(len(pred),prediction_n,f"{split} prediction sample")
    record(pred,"prediction_sample")

    for flag in [0,1]:
        p = main_tab.loc[(split,flag)]
        d = tab[tab.is_rand.eq(flag)]
        for col,val in [("candidate_rows",len(d)),("users",d.user_id.nunique()),
                        ("eligible_groups",d.loc[d.eligible_multidirection,"gid"].nunique())]:
            check(val,p[col],f"{split}/{flag} {col}")
        for direction in DIRECTIONS:
            check(d.direction.eq(direction).sum(),p[direction],f"{split}/{flag} {direction}")
    total = tab.gid.nunique()
    single = int(tab.groupby("gid").size().eq(1).sum())
    multigroups = multi.gid.nunique()
    if split=="train":
        for col,val in dict(raw_rows=tab.raw_rows.sum(),users=tab.user_id.nunique(),groups=total,
                            single_video_groups=single,ambiguous_groups=tab.loc[tab.ambiguous_cross_tab,"gid"].nunique(),
                            multidirection_groups=multigroups,eligible_groups=eligible.gid.nunique(),
                            eligible_users=eligible.user_id.nunique()).items():
            check(val,coverage[col],f"train tab 1 {col}")
    else:
        policy = pd.read_csv(FINAL/f"primary_{split}_policies.csv").query("slice=='all'")
        check(len(policy),3,f"{split} published policy rows")
        for row in policy.itertuples():
            check(total,row.all_tab1_groups,f"{split} tab 1 groups")
            check(eligible.user_id.nunique(),row.users,f"{split} eligible users")
    def cell(pop,metric,bucket,groups,users,denom):
        sizes.append(dict(split=split,population=pop,metric=metric,bucket=bucket,groups=groups,
                          users=users,denominator_groups=denom,share=groups/denom))
    for pop,d in [("tab1",tab),("eligible",eligible)]:
        counts = d.groupby("gid").size().clip(upper=10).value_counts()
        for i in range(1,11):
            cell(pop,"videos_per_group",str(i) if i<10 else "10+",int(counts.get(i,0)),None,d.gid.nunique())
    cell("tab1","share","single_video",single,None,total)
    cell("tab1","share","two_directions",multigroups,None,total)
    composition = eligible.groupby(["gid","user_id","direction"],observed=True).size().unstack(fill_value=0)
    for directions in [("continue","return"),("continue","explore"),("return","explore"),tuple(KNOWN)]:
        match = composition.reindex(columns=KNOWN,fill_value=0).gt(0).eq([k in directions for k in KNOWN]).all(axis=1)
        cell("eligible","composition","+".join(directions),int(match.sum()),
             composition[match].index.get_level_values("user_id").nunique(),eligible.gid.nunique())
    return flow,sizes


def main():
    published = pd.read_csv(OUT/"splits.csv").set_index("split")
    main_tab = pd.read_csv(OUT/"main_tab_splits.csv").set_index(["split","is_rand"])
    coverage = pd.read_csv(OUT/"coverage_by_tab.csv").set_index("tab").loc[1]
    config = json.loads(Path("results/modeling/config.json").read_text())
    test_n = pd.read_csv(FINAL/"primary_test_metrics.csv").query(
        "source=='standard' and direction=='all' and model=='GBDT_SFT'").n.item()
    target = dict(train=config["train_rows"], validation=config["validation_rows"], test=test_n)
    raw = load_raw()
    flow,sizes = [],[]
    for split in SPLITS:
        rows,cells = split_flow(split,None if raw is None else raw.pop(split),published.loc[split],
                                main_tab,coverage,target[split])
        flow.extend(rows)
        sizes.extend(cells)
        print(f"{split}: published reference checks passed",flush=True)
    table = pd.DataFrame(flow)
    counts = ["rows","raw_rows","groups","sessions","users"]
    table[counts] = table[counts].astype("Int64")
    totals = table.query("source=='all'").set_index(["split","stage"])
    lines = ["# Sample filtering", "", "Each cell shows groups / users / exposure rows across both sources.", "",
             "| Stage | Train | Validation | Test |","|---|---:|---:|---:|"]
    for stage in RULE:
        cells = []
        for split in SPLITS:
            row = totals.loc[(split,stage)]
            cells.append(" / ".join("—" if pd.isna(row[c]) else f"{row[c]:,}" for c in ["groups","users","rows"]))
        lines.append("| "+" | ".join([stage]+cells)+" |")
    lines.extend(["","The group key is (user, millisecond, tab). Sessions are keyed by user and nonnegative start "
                  "timestamp. A session spanning two splits counts in both. Group filters use all candidates. "
                  "Source-specific counts include the rows of that source and the groups, sessions and users containing them.",""])
    for stage in RULE:
        lines.append(f"- `{stage}` — {totals.loc[('train',stage),'rule']}")
    table.to_csv(OUT/"sample_flow.csv",index=False)
    pd.DataFrame(sizes).astype({"users":"Int64"}).to_csv(OUT/"group_sizes.csv",index=False)
    (OUT/"sample_flow.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
