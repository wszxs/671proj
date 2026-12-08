"""Seeded, direction-first spot check and independent all-group policy summaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY = Path("data/processed/final_experiment/primary")
FINAL = Path("results/final")
KEY = ["user_id","time_ms"]
SEED = 671
N = 500


def verify(split, rank):
    saved = pd.read_parquet(PRIMARY/f"{split}_picks.parquet").set_index(KEY,verify_integrity=True).sort_index()
    rng = np.random.default_rng(SEED)
    sampled = saved.iloc[rng.choice(len(saved),size=N,replace=False)]
    candidates = pd.read_parquet(PRIMARY/f"{split}_scores.parquet",filters=[("eligible_multidirection","=",True)],
                                 columns=KEY+["direction","long_view","video_id","GBDT_SFT","GBDT_S"])
    sample = candidates.merge(sampled[[]],left_on=KEY,right_index=True,validate="m:1")
    if sample.duplicated(KEY+["video_id"]).any() or len(sample[KEY].drop_duplicates())!=N:
        raise ValueError(f"{split}: missing groups or duplicate candidate keys")
    for key,g in sample.groupby(KEY,sort=False):
        reference = sampled.loc[key]
        counts = g.direction.value_counts()
        if len(g)!=reference.n_candidates or any(counts.get(d,0)!=reference[d] for d in rank):
            raise ValueError(f"{split} {key}: candidate counts differ")
        for col,model in [("GBDT_SFT","full"),("GBDT_S","static")]:
            if not g[col].between(0,1).all():
                raise ValueError(f"{split} {key}: invalid {col} scores")
            def priority(row):
                return (-getattr(row,col),row.video_id)
            winners = {direction:min(rows.itertuples(),key=priority)
                       for direction,rows in g.groupby("direction",observed=True)}
            best = min(winners.values(),key=priority)
            historical = next(winners[d] for d in rank if d in winners)
            for policy,row in [("dynamic",best),("historical",historical)]:
                for field in ["video_id","direction","long_view"]:
                    label = f"{model}_{policy}_{field}"
                    if getattr(row,field)!=reference[label]:
                        raise ValueError(f"{split} {key} {label}: got {getattr(row,field)}, expected {reference[label]}")
    summary = pd.read_csv(FINAL/f"primary_{split}_policies.csv").query("slice=='all'").set_index(
        ["policy","baseline"],verify_integrity=True)
    baselines = ["full_historical","static_dynamic","static_historical"]
    if set(summary.index)!={("full_dynamic",base) for base in baselines}:
        raise ValueError(f"{split}: unexpected published policy comparisons")
    for base in baselines:
        a,b = saved.full_dynamic_long_view.astype(float),saved[base+"_long_view"]
        values = dict(groups=len(saved),users=saved.index.get_level_values("user_id").nunique(),
                      selected_rate=a.mean(),baseline_rate=b.mean(),gain=(a-b).mean())
        ref = summary.loc[("full_dynamic",base)]
        for field,value in values.items():
            if not np.isclose(value,ref[field],atol=1e-12,rtol=0):
                raise ValueError(f"{split} {base} {field}: got {value}, expected {ref[field]}")
    return dict(split=split,seed=SEED,groups_checked=N,policies_checked=4,mismatches=0,policy_summary_match=True)


def main():
    rank = json.loads((FINAL/"protocol_lock.json").read_text())["protocols"]["primary"]["rank"]
    results = pd.DataFrame([verify(split,rank) for split in ("validation","test")])
    results.to_csv(FINAL/"pick_spot_check.csv",index=False)
    print(results.to_string(index=False))


if __name__=="__main__":
    main()
