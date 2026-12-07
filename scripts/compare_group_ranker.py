"""Exploratory comparison on development data only. Run from the repository root."""
from final_experiment import ROOT, ID, BOOST, interval, BlockEncoder
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

PATH = ROOT/"primary"
KEY = ID+["video_id"]


def eligible(split):
    return pd.read_parquet(PATH/(split+".parquet"), filters=[("eligible_multidirection","=",True)]
                           ).sort_values(KEY,ignore_index=True)


def main():
    train = eligible("train")
    valid = eligible("validation")
    enc = BlockEncoder("SFT").fit(train)
    x, v = enc.transform(train), enc.transform(valid)
    group = train.groupby(ID,sort=False).size().to_numpy()
    assert group.sum()==len(train) and (group>=2).all() and not train.duplicated(KEY).any()
    scores = pd.read_parquet(PATH/"validation_scores.parquet",columns=KEY+["GBDT_SF","GBDT_SFT"])
    choices = valid[KEY+["long_view","direction"]].merge(scores,on=KEY,validate="1:1",how="left")
    assert choices[KEY].equals(valid[KEY]) and choices.notna().all().all()
    y = train.long_view.to_numpy()
    binary = lgb.LGBMClassifier(**BOOST).fit(x,y)
    choices["matched_classifier"] = binary.booster_.predict(v,num_threads=4)
    ranker = lgb.LGBMRanker(**BOOST,objective="lambdarank",lambdarank_truncation_level=4)
    ranker.fit(x,y,group=group)
    choices["ranker"] = ranker.booster_.predict(v,num_threads=4)
    assert np.isfinite(choices[["ranker","matched_classifier"]]).all().all()
    picks = {}
    for score in ["GBDT_SFT","GBDT_SF","matched_classifier","ranker"]:
        picks[score] = choices.sort_values([score,"video_id"],ascending=[False,True]
                                           ).drop_duplicates(ID).set_index(ID).sort_index()
    frozen = pd.read_parquet(PATH/"validation_picks.parquet").set_index(ID).sort_index()
    np.testing.assert_array_equal(picks["GBDT_SFT"].video_id,frozen.full_dynamic_video_id)
    rows = []
    for name,base in [("ranker","matched_classifier"),("ranker","GBDT_SFT"),
                      ("matched_classifier","GBDT_SFT"),("GBDT_SFT","GBDT_SF")]:
        a,b = picks[name],picks[base]
        diff = a.long_view.astype(float)-b.long_view
        lo,hi = interval(diff,a.index.get_level_values("user_id"))
        rows.append(dict(model=name,baseline=base,train_eligible_groups=len(group),train_eligible_rows=len(train),
                         groups=len(a),users=a.index.get_level_values("user_id").nunique(),
                         top1=a.long_view.mean(),baseline_top1=b.long_view.mean(),
                         difference=diff.mean(),low=lo,high=hi,same_video=a.video_id.eq(b.video_id).mean()))
    out = Path("results/exploratory")
    out.mkdir(exist_ok=True,parents=True)
    report = pd.DataFrame(rows)
    report.to_csv(out/"validation_group_ranker.csv",index=False)
    print(report.to_string(index=False))


if __name__=="__main__":
    main()
