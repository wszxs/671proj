"""Recompute the original validation metrics and quantify timestamp ambiguity."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    out = Path("results/final")
    original = pd.read_parquet("data/processed/models/validation_predictions.parquet")
    metrics = pd.read_csv("results/modeling/validation_metrics.csv").query("direction=='all'")
    errors = []
    for row in metrics.itertuples():
        score = original[row.model]
        errors.append([abs(((score-original.long_view)**2).mean()-row.brier),
                       abs(roc_auc_score(original.long_view,score)-row.roc_auc)])
    np.testing.assert_allclose(errors,0,atol=1e-12)
    key = ["user_id","time_ms","video_id"]
    raw = pd.read_parquet("data/processed/features/validation.parquet",filters=[("tab","=",1)],
            columns=key+["previous_time_ms","exposure_hour","play_time_ms"])
    duration = raw.groupby(["user_id","time_ms"]).play_time_ms.max().rename("previous_max_play_ms")
    matched = original[key].merge(raw,on=key,validate="1:1")
    previous = duration.reindex(pd.MultiIndex.from_frame(matched[["user_id","previous_time_ms"]])).to_numpy()
    found = np.isfinite(previous)
    overlap = (previous>matched.time_ms-matched.previous_time_ms).to_numpy()
    audit = dict(validation_rows=len(original),models_reproduced=len(errors),
                 max_brier_error=float(np.max(errors,axis=0)[0]),max_auc_error=float(np.max(errors,axis=0)[1]),
                 hour_discrepancies=int((matched.exposure_hour!=(matched.time_ms//3600000+8)%24).sum()),
                 previous_groups_matched_rows=int(found.sum()),overlap_proxy_rows=int(overlap[found].sum()),
                 overlap_denominator="validation exposures whose preceding group is available in the same validation file")
    for name in ["primary","immediate"]:
        f = pd.read_parquet(Path("data/processed/final_experiment")/name/"validation.parquet",
            columns=key+["recent_feedback_n"])
        d = original[key].merge(f,validate="1:1")
        audit[name+"_at_least_one_historical_feedback_share"] = float(d.recent_feedback_n.gt(0).mean())
    out.mkdir(exist_ok=True,parents=True)
    (out/"validation_audit.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=="__main__":
    main()
