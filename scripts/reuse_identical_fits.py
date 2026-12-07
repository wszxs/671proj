"""Share a fitted model only after verifying exact equality of all ordered training inputs."""
import shutil
import pandas as pd
import pyarrow.parquet as pq
from model_features import NUMERIC, CATEGORICAL
from replay_protocols import ROOT, DIRECTIONS, ID


def verify(name,block):
    path = ROOT/"primary"
    model = path/("GBDT_"+block+".joblib")
    dest = ROOT/name/model.name
    if dest.exists():
        return
    features = ["tag"]+[c for b in block for c in NUMERIC[b]+CATEGORICAL[b]]
    cols = list(dict.fromkeys(ID+["video_id","long_view","direction","is_rand","group_conflict"]+features))
    keys = ID+["video_id","long_view"]+features
    def rows(f,i):
        d = f.read_row_group(i,columns=cols).to_pandas()
        return d.loc[d.direction.isin(DIRECTIONS[1:]) & d.is_rand.eq(0) & ~d.group_conflict &
                     d.long_view.isin([0,1]),keys].reset_index(drop=True)
    baseline = pq.ParquetFile(path/"train.parquet")
    variant = pq.ParquetFile(ROOT/name/"train.parquet")
    assert baseline.num_row_groups==variant.num_row_groups
    for i in range(baseline.num_row_groups):
        pd.testing.assert_frame_equal(rows(baseline,i),rows(variant,i),check_exact=True)
    tmp = dest.with_suffix(".verified-copy")
    shutil.copyfile(model,tmp)
    tmp.replace(dest)
    print(name,model.name,"ordered training examples and feature values identical",flush=True)


if __name__=="__main__":
    for variant in ["immediate","window10","window3"]:
        verify(variant,"S")
    verify("immediate","ST")
