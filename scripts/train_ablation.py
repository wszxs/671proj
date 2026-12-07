"""Fit eight full-cohort configurations. Evaluation uses cached validation predictions."""
import os
import argparse
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "4"
import gc
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import lightgbm
import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from model_features import INPUT, BlockEncoder

ART = Path("data/processed/models")
OUT = Path("results/modeling")
FEATURES = Path("data/processed/features")
KEY = ["user_id","time_ms","video_id"]
SEED = 671
LOGISTIC = dict(C=1.,solver="lbfgs",max_iter=500,tol=1e-6,random_state=SEED)
BOOST = dict(n_estimators=100,learning_rate=.075,num_leaves=31,min_child_samples=300,
             n_jobs=4,random_state=SEED,deterministic=True,force_col_wise=True,verbosity=-1)


def cohort(split):
    cols = list(dict.fromkeys(KEY+INPUT+["long_view"]))
    table = pq.read_table(FEATURES/(split+".parquet"),columns=cols,filters=[
        ("tab","=",1),("is_rand","=",0),("group_conflict","=",False),
        ("direction","in",["continue","return","explore"]),("long_view","in",[0,1])])
    frame = table.to_pandas()
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate candidate keys in "+split)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true",help="Reuse completed fits from this dataset and configuration")
    args = parser.parse_args()
    ART.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    train, val = cohort("train"), cohort("validation")
    assert (len(train),len(val))==(3440179,933065)
    y = train.long_view.to_numpy(dtype="int8")
    base = float(y.mean())
    conf = {"seed":SEED,"tab":1,"train_rows":len(y),"validation_rows":len(val),
            "train_prevalence":base,"logistic":LOGISTIC,"boost":BOOST,"input_whitelist":INPUT,
            "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,
                        "lightgbm":lightgbm.__version__,"numpy":np.__version__,"pandas":pd.__version__,
                        "scipy":scipy.__version__,"pyarrow":pyarrow.__version__}}
    if args.resume:
        prior = json.loads((OUT/"config.json").read_text())
        if any(prior.get(k)!=v for k,v in conf.items()):
            raise ValueError("Existing run configuration does not match")
        conf = prior
    (OUT/"config.json").write_text(json.dumps(conf,indent=2))
    pred = val[KEY+["direction","long_view"]].copy()
    pred["constant"] = base
    for blocks in ["S","SF","ST","SFT"]:
        start = perf_counter()
        enc = BlockEncoder(blocks).fit(train)
        X, V = enc.transform(train), enc.transform(val)
        prep_secs = perf_counter()-start
        for family in ["LR","GBDT"]:
            name = family+"_"+blocks
            dest = ART/(name+".joblib")
            if args.resume and name in conf and dest.exists():
                saved = joblib.load(dest)
                proba = saved["model"].predict_proba(V)[:,1]
                sample = val.iloc[::1009]
                np.testing.assert_allclose(saved["model"].predict_proba(saved["encoder"].transform(sample))[:,1],
                                           proba[::1009],atol=1e-10)
                pred[name] = proba
                model = saved["model"]
                print("Verified existing fit",name,flush=True)
                continue
            # Static fit converges with L-BFGS. The history blocks are more
            # collinear; use a Newton solver for the same L2 objective.
            lr = LOGISTIC if blocks=="S" else {**LOGISTIC,"solver":"newton-cg","max_iter":100}
            model = LogisticRegression(**lr) if family=="LR" else lightgbm.LGBMClassifier(**BOOST)
            start = perf_counter()
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X.astype(np.float64) if family=="LR" and blocks!="S" else X,y)
            if any(issubclass(w.category,ConvergenceWarning) for w in notes):
                # The convex penalized likelihood is unchanged. Finish with a
                # double-precision Newton-CG solver if the first-order iteration cap binds.
                model = LogisticRegression(**{**LOGISTIC,"solver":"newton-cg","max_iter":200})
                with warnings.catch_warnings():
                    warnings.simplefilter("error",ConvergenceWarning)
                    model.fit(X.astype(np.float64),y)
            fit_secs = perf_counter()-start
            # Round-trip the persisted pipeline on raw inputs before accepting its predictions.
            joblib.dump({"encoder":enc,"model":model},dest,compress=3)
            proba = model.predict_proba(V)[:,1]
            saved = joblib.load(dest)
            sample = val.iloc[::1009]
            check = saved["model"].predict_proba(saved["encoder"].transform(sample))[:,1]
            np.testing.assert_allclose(check,proba[::1009],atol=1e-10)
            assert np.isfinite(proba).all() and (proba>=0).all() and (proba<=1).all()
            pred[name] = proba
            conf[name] = {"fit_seconds":fit_secs,"encode_seconds_shared":prep_secs,
                          "solver":model.solver if family=="LR" else "lightgbm",
                          "columns":X.shape[1],"iterations":int(np.asarray(model.n_iter_).ravel()[0])}
            (OUT/"config.json").write_text(json.dumps(conf,indent=2))
            print(name,round(fit_secs,1),"seconds",flush=True)
        del X,V,model,saved
        gc.collect()
    tmp = ART/"validation_predictions.tmp"
    pred.to_parquet(tmp,compression="zstd",index=False)
    tmp.replace(ART/"validation_predictions.parquet")


if __name__=="__main__":
    main()
