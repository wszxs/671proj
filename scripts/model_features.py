"""Training-only encoders, shared by the logistic and boosted models."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder

NUMERIC = {"S": ["static_duration_ms", "age_days"],
           "F": ["recent_feedback_n", "recent_long_rate", "topic_feedback_n", "topic_long_rate"],
           "T": ["topic_streak", "switch_rate", "topic_recency_groups"]}
CATEGORICAL = {"S": ["video_type", "exposure_hour"], "F": ["prior_topic_feedback"],
               "T": ["direction"]}
LOG_SCALE = {"static_duration_ms", "age_days", "recent_feedback_n", "topic_feedback_n", "topic_streak"}
INPUT = sorted({"tag"} | {x for block in [NUMERIC, CATEGORICAL]
                          for values in block.values() for x in values})


def tag_set(value):
    return {tok.strip() for tok in str(value).split(",") if tok.strip() and tok.strip() != "-1"}


def numeric_values(series, name):
    values = series.to_numpy(dtype=np.float32, copy=True)
    values[values < 0] = np.nan
    if name == "static_duration_ms":
        values[values == 0] = np.nan
    return np.log1p(values) if name in LOG_SCALE else values


class BlockEncoder:
    def __init__(self, blocks):
        self.blocks = blocks

    def fit(self, frame):
        self.nums = [n for b in self.blocks for n in NUMERIC[b]]
        self.cats = [n for b in self.blocks for n in CATEGORICAL[b]]
        self.onehot = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        self.onehot.fit(frame[self.cats])
        vocab = sorted({tag for value in frame.tag.dropna().unique() for tag in tag_set(value)})
        self.tags = {v:i for i,v in enumerate(vocab)}
        self.stats = {}
        for name in self.nums:
            values = numeric_values(frame[name], name)
            med = float(np.nanmedian(values))
            values[np.isnan(values)] = med
            self.stats[name] = (med, float(values.mean()), max(float(values.std()), 1e-5))
        return self

    def transform(self, frame):
        codes, distinct = pd.factorize(frame.tag.fillna(""))
        rows, cols = [], []
        for i, value in enumerate(distinct):
            tags = tag_set(value)
            indices = {self.tags.get(tag, len(self.tags)) for tag in tags} or {len(self.tags)}
            for j in indices:
                rows.append(i)
                cols.append(j)
        tag_matrix = sparse.csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),
                                       shape=(len(distinct),len(self.tags)+1))[codes]
        parts = [tag_matrix, self.onehot.transform(frame[self.cats])]
        for name in self.nums:
            values = numeric_values(frame[name],name)
            missing = np.isnan(values)
            med, mean, sd = self.stats[name]
            values[missing] = med
            parts.append(sparse.csr_matrix(((values-mean)/sd).reshape(-1,1)))
            parts.append(sparse.csr_matrix(missing.astype(np.float32).reshape(-1,1)))
        return sparse.hstack(parts,format="csr",dtype=np.float32)
