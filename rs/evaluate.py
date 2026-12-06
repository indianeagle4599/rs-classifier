"""Shared metrics and LR head used by cross_eval and timing."""
import functools
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)
CS = [0.001, 0.01, 0.1, 1.0]
N_BOOT = 1000
rng = np.random.default_rng(0)


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else np.nan


def boot(df, stat, n=N_BOOT):
    """95% interval by resampling SPEAKERS (with replacement), not clips."""
    groups = [g.index.values for _, g in df.groupby("speaker_id")]
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(stat(df.loc[idx]))
    vals = np.array(vals, float)
    return [round(float(np.nanpercentile(vals, 2.5)), 3), round(float(np.nanpercentile(vals, 97.5)), 3)]


def summary(df):
    acc = lambda d: accuracy_score(d.y, d.p >= 0.5)
    au = lambda d: auc(d.y.values, d.p.values)
    return {"n": len(df), "acc": round(acc(df), 3), "acc_ci": boot(df, acc),
            "auroc": round(au(df), 3), "auroc_ci": boot(df, au)}


def pick_layer_and_C(F, y, tr, va):
    if F.ndim == 3:
        scores = {L: auc(y[va], lr(0.01).fit(F[tr, L], y[tr]).predict_proba(F[va, L])[:, 1]) for L in range(F.shape[1])}
        layer = max(scores, key=scores.get)
        X = F[:, layer]
        extra = {"layer": layer, "val_auroc_by_layer": {int(k): round(v, 3) for k, v in scores.items()}}
    else:
        layer, X, extra = None, F, {"layer": None}
    C = max(CS, key=lambda c: auc(y[va], lr(c).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]))
    extra["C"] = C
    return X, layer, extra
