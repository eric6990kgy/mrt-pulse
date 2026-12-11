"""M6: non-negative stacking of the base models' out-of-sample predictions (weights >= 0, sum to 1).
Fold k's weights are learned only from the predictions of folds before k (time-ordered stacking)."""
import numpy as np
from scipy.optimize import nnls


def nnls_weights(P, y, penalty=1e3):
    """least squares P @ w ~ y with w >= 0 and sum(w) = 1 (sum constraint as a heavily weighted extra row)"""
    P, y = np.asarray(P, float), np.asarray(y, float)
    lam = penalty * np.sqrt((y ** 2).sum() / len(y))
    A = np.vstack([P, np.full(P.shape[1], lam)])
    b = np.r_[y, lam]
    w, _ = nnls(A, b)
    return w / w.sum()


def stack(preds, order, cols):
    """preds: fold -> frame with n and the base-model columns (out-of-sample). For each fold after the first,
    learn NNLS weights on all earlier folds and combine. Returns fold -> {weights, learned_on, pred}."""
    out = {}
    for i, f in enumerate(order):
        if i == 0:
            continue
        past = order[:i]
        hist = np.vstack([preds[k][cols].values for k in past])
        y = np.concatenate([preds[k].n.values for k in past])
        w = nnls_weights(hist, y)
        out[f] = {"weights": w, "learned_on": list(past), "pred": preds[f][cols].values @ w}
    return out
