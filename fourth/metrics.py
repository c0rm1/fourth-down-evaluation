"""Every evaluation measure from the lecture, written out (the tests check them against scikit-learn)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def confusion(y, yhat):
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    tp = int(((y == 1) & (yhat == 1)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def summary(y, yhat):
    c = confusion(y, yhat); n = sum(c.values())
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    spec = c["tn"] / (c["tn"] + c["fp"]) if c["tn"] + c["fp"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (c["tp"] + c["tn"]) / n
    po, pe = acc, ((c["tp"] + c["fp"]) * (c["tp"] + c["fn"]) + (c["fn"] + c["tn"]) * (c["fp"] + c["tn"])) / n ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {**c, "accuracy": acc, "precision": prec, "recall": rec, "specificity": spec, "f1": f1,
            "balanced_accuracy": (rec + spec) / 2, "kappa": kappa}


def roc(y, p):
    """ROC points by sweeping the threshold down through every distinct score."""
    y = np.asarray(y).astype(int); o = np.argsort(-np.asarray(p), kind="mergesort"); y, p = y[o], np.asarray(p)[o]
    distinct = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tps = np.cumsum(y)[distinct]; fps = (distinct + 1) - tps
    tpr = np.r_[0, tps / y.sum()]; fpr = np.r_[0, fps / (len(y) - y.sum())]
    return fpr, tpr


def auc(y, p):
    """AUC two ways that must agree: the trapezoid under the ROC curve, and the Mann-Whitney U statistic
    (the probability a random positive scores above a random negative)."""
    fpr, tpr = roc(y, p); trap = float(np.trapezoid(tpr, fpr))
    y = np.asarray(y).astype(int); r = stats.rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    mw = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return trap, float(mw)


def pr(y, p):
    y = np.asarray(y).astype(int); o = np.argsort(-np.asarray(p), kind="mergesort"); y = y[o]
    tp = np.cumsum(y); k = np.arange(1, len(y) + 1)
    prec = tp / k; rec = tp / y.sum()
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))          # average precision (step-wise area)
    return rec, prec, ap


def calibration(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = [(p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum())) for b in range(bins) if (idx == b).any()]
    mean_p, frac, n = map(np.array, zip(*rows))
    ece = float(np.sum(n * np.abs(mean_p - frac)) / n.sum())
    return mean_p, frac, n, ece


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p):
    p = np.clip(np.asarray(p), 1e-12, 1 - 1e-12); y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def mcnemar(y, a, b):
    """Do two classifiers make different mistakes? b01 = A right, B wrong; b10 = A wrong, B right.
    chi2 = (|b01 - b10| - 1)^2 / (b01 + b10) with continuity correction, 1 df."""
    y, a, b = map(np.asarray, (y, a, b)); ra, rb = a == y, b == y
    b01 = int((ra & ~rb).sum()); b10 = int((~ra & rb).sum())
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if b01 + b10 else 0.0
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "chi2": chi2, "p": float(stats.chi2.sf(chi2, 1))}


def bootstrap_auc_diff(y, pa, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed); y, pa, pb = map(np.asarray, (y, pa, pb)); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(auc(y[i], pa[i])[1] - auc(y[i], pb[i])[1])
    d = np.array(d); return {"mean": float(d.mean()), "ci95": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))), "p_le_0": float((d <= 0).mean())}
