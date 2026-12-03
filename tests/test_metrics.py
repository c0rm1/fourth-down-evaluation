import sys
from pathlib import Path

import numpy as np
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).parents[1]))
from fourth import metrics as M

rng = np.random.default_rng(0)
Y = (rng.random(500) < .2).astype(int); P = np.clip(Y * .3 + rng.random(500) * .7, 0, 1)


def test_summary_matches_sklearn():
    s = M.summary(Y, P >= .5)
    assert abs(s["precision"] - skm.precision_score(Y, P >= .5)) < 1e-12 and abs(s["recall"] - skm.recall_score(Y, P >= .5)) < 1e-12
    assert abs(s["kappa"] - skm.cohen_kappa_score(Y, P >= .5)) < 1e-12 and abs(s["f1"] - skm.f1_score(Y, P >= .5)) < 1e-12


def test_auc_two_ways_and_sklearn():
    trap, mw = M.auc(Y, P)
    assert abs(trap - mw) < 1e-9 and abs(mw - skm.roc_auc_score(Y, P)) < 1e-9


def test_average_precision_matches_sklearn():
    assert abs(M.pr(Y, P)[2] - skm.average_precision_score(Y, P)) < 1e-9


def test_brier_and_log_loss():
    assert abs(M.brier(Y, P) - skm.brier_score_loss(Y, P)) < 1e-12 and abs(M.log_loss(Y, P) - skm.log_loss(Y, P)) < 1e-9


def test_always_negative_is_accurate_but_useless():
    s = M.summary(Y, np.zeros_like(Y))
    assert s["accuracy"] == 1 - Y.mean() and s["recall"] == 0 and s["kappa"] == 0


def test_mcnemar_identical_models():
    r = M.mcnemar(Y, P >= .5, P >= .5); assert r["chi2"] == 0 and r["p"] == 1.0
