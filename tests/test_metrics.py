import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ispy2pcr.eval.metrics import bootstrap_ci, delong_test, summarize, youden_threshold  # noqa: E402


def _data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p1 = np.clip(0.3 * y + rng.normal(0.35, 0.2, n), 0, 1)
    p2 = rng.uniform(0, 1, n)
    return y, p1, p2


def test_delong_matches_sklearn_auc():
    y, p1, p2 = _data()
    a1, a2, pval = delong_test(y, p1, p2)
    assert abs(a1 - roc_auc_score(y, p1)) < 1e-9
    assert abs(a2 - roc_auc_score(y, p2)) < 1e-9
    assert pval < 0.05


def test_delong_identical_models():
    y, p1, _ = _data()
    _, _, pval = delong_test(y, p1, p1 + 1e-12 * np.arange(len(p1)))
    assert pval > 0.5


def test_bootstrap_ci_contains_auc():
    y, p1, _ = _data()
    lo, hi = bootstrap_ci(y, p1, n_boot=500)
    assert lo < roc_auc_score(y, p1) < hi


def test_summarize_uses_val_threshold():
    y, p1, _ = _data()
    row = summarize("m", y[:100], p1[:100], y[100:], p1[100:], n_boot=200)
    assert row["threshold"] == youden_threshold(y[:100], p1[:100])
    assert 0 <= row["recall_pcr"] <= 1
