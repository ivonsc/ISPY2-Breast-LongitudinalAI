"""Evaluation utilities: AUROC with bootstrap CIs, paired DeLong test, threshold selection,
threshold-dependent metrics and calibration. Model-agnostic: only needs labels and probabilities."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)


# --- thresholds --------------------------------------------------------------
def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (choose on VALIDATION only)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def threshold_metrics(y, p, thr):
    yhat = (np.asarray(p) >= thr).astype(int)
    y = np.asarray(y)
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    return dict(threshold=thr,
                recall_pcr=recall_score(y, yhat, zero_division=0),
                precision_pcr=precision_score(y, yhat, zero_division=0),
                f1_pcr=f1_score(y, yhat, zero_division=0),
                specificity=tn / (tn + fp) if (tn + fp) else np.nan)


# --- bootstrap -----------------------------------------------------------------
def bootstrap_ci(y, p, fn=roc_auc_score, n_boot=2000, seed=0, alpha=0.05):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(y[idx], p[idx]))
    return tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def bootstrap_diff_ci(y, p1, p2, fn=roc_auc_score, n_boot=2000, seed=0, alpha=0.05):
    """Paired bootstrap CI for fn(p1) - fn(p2) on the same patients."""
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        d.append(fn(y[idx], p1[idx]) - fn(y[idx], p2[idx]))
    return tuple(np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


# --- DeLong (Sun & Xu 2014) ----------------------------------------------------
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, p1, p2):
    """Paired DeLong test. Returns (auc1, auc2, p_value)."""
    y = np.asarray(y)
    order = np.argsort(-y, kind="mergesort")
    preds = np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    n = len(y) - m
    tx = np.array([_midrank(r) for r in preds[:, :m]])
    ty = np.array([_midrank(r) for r in preds[:, m:]])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 1e-12:                       # identical (or near-identical) rankings
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


# --- calibration ---------------------------------------------------------------
def calibration_table(y, p, n_bins=5):
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame(dict(mean_predicted=mean_pred, observed_rate=frac_pos))


# --- one-call summary ----------------------------------------------------------
def summarize(model_name, y_val, p_val, y_test, p_test, n_boot=2000):
    """Full row for the main results table. Threshold is chosen on validation."""
    thr = youden_threshold(y_val, p_val)
    lo, hi = bootstrap_ci(y_test, p_test, n_boot=n_boot)
    row = dict(model=model_name, n_test=len(y_test), n_pcr=int(np.sum(y_test)),
               auroc=roc_auc_score(y_test, p_test), auroc_ci_low=lo, auroc_ci_high=hi,
               brier=brier_score_loss(y_test, p_test))
    row.update(threshold_metrics(y_test, p_test, thr))
    return row


# --- repeated cross-validation ---------------------------------------------------
def corrected_resampled_ttest(diffs, n_train, n_test, alpha=0.05):
    """Nadeau & Bengio (2003) corrected resampled t-test for J paired per-fold differences (e.g. 5 folds x 3 repeats):
    var = (1 / J + n_test / n_train) * s^2 (s^2 = sample variance of the differences, ddof 1), t with J - 1 df.
    n_train / n_test = (mean) sizes of the training and test parts of a fold. Returns dict(mean, sd, t, p, ci_low,
    ci_high, J); p two-sided, CI = mean -/+ t_{1-alpha/2, J-1} * sqrt(var)."""
    d = np.asarray(diffs, float)
    J = len(d)
    if J < 2:
        raise ValueError("need at least 2 differences")
    m, s2 = float(d.mean()), float(d.var(ddof=1))
    se = float(np.sqrt((1 / J + n_test / n_train) * s2))
    if se == 0:
        t, p = (0.0, 1.0) if m == 0 else (float(np.sign(m) * np.inf), 0.0)
    else:
        t = m / se
        p = float(2 * stats.t.sf(abs(t), J - 1))
    q = float(stats.t.ppf(1 - alpha / 2, J - 1))
    return dict(mean=m, sd=float(np.sqrt(s2)), t=float(t), p=p, ci_low=m - q * se, ci_high=m + q * se, J=J)
