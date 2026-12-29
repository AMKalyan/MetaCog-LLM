"""Calibration (ML) + metacognitive sensitivity (cognitive science)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def ece(conf, correct, n_bins=10):
    """Expected Calibration Error: gap between confidence and accuracy, weighted by bin size."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def brier(conf, correct):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2))


def type2_auroc(conf, correct):
    """Metacognitive sensitivity: P(confidence on a correct trial > on an incorrect trial).
    0.5 = confidence carries no information about correctness."""
    correct = np.asarray(correct, int)
    if correct.min() == correct.max():
        return float("nan")
    return float(roc_auc_score(correct, np.asarray(conf, float)))


def bootstrap_ci(fn, conf, correct, n_boot=1000, seed=0):
    conf, correct = np.asarray(conf, float), np.asarray(correct, int)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(conf), len(conf))
        v = fn(conf[idx], correct[idx])
        if not np.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def reliability_curve(conf, correct, n_bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    return xs, ys, ns


def summarize(conf, correct):
    conf, correct = np.asarray(conf, float), np.asarray(correct, int)
    acc = float(correct.mean())
    auroc_lo, auroc_hi = bootstrap_ci(type2_auroc, conf, correct)
    ece_lo, ece_hi = bootstrap_ci(ece, conf, correct)
    return {
        "n": len(conf), "accuracy": acc, "mean_conf": float(conf.mean()),
        "overconfidence": float(conf.mean()) - acc,
        "ece": ece(conf, correct), "ece_lo": ece_lo, "ece_hi": ece_hi,
        "brier": brier(conf, correct),
        "type2_auroc": type2_auroc(conf, correct), "auroc_lo": auroc_lo, "auroc_hi": auroc_hi,
    }
