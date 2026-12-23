"""Evaluation metrics."""
from __future__ import annotations

import numpy as np


def accuracy_by_snr(y, pred, snr):
    return {int(s): float(np.mean(pred[snr == s] == y[snr == s])) for s in np.unique(snr)}


def confusion_matrix(y, pred, n_classes, normalise=True):
    cm = np.zeros((n_classes, n_classes), dtype=float)
    np.add.at(cm, (y, pred), 1)
    if normalise:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return cm


def per_class_accuracy_by_snr(y, pred, snr, n_classes):
    snrs = np.unique(snr)
    out = np.zeros((n_classes, len(snrs)))
    for j, s in enumerate(snrs):
        for c in range(n_classes):
            m = (snr == s) & (y == c)
            out[c, j] = np.mean(pred[m] == c) if m.any() else np.nan
    return snrs, out


def permutation_importance(predict_fn, F, y, rng, n_repeats=3):
    """Mean drop in accuracy when one feature column is shuffled."""
    base = np.mean(predict_fn(F) == y)
    imp = np.zeros(F.shape[1])
    for j in range(F.shape[1]):
        drops = []
        for _ in range(n_repeats):
            Fp = F.copy()
            Fp[:, j] = Fp[rng.permutation(len(F)), j]
            drops.append(base - np.mean(predict_fn(Fp) == y))
        imp[j] = np.mean(drops)
    return float(base), imp


def summary(acc_snr):
    vals = np.array(list(acc_snr.values()))
    return {
        "mean_acc_all_snr": float(vals.mean()),
        "acc_at_-10dB": acc_snr.get(-10),
        "acc_at_0dB": acc_snr.get(0),
        "acc_at_10dB": acc_snr.get(10),
        "acc_at_20dB": acc_snr.get(20),
        "mean_acc_snr_ge_0": float(np.mean([v for s, v in acc_snr.items() if s >= 0])),
    }
