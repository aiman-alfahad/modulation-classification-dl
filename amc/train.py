"""Training helpers."""
from __future__ import annotations

import time

import numpy as np

from .models import make_cnn, make_logreg, make_mlp


def train_val_split(n, val_fraction, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    return order[n_val:], order[:n_val]


def train_feature_model(kind, F, y, F_val, y_val, n_classes, epochs, seed=0, verbose=False):
    if kind == "logreg":
        model = make_logreg(F.shape[1], n_classes, seed=seed)
    elif kind == "mlp":
        model = make_mlp(F.shape[1], n_classes, seed=seed)
    else:
        raise ValueError(kind)
    t0 = time.time()
    model.fit(F, y, epochs, F_val, y_val, verbose=verbose)
    return model, {"train_time_s": round(time.time() - t0, 1), "n_params": model.net.n_params(),
                   "epochs": epochs, "history": model.net.history}


def train_cnn(X, y, X_val, y_val, n_classes, epochs, seed=0, verbose=False):
    model = make_cnn(n_classes, seed=seed)
    t0 = time.time()
    model.fit(X, y, epochs, X_val, y_val, verbose=verbose)
    return model, {"train_time_s": round(time.time() - t0, 1), "n_params": model.n_params(),
                   "epochs": epochs, "history": model.history}
