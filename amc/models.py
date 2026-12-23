"""Pure-numpy models: multinomial logistic regression, MLP and a small 1D-CNN.

All models share one tiny layer framework (forward / backward) and are
trained with Adam on the softmax cross-entropy loss.
"""
from __future__ import annotations

import copy
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# --------------------------------------------------------------------- layers
class Layer:
    params: list
    grads: list

    def __init__(self):
        self.params, self.grads = [], []

    def forward(self, x, train=True):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError


class Dense(Layer):
    def __init__(self, n_in, n_out, rng, dtype=np.float32, gain=2.0):
        super().__init__()
        self.W = (rng.normal(0, np.sqrt(gain / n_in), (n_in, n_out))).astype(dtype)
        self.b = np.zeros(n_out, dtype=dtype)
        self.params = [self.W, self.b]
        self.grads = [np.zeros_like(self.W), np.zeros_like(self.b)]

    def forward(self, x, train=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.grads[0][...] = self.x.T @ dout
        self.grads[1][...] = dout.sum(axis=0)
        return dout @ self.W.T


class ReLU(Layer):
    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class Conv1D(Layer):
    """'same'-padded, stride-1 1D convolution implemented with im2col."""

    def __init__(self, c_in, c_out, k, rng, dtype=np.float32):
        super().__init__()
        self.k = k
        self.W = rng.normal(0, np.sqrt(2.0 / (c_in * k)), (c_out, c_in, k)).astype(dtype)
        self.b = np.zeros(c_out, dtype=dtype)
        self.params = [self.W, self.b]
        self.grads = [np.zeros_like(self.W), np.zeros_like(self.b)]

    def forward(self, x, train=True):
        n, c, L = x.shape
        k = self.k
        self.pl = k // 2
        xp = np.pad(x, ((0, 0), (0, 0), (self.pl, k - 1 - self.pl)))
        cols = sliding_window_view(xp, k, axis=2)          # (N, C, L, K)
        cols = cols.transpose(0, 2, 1, 3).reshape(n * L, c * k)
        self.cols, self.shape = cols, x.shape
        out = cols @ self.W.reshape(self.W.shape[0], -1).T + self.b
        return out.reshape(n, L, -1).transpose(0, 2, 1)

    def backward(self, dout):
        n, c, L = self.shape
        k, f = self.k, self.W.shape[0]
        d = dout.transpose(0, 2, 1).reshape(n * L, f)
        self.grads[0][...] = (d.T @ self.cols).reshape(self.W.shape)
        self.grads[1][...] = d.sum(axis=0)
        dcols = (d @ self.W.reshape(f, -1)).reshape(n, L, c, k)
        dxp = np.zeros((n, c, L + k - 1), dtype=dout.dtype)
        for j in range(k):
            dxp[:, :, j:j + L] += dcols[:, :, :, j].transpose(0, 2, 1)
        return dxp[:, :, self.pl:self.pl + L]


class MaxPool1D(Layer):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, train=True):
        n, c, L = x.shape
        xr = x[:, :, : (L // self.p) * self.p].reshape(n, c, L // self.p, self.p)
        self.idx = np.argmax(xr, axis=-1)
        self.shape = x.shape
        return np.take_along_axis(xr, self.idx[..., None], -1)[..., 0]

    def backward(self, dout):
        n, c, L = self.shape
        dx = np.zeros((n, c, L // self.p, self.p), dtype=dout.dtype)
        np.put_along_axis(dx, self.idx[..., None], dout[..., None], -1)
        out = np.zeros(self.shape, dtype=dout.dtype)
        out[:, :, : (L // self.p) * self.p] = dx.reshape(n, c, -1)
        return out


class GlobalAvgPool(Layer):
    def forward(self, x, train=True):
        self.L = x.shape[2]
        return x.mean(axis=2)

    def backward(self, dout):
        return np.repeat(dout[:, :, None] / self.L, self.L, axis=2)


class Dropout(Layer):
    def __init__(self, rate, rng):
        super().__init__()
        self.rate, self.rng = rate, rng

    def forward(self, x, train=True):
        if not train or self.rate <= 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.rate).astype(x.dtype) / (1 - self.rate)
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


# ----------------------------------------------------------------- utilities
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    p = softmax(logits)
    n = len(y)
    loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))
    d = p.copy()
    d[np.arange(n), y] -= 1
    return loss, d / n


class Standardiser:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


class Network:
    """Sequential network trained with Adam + optional L2 weight decay."""

    def __init__(self, layers, n_classes, lr=1e-3, weight_decay=0.0, batch_size=128, dtype=np.float32, seed=0,
                 lr_decay=0.95):
        self.layers = layers
        self.lr_decay = lr_decay
        self.n_classes = n_classes
        self.lr, self.wd, self.bs, self.dtype = lr, weight_decay, batch_size, dtype
        self.rng = np.random.default_rng(seed)
        self.history = []

    # parameters --------------------------------------------------------
    def _params(self):
        return [(p, g) for l in self.layers for p, g in zip(l.params, l.grads)]

    def get_weights(self):
        return [p.copy() for p, _ in self._params()]

    def set_weights(self, ws):
        for (p, _), w in zip(self._params(), ws):
            p[...] = w

    def n_params(self):
        return int(sum(p.size for p, _ in self._params()))

    # forward / backward ----------------------------------------------
    def forward(self, x, train=False):
        for l in self.layers:
            x = l.forward(x, train=train)
        return x

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)
        return d

    def loss_and_grad(self, x, y):
        logits = self.forward(x, train=True)
        loss, d = cross_entropy(logits, y)
        self.backward(d.astype(self.dtype))
        return loss

    def predict_proba(self, X, batch=512):
        out = [softmax(self.forward(X[i:i + batch].astype(self.dtype), train=False)) for i in range(0, len(X), batch)]
        return np.concatenate(out, axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))

    # training ------------------------------------------------------------
    def fit(self, X, y, epochs=10, X_val=None, y_val=None, verbose=False):
        X = X.astype(self.dtype)
        params = self._params()
        m = [np.zeros_like(p) for p, _ in params]
        v = [np.zeros_like(p) for p, _ in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        best_acc, best_w = -1.0, None
        lr = self.lr
        for ep in range(epochs):
            t0 = time.time()
            order = self.rng.permutation(len(X))
            losses = []
            for i in range(0, len(X), self.bs):
                idx = order[i:i + self.bs]
                losses.append(self.loss_and_grad(X[idx], y[idx]))
                t += 1
                for j, (p, g) in enumerate(params):
                    if self.wd and p.ndim > 1:
                        g = g + self.wd * p
                    m[j] = b1 * m[j] + (1 - b1) * g
                    v[j] = b2 * v[j] + (1 - b2) * g * g
                    mh = m[j] / (1 - b1 ** t)
                    vh = v[j] / (1 - b2 ** t)
                    p -= (lr * mh / (np.sqrt(vh) + eps)).astype(p.dtype)
            lr *= self.lr_decay  # exponential learning-rate decay per epoch
            rec = {"epoch": ep + 1, "loss": float(np.mean(losses)), "time_s": round(time.time() - t0, 2)}
            if X_val is not None:
                acc = self.score(X_val, y_val)
                rec["val_acc"] = acc
                if acc > best_acc:
                    best_acc, best_w = acc, self.get_weights()
            self.history.append(rec)
            if verbose:
                print(f"    epoch {rec['epoch']:3d} loss {rec['loss']:.4f}"
                      + (f" val_acc {rec['val_acc']:.4f}" if 'val_acc' in rec else "") + f" ({rec['time_s']}s)", flush=True)
        if best_w is not None:
            self.set_weights(best_w)  # keep the epoch with best validation accuracy
        return self


# ------------------------------------------------------------- model zoo
class FeatureModel:
    """Standardiser + Network on the hand-crafted feature vector."""

    def __init__(self, net):
        self.net = net
        self.scaler = Standardiser()

    def fit(self, F, y, epochs, F_val=None, y_val=None, verbose=False):
        self.scaler.fit(F)
        Fv = None if F_val is None else self.scaler.transform(F_val)
        self.net.fit(self.scaler.transform(F), y, epochs, Fv, y_val, verbose=verbose)
        return self

    def predict_proba(self, F):
        return self.net.predict_proba(self.scaler.transform(F))

    def predict(self, F):
        return np.argmax(self.predict_proba(F), axis=1)


def make_logreg(n_features, n_classes, seed=0, lr=1e-2, weight_decay=1e-4):
    rng = np.random.default_rng(seed)
    net = Network([Dense(n_features, n_classes, rng, gain=1.0)], n_classes, lr=lr,
                  weight_decay=weight_decay, batch_size=256, seed=seed, lr_decay=0.97)
    return FeatureModel(net)


def make_mlp(n_features, n_classes, hidden=(128, 64), seed=0, lr=2e-3, weight_decay=1e-4, dropout=0.1):
    rng = np.random.default_rng(seed)
    layers, n_in = [], n_features
    for h in hidden:
        layers += [Dense(n_in, h, rng), ReLU(), Dropout(dropout, rng)]
        n_in = h
    layers.append(Dense(n_in, n_classes, rng, gain=1.0))
    net = Network(layers, n_classes, lr=lr, weight_decay=weight_decay, batch_size=128, seed=seed, lr_decay=0.97)
    return FeatureModel(net)


def make_cnn(n_classes, seed=0, lr=2e-3, channels=(16, 32, 48), batch_size=64, dtype=np.float32):
    """Small 1D-CNN on raw I/Q (input shape (N, 2, L))."""
    rng = np.random.default_rng(seed)
    c1, c2, c3 = channels
    layers = [
        Conv1D(2, c1, 7, rng, dtype), ReLU(), MaxPool1D(4),
        Conv1D(c1, c2, 5, rng, dtype), ReLU(), MaxPool1D(4),
        Conv1D(c2, c3, 3, rng, dtype), ReLU(),
        GlobalAvgPool(),
        Dense(c3, 64, rng, dtype), ReLU(), Dropout(0.1, rng),
        Dense(64, n_classes, rng, dtype, gain=1.0),
    ]
    return Network(layers, n_classes, lr=lr, weight_decay=1e-4, batch_size=batch_size, dtype=dtype, seed=seed,
                   lr_decay=0.85)
