"""Hand-crafted features: higher-order cumulants, amplitude / phase /
frequency statistics and spectral features.

Receiver assumptions for the feature front end: the symbol rate (``sps``) and
RRC roll-off are known; the carrier phase, CFO and timing are *not* known.
Symbol-rate samples are obtained with an RRC matched filter followed by a
blind choice of the sampling phase that maximises output energy.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from .signals import rrc_taps

FEATURE_NAMES = (
    "|C20|", "|C40|", "|C41|", "|C42|", "|C60|", "|C61|", "|C63|",
    "C42 (real)",
    "R1", "R2", "R4", "R8",
    "amp std (sym)", "amp kurtosis (sym)", "amp std (raw)", "gamma_max",
    "inst. freq std", "inst. freq kurtosis", "inst. freq |mean|",
    "spec peak x^2", "spec peak x^4", "spectral flatness", "in-band power", "spec peak/avg",
)


def matched_filter_symbols(z: np.ndarray, sps: int, beta: float = 0.35, span: int = 8) -> np.ndarray:
    """RRC matched filter + blind max-energy sampling phase. z: (N, L) complex."""
    taps = rrc_taps(beta, sps, span)
    y = fftconvolve(z, taps[None, :], mode="valid", axes=1)
    n_sym = y.shape[1] // sps
    y = y[:, : n_sym * sps].reshape(len(z), n_sym, sps)
    best = np.argmax(np.mean(np.abs(y) ** 2, axis=1), axis=1)
    return y[np.arange(len(z)), :, best]


def _m(s, p, q):
    return np.mean(s ** (p - q) * np.conj(s) ** q, axis=1)


def cumulants(s: np.ndarray) -> dict:
    """Normalised cumulants of zero-mean, unit-power-normalised samples. s: (N, n)."""
    s = s - s.mean(axis=1, keepdims=True)
    s = s / np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))
    m20, m21 = _m(s, 2, 0), _m(s, 2, 1)
    m22 = np.conj(m20)
    m40, m41, m42, m43 = _m(s, 4, 0), _m(s, 4, 1), _m(s, 4, 2), _m(s, 4, 3)
    m60, m61, m63 = _m(s, 6, 0), _m(s, 6, 1), _m(s, 6, 3)
    c = {
        "C20": m20,
        "C21": m21,
        "C40": m40 - 3 * m20 ** 2,
        "C41": m41 - 3 * m20 * m21,
        "C42": m42 - np.abs(m20) ** 2 - 2 * m21 ** 2,
        "C60": m60 - 15 * m20 * m40 + 30 * m20 ** 3,
        "C61": m61 - 5 * m21 * m40 - 10 * m20 * m41 + 30 * m20 ** 2 * m21,
        "C63": m63 - 9 * m21 * m42 + 12 * m21 ** 3 - 3 * m20 * m43 - 3 * m22 * m41 + 18 * m20 * m21 * m22,
    }
    # normalise by C21^(order/2) (C21 == 1 after power normalisation, kept for clarity)
    for k, v in list(c.items()):
        order = int(k[1])
        c[k] = v / m21.real ** (order / 2)
    return c


def _kurt(v):
    v = v - v.mean(axis=1, keepdims=True)
    return np.mean(v ** 4, axis=1) / (np.mean(v ** 2, axis=1) ** 2 + 1e-12)


def extract_features(z: np.ndarray, sps: int = 8, beta: float = 0.35, span: int = 8, batch: int = 2048) -> np.ndarray:
    """Feature matrix (N, len(FEATURE_NAMES)) for complex frames z (N, L)."""
    out = [
        _features_batch(z[i:i + batch], sps, beta, span) for i in range(0, len(z), batch)
    ]
    return np.concatenate(out, axis=0).astype(np.float64)


def _features_batch(z, sps, beta, span):
    n, L = z.shape
    z = z / np.sqrt(np.mean(np.abs(z) ** 2, axis=1, keepdims=True))
    s = matched_filter_symbols(z, sps, beta, span)
    s = s / np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))
    c = cumulants(s)
    f = [np.abs(c[k]) for k in ("C20", "C40", "C41", "C42", "C60", "C61", "C63")]
    f.append(c["C42"].real)
    # order-k phase concentration (invariant to a constant carrier phase)
    ph = np.angle(s)
    for k in (1, 2, 4, 8):
        f.append(np.abs(np.mean(np.exp(1j * k * ph), axis=1)))
    a = np.abs(s)
    f.append(np.std(a, axis=1) / np.mean(a, axis=1))
    f.append(_kurt(a))
    araw = np.abs(z)
    f.append(np.std(araw, axis=1) / np.mean(araw, axis=1))
    acn = araw / araw.mean(axis=1, keepdims=True) - 1
    f.append(np.max(np.abs(np.fft.fft(acn, axis=1)) ** 2, axis=1) / L)
    # instantaneous frequency on the oversampled signal
    inst_f = np.angle(z[:, 1:] * np.conj(z[:, :-1])) / (2 * np.pi)
    f.append(np.std(inst_f, axis=1) * sps)
    f.append(_kurt(inst_f))
    f.append(np.abs(np.mean(inst_f, axis=1)) * sps)
    # spectral features
    for p in (2, 4):
        spec = np.abs(np.fft.fft(z ** p, axis=1))
        f.append(np.max(spec, axis=1) / np.sum(spec, axis=1) * np.sqrt(L))
    psd = np.abs(np.fft.fft(z, axis=1)) ** 2 + 1e-12
    f.append(np.exp(np.mean(np.log(psd), axis=1)) / np.mean(psd, axis=1))
    freqs = np.abs(np.fft.fftfreq(L))
    inband = freqs <= (1 + beta) / (2 * sps)
    f.append(psd[:, inband].sum(axis=1) / psd.sum(axis=1))
    f.append(psd.max(axis=1) / psd.mean(axis=1) / L)
    return np.stack(f, axis=1)
