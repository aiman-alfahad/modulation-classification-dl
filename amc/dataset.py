"""On-the-fly synthetic dataset generation (nothing is stored on disk)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import ChannelConfig, apply_channel
from .signals import MODULATIONS, generate_waveform


@dataclass
class DatasetConfig:
    n_samples: int = 1024
    sps: int = 8
    beta: float = 0.35
    span: int = 8
    snrs: tuple = tuple(range(-10, 21, 2))
    mods: tuple = MODULATIONS
    channel: ChannelConfig = field(default_factory=ChannelConfig)


def generate_dataset(n_per_class_per_snr: int, cfg: DatasetConfig, seed: int):
    """Generate frames.

    Returns
    -------
    X : float32 array (N, 2, n_samples) with I and Q channels, unit power per frame
    y : int array (N,) class index into ``cfg.mods``
    snr : int array (N,) SNR in dB of each frame
    """
    rng = np.random.default_rng(seed)
    n_total = len(cfg.mods) * len(cfg.snrs) * n_per_class_per_snr
    X = np.empty((n_total, 2, cfg.n_samples), dtype=np.float32)
    y = np.empty(n_total, dtype=np.int64)
    snr = np.empty(n_total, dtype=np.int64)
    i = 0
    for ci, mod in enumerate(cfg.mods):
        for s in cfg.snrs:
            for _ in range(n_per_class_per_snr):
                x = generate_waveform(mod, cfg.n_samples, cfg.sps, rng, cfg.beta, cfg.span)
                x = apply_channel(x, s, cfg.channel, rng)
                X[i, 0] = x.real
                X[i, 1] = x.imag
                y[i] = ci
                snr[i] = s
                i += 1
    return X, y, snr


def to_complex(X: np.ndarray) -> np.ndarray:
    return X[:, 0].astype(np.float64) + 1j * X[:, 1].astype(np.float64)
