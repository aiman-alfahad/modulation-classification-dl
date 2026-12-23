"""Channel and receiver-front-end impairments."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class ChannelConfig:
    cfo_max: float = 5e-5          # max |carrier frequency offset| in cycles/sample
    random_phase: bool = True      # uniform carrier phase in [0, 2*pi)
    phase_noise_std: float = 0.005  # Wiener phase-noise increment std (rad/sample); 0 disables
    timing_offset: bool = True     # uniform fractional sample delay in [0, 1)
    multipath: bool = False        # few-tap Rayleigh channel
    multipath_delays: tuple = (0, 3, 7)    # tap delays in samples
    multipath_decay: float = 4.0   # exponential power-delay profile constant (samples)

    def to_dict(self):
        d = asdict(self)
        d["multipath_delays"] = list(self.multipath_delays)
        return d


def normalise_power(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def fractional_delay(x: np.ndarray, delay: float) -> np.ndarray:
    """Delay by a (fractional) number of samples using an FFT phase ramp (circular)."""
    n = len(x)
    f = np.fft.fftfreq(n)
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * delay))


def apply_cfo(x: np.ndarray, cfo: float, phase: float = 0.0) -> np.ndarray:
    n = np.arange(len(x))
    return x * np.exp(1j * (2 * np.pi * cfo * n + phase))


def apply_phase_noise(x: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    if std <= 0:
        return x
    return x * np.exp(1j * np.cumsum(rng.normal(0.0, std, len(x))))


def rayleigh_multipath(x: np.ndarray, rng: np.random.Generator, delays=(0, 3, 7), decay=4.0) -> np.ndarray:
    delays = np.asarray(delays)
    p = np.exp(-delays / decay)
    p = p / p.sum()
    taps = np.sqrt(p / 2) * (rng.normal(size=len(p)) + 1j * rng.normal(size=len(p)))
    h = np.zeros(delays.max() + 1, dtype=complex)
    h[delays] = taps
    return np.convolve(x, h)[: len(x)]


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator, signal_power: float | None = None) -> np.ndarray:
    """Add complex white Gaussian noise so that P_signal / P_noise = snr_db (per sample)."""
    if signal_power is None:
        signal_power = float(np.mean(np.abs(x) ** 2))
    nvar = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(nvar / 2) * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
    return x + noise


def apply_channel(x: np.ndarray, snr_db: float, cfg: ChannelConfig, rng: np.random.Generator) -> np.ndarray:
    """Full impairment chain. Input should be unit power; output is unit power."""
    if cfg.timing_offset:
        guard = 16
        xp = np.concatenate([x[-guard:], x, x[:guard]])  # small wrap guard for the circular delay
        x = fractional_delay(xp, rng.uniform(0.0, 1.0))[guard:-guard]
    if cfg.multipath:
        x = rayleigh_multipath(x, rng, cfg.multipath_delays, cfg.multipath_decay)
    x = normalise_power(x)
    phase = rng.uniform(0, 2 * np.pi) if cfg.random_phase else 0.0
    cfo = rng.uniform(-cfg.cfo_max, cfg.cfo_max) if cfg.cfo_max > 0 else 0.0
    x = apply_cfo(x, cfo, phase)
    x = apply_phase_noise(x, cfg.phase_noise_std, rng)
    x = add_awgn(x, snr_db, rng, signal_power=1.0)
    return normalise_power(x)
