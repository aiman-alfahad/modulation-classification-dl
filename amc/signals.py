"""Baseband signal generation for the supported modulation classes.

All generators return complex baseband samples at ``sps`` samples per symbol.
Linear modulations (PSK / QAM / PAM) use root-raised-cosine (RRC) pulse
shaping; GFSK and CPFSK are generated as continuous-phase constant-envelope
signals.
"""
from __future__ import annotations

import numpy as np

MODULATIONS = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4", "GFSK", "CPFSK")

# Parameters of the two frequency-shift keyed classes.
GFSK_BT = 0.5      # Gaussian filter bandwidth-time product
GFSK_H = 0.32      # modulation index (Bluetooth BR-like)
CPFSK_H = 0.5      # binary CPFSK with rectangular frequency pulse (MSK-like)


def _normalise(a: np.ndarray) -> np.ndarray:
    return a / np.sqrt(np.mean(np.abs(a) ** 2))


def psk_alphabet(m: int, offset: float = 0.0) -> np.ndarray:
    k = np.arange(m)
    return np.exp(1j * (2 * np.pi * k / m + offset))


def qam_alphabet(m: int) -> np.ndarray:
    side = int(round(np.sqrt(m)))
    if side * side != m:
        raise ValueError("square QAM only")
    levels = np.arange(-(side - 1), side, 2, dtype=float)
    i, q = np.meshgrid(levels, levels)
    return _normalise((i + 1j * q).ravel())


def pam_alphabet(m: int) -> np.ndarray:
    levels = np.arange(-(m - 1), m, 2, dtype=float)
    return _normalise(levels.astype(complex))


ALPHABETS = {
    "BPSK": psk_alphabet(2),
    "QPSK": psk_alphabet(4, np.pi / 4),
    "8PSK": psk_alphabet(8),
    "16QAM": qam_alphabet(16),
    "64QAM": qam_alphabet(64),
    "PAM4": pam_alphabet(4),
}


def rrc_taps(beta: float, sps: int, span: int) -> np.ndarray:
    """Root-raised-cosine filter taps with unit energy (span in symbols)."""
    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1) / sps
    h = np.zeros_like(t)
    at_zero = np.isclose(t, 0.0)
    at_sing = np.isclose(np.abs(t), 1.0 / (4 * beta)) if beta > 0 else np.zeros_like(t, bool)
    other = ~(at_zero | at_sing)
    h[at_zero] = 1 - beta + 4 * beta / np.pi
    if np.any(at_sing):
        h[at_sing] = beta / np.sqrt(2) * (
            (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
            + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
        )
    to = t[other]
    h[other] = (np.sin(np.pi * to * (1 - beta)) + 4 * beta * to * np.cos(np.pi * to * (1 + beta))) / (
        np.pi * to * (1 - (4 * beta * to) ** 2)
    )
    return h / np.sqrt(np.sum(h ** 2))


def gaussian_taps(bt: float, sps: int, span: int = 4) -> np.ndarray:
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    g = np.sqrt(np.pi) / alpha * np.exp(-((np.pi * t / alpha) ** 2))
    return g / np.sum(g)


def linear_modulate(symbols: np.ndarray, sps: int, taps: np.ndarray) -> np.ndarray:
    up = np.zeros(len(symbols) * sps, dtype=complex)
    up[::sps] = symbols
    return np.convolve(up, taps)


def fsk_modulate(bits: np.ndarray, sps: int, h: float, gaussian_bt: float | None = None) -> np.ndarray:
    freq = np.repeat(bits.astype(float), sps)
    if gaussian_bt is not None:
        freq = np.convolve(freq, gaussian_taps(gaussian_bt, sps), mode="same")
    phase = np.pi * h * np.cumsum(freq) / sps
    return np.exp(1j * phase)


def generate_waveform(mod: str, n_samples: int, sps: int, rng: np.random.Generator,
                      beta: float = 0.35, span: int = 8) -> np.ndarray:
    """Return ``n_samples`` clean, unit-power complex baseband samples.

    The start point inside the first symbol is random, so the frames are not
    symbol-aligned.
    """
    n_sym = n_samples // sps + span + 4
    start = span * sps + int(rng.integers(0, sps))  # skip filter transient + random symbol phase
    if mod in ALPHABETS:
        sym = rng.choice(ALPHABETS[mod], size=n_sym)
        x = linear_modulate(sym, sps, rrc_taps(beta, sps, span))
    elif mod == "GFSK":
        bits = rng.choice([-1.0, 1.0], size=n_sym)
        x = fsk_modulate(bits, sps, GFSK_H, gaussian_bt=GFSK_BT)
    elif mod == "CPFSK":
        bits = rng.choice([-1.0, 1.0], size=n_sym)
        x = fsk_modulate(bits, sps, CPFSK_H, gaussian_bt=None)
    else:
        raise ValueError(f"unknown modulation {mod!r}")
    x = x[start:start + n_samples]
    assert len(x) == n_samples
    return _normalise(x)
