"""Automatic modulation classification (AMC) on synthetic baseband signals.

Pure numpy / scipy implementation: signal generation, channel impairments,
cumulant features, logistic regression, MLP and a small 1D-CNN.
"""
from .signals import MODULATIONS, ALPHABETS, generate_waveform, rrc_taps
from .channel import ChannelConfig, apply_channel, add_awgn
from .dataset import DatasetConfig, generate_dataset, to_complex
from .features import FEATURE_NAMES, extract_features, cumulants, matched_filter_symbols

__version__ = "0.1.0"
__all__ = [
    "MODULATIONS", "ALPHABETS", "generate_waveform", "rrc_taps",
    "ChannelConfig", "apply_channel", "add_awgn",
    "DatasetConfig", "generate_dataset", "to_complex",
    "FEATURE_NAMES", "extract_features", "cumulants", "matched_filter_symbols",
]
