"""liltts-nano: Ultra-compact ~1 MB Ukrainian expressive Text-to-Speech (v7.6 Zero-Click True H+N)."""

from .model import LilTTSNanoV76, LilTTSNanoV74, ZeroClickHNHiFiGAN, MidBandStochasticShaper, SR, HOP
from .speak import load_model, synthesize, write_wav

__version__ = "0.2.0"
__all__ = [
    "LilTTSNanoV76",
    "LilTTSNanoV74",
    "ZeroClickHNHiFiGAN",
    "MidBandStochasticShaper",
    "SR",
    "HOP",
    "load_model",
    "synthesize",
    "write_wav",
]
