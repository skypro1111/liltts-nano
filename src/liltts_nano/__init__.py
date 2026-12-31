"""liltts-nano: Ultra-compact ~1 MB Ukrainian expressive Text-to-Speech (v7.4 Dual-Band)."""

from .model import LilTTSNanoV74, DualBandAntiAliasHiFiGAN, SR, HOP
from .speak import load_model, synthesize, write_wav

__version__ = "0.1.0"
__all__ = ["LilTTSNanoV74", "DualBandAntiAliasHiFiGAN", "SR", "HOP", "load_model", "synthesize", "write_wav"]
