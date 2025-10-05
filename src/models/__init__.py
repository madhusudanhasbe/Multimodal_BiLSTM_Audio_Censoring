"""
Model architectures for multimodal audio spoofing detection
"""

from .early_fusion import EarlyFusionBiLSTM
from .late_fusion import LateFusionBiLSTM
from .hybrid_fusion import HybridFusionBiLSTM

__all__ = [
    'EarlyFusionBiLSTM',
    'LateFusionBiLSTM',
    'HybridFusionBiLSTM'
]
