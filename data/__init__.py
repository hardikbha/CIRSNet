"""
CIRSNet Data Module
"""

from .preprocessing import (
    preprocess_spectrum,
    interpolate_spectrum,
    normalize_spectrum
)

from .augmentation import (
    random_noise_injection,
    vertical_displacement,
    signal_masking,
    augment_spectrum,
    augment_batch
)

__all__ = [
    # Preprocessing
    'preprocess_spectrum',
    'interpolate_spectrum',
    'normalize_spectrum',
    # Augmentation
    'random_noise_injection',
    'vertical_displacement',
    'signal_masking',
    'augment_spectrum',
    'augment_batch'
]
