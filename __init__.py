"""
CIRSNet: Chemometric Infrared Spectra Network

A lightweight deep learning model for FTIR spectral analysis optimized for
real-time, edge-based applications. Features Spectral-Spatial Attention (SSA)
module for enhanced feature extraction.

Architecture:
    Input (1647) → [Conv1D + ReLU + MaxPool + SSA] × 3 → Flatten → Dense → Output

Key Features:
    - Lightweight: ~0.25M parameters
    - Multi-label classification for functional groups and odor prediction
    - Spectral-Spatial Attention for peak position/intensity preservation
    - Data augmentation for imbalanced datasets

Datasets:
    - FGPD: Functional Group Prediction Dataset (8,272 samples, 21 classes)
    - OPD: Odor Prediction Dataset (3,018 samples, 109 classes)

Reference: CIRSNet IEEE Transactions on Instrumentation and Measurement
"""

from .models import (
    SSA,
    build_cirsnet,
    build_cirsnet_fgpd,
    build_cirsnet_opd,
    compile_model,
    get_model_summary
)

from .data import (
    preprocess_spectrum,
    augment_spectrum,
    augment_batch
)

__version__ = '1.0.0'
__author__ = 'Durgesh Ameta, Hardik Sharma, Praful Hambarde, Laxmidhar Behera'

__all__ = [
    # Models
    'SSA',
    'build_cirsnet',
    'build_cirsnet_fgpd',
    'build_cirsnet_opd',
    'compile_model',
    'get_model_summary',
    # Data
    'preprocess_spectrum',
    'augment_spectrum',
    'augment_batch'
]
