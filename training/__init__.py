"""
CIRSNet Training Module
"""

from .trainer import (
    CIRSNetTrainer,
    get_callbacks,
    train_with_cross_validation
)

__all__ = [
    'CIRSNetTrainer',
    'get_callbacks',
    'train_with_cross_validation'
]
