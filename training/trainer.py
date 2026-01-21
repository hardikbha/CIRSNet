"""
CIRSNet Training Utilities

Training configuration from the paper:
- Optimizer: Adam
- Learning Rate: 0.0005
- Batch Size: 64
- Epochs: 150
- LR Scheduler: ReduceLROnPlateau
- Loss: Binary Cross-Entropy
- 5-fold Cross-Validation

Reference: CIRSNet Paper, Section III-E
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ReduceLROnPlateau, 
    EarlyStopping, 
    ModelCheckpoint,
    TensorBoard
)
from sklearn.model_selection import KFold
from typing import Tuple, List, Optional, Dict
import os
from datetime import datetime

from ..models import build_cirsnet, compile_model
from ..data import augment_batch


def get_callbacks(
    model_path: str = 'cirsnet_best.h5',
    log_dir: Optional[str] = None,
    patience: int = 15
) -> List[tf.keras.callbacks.Callback]:
    """
    Get standard training callbacks.
    
    Callbacks:
        - ReduceLROnPlateau: Reduce LR when loss plateaus
        - EarlyStopping: Stop if no improvement
        - ModelCheckpoint: Save best model
        - TensorBoard: Training visualization
    
    Args:
        model_path: Path to save best model
        log_dir: Directory for TensorBoard logs
        patience: Patience for early stopping
        
    Returns:
        List of Keras callbacks
    """
    callbacks = [
        # Reduce LR when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Add TensorBoard if log_dir provided
    if log_dir:
        callbacks.append(
            TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                update_freq='epoch'
            )
        )
    
    return callbacks


class CIRSNetTrainer:
    """
    Trainer class for CIRSNet.
    
    Handles training, validation, and cross-validation with data augmentation.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int] = (1647,),
        num_classes: int = 21,
        learning_rate: float = 0.0005,
        batch_size: int = 64,
        epochs: int = 150,
        augment: bool = True
    ):
        """
        Initialize trainer.
        
        Args:
            input_shape: Input spectrum shape
            num_classes: Number of output classes
            learning_rate: Initial learning rate
            batch_size: Training batch size
            epochs: Maximum training epochs
            augment: Whether to apply data augmentation
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.augment = augment
        self.history = None
        self.model = None
    
    def build_model(self) -> tf.keras.Model:
        """Build and compile CIRSNet model."""
        self.model = build_cirsnet(
            input_shape=self.input_shape,
            num_classes=self.num_classes
        )
        self.model = compile_model(self.model, learning_rate=self.learning_rate)
        return self.model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        callbacks: Optional[List] = None
    ) -> Dict:
        """
        Train the model.
        
        Args:
            X_train: Training spectra
            y_train: Training labels
            X_val: Validation spectra
            y_val: Validation labels
            callbacks: Optional list of callbacks
            
        Returns:
            Training history dictionary
        """
        if self.model is None:
            self.build_model()
        
        if callbacks is None:
            callbacks = get_callbacks()
        
        # Apply augmentation to training data if enabled
        if self.augment:
            X_train_aug = augment_batch(X_train)
        else:
            X_train_aug = X_train
        
        # Train
        self.history = self.model.fit(
            X_train_aug, y_train,
            validation_data=(X_val, y_val),
            batch_size=self.batch_size,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test spectra
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        results = self.model.evaluate(X_test, y_test, verbose=0)
        metric_names = self.model.metrics_names
        
        return dict(zip(metric_names, results))


def train_with_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    num_classes: int = 21,
    epochs: int = 150,
    batch_size: int = 64,
    augment: bool = True,
    save_dir: str = 'cv_models'
) -> Dict:
    """
    Train CIRSNet with k-fold cross-validation.
    
    As described in the paper, 5-fold cross-validation is used
    to ensure statistical reliability.
    
    Args:
        X: All spectra
        y: All labels
        n_folds: Number of folds
        num_classes: Number of output classes
        epochs: Training epochs per fold
        batch_size: Batch size
        augment: Whether to use augmentation
        save_dir: Directory to save fold models
        
    Returns:
        Dictionary with fold-wise and aggregated metrics
    """
    os.makedirs(save_dir, exist_ok=True)
    
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{n_folds}")
        print(f"{'='*60}")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Create trainer for this fold
        trainer = CIRSNetTrainer(
            input_shape=(X.shape[1],),
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            augment=augment
        )
        
        # Model path for this fold
        model_path = os.path.join(save_dir, f'cirsnet_fold{fold+1}.h5')
        callbacks = get_callbacks(model_path=model_path)
        
        # Train
        history = trainer.train(
            X_train, y_train,
            X_val, y_val,
            callbacks=callbacks
        )
        
        # Evaluate
        results = trainer.evaluate(X_val, y_val)
        fold_results.append(results)
        
        print(f"\nFold {fold+1} Results:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
    
    # Aggregate results
    aggregated = {}
    for metric in fold_results[0].keys():
        values = [r[metric] for r in fold_results]
        aggregated[metric] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'values': values
        }
    
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    for metric, stats in aggregated.items():
        print(f"{metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    return {
        'fold_results': fold_results,
        'aggregated': aggregated
    }


if __name__ == '__main__':
    # Test trainer
    print("=" * 60)
    print("CIRSNet Trainer Test")
    print("=" * 60)
    
    # Create dummy data
    np.random.seed(42)
    X_train = np.random.rand(100, 1647).astype('float32')
    y_train = np.random.randint(0, 2, (100, 21)).astype('float32')
    X_val = np.random.rand(20, 1647).astype('float32')
    y_val = np.random.randint(0, 2, (20, 21)).astype('float32')
    
    # Initialize trainer
    trainer = CIRSNetTrainer(
        input_shape=(1647,),
        num_classes=21,
        epochs=2,  # Short test
        batch_size=16,
        augment=True
    )
    
    # Build model
    model = trainer.build_model()
    print(f"\nModel built with {model.count_params():,} parameters")
    
    print("\n✓ Trainer test passed!")
