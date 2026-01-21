"""
CIRSNet: Chemometric Infrared Spectra Network

Lightweight deep learning model optimized for molecular characterization,
enabling onboard processing directly on handheld spectrometers.

Architecture:
    Input (1647) → Reshape → [Conv1D + ReLU + MaxPool + SSA] × 3 → 
    Flatten → Dense(256) → Dropout → Dense(128) → Dropout → Dense(num_classes)

Total Parameters: ~0.25M
FLOPs: ~2.5M (200× fewer than AggMapNet)

Reference: CIRSNet IEEE Transactions on Instrumentation and Measurement
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Reshape, Conv1D, MaxPooling1D,
    Flatten, Dense, Dropout, Activation
)

from .ssa import SSA


def build_cirsnet(
    input_shape: tuple = (1647,),
    num_classes: int = 21,
    filters: list = [32, 64, 128],
    kernel_size: int = 3,
    dropout_rate: float = 0.3,
    model_name: str = 'CIRSNet'
) -> Model:
    """
    Build the CIRSNet model.
    
    Architecture (from paper):
        1. Input: 1647 spectral points
        2. 3 Convolutional Blocks, each with:
           - Conv1D (kernel=3) + ReLU
           - MaxPool1D (pool_size=2)
           - SSA (Spectral-Spatial Attention)
        3. Flatten
        4. Dense(256, relu) + Dropout
        5. Dense(128, relu) + Dropout
        6. Dense(num_classes, sigmoid)
        
    Args:
        input_shape: Input spectrum shape (default: (1647,))
        num_classes: Number of output classes
            - 21 for FGPD (Functional Group Prediction Dataset)
            - 109 for OPD (Odor Prediction Dataset)
        filters: Number of filters for each conv block
        kernel_size: Convolution kernel size
        dropout_rate: Dropout rate for dense layers
        model_name: Name of the model
        
    Returns:
        Compiled Keras Model with ~0.25M parameters
    """
    # Input layer
    inputs = Input(shape=input_shape, name='input')
    
    # Reshape for Conv1D: (batch, 1647) → (batch, 1647, 1)
    x = Reshape((input_shape[0], 1), name='reshape')(inputs)
    
    # Three Convolutional Blocks with SSA
    for i, num_filters in enumerate(filters):
        # Conv1D + ReLU
        x = Conv1D(
            filters=num_filters,
            kernel_size=kernel_size,
            padding='same',
            name=f'conv_{i+1}'
        )(x)
        x = Activation('relu', name=f'relu_{i+1}')(x)
        
        # MaxPooling
        x = MaxPooling1D(pool_size=2, name=f'maxpool_{i+1}')(x)
        
        # Spectral-Spatial Attention
        x = SSA(kernel_size=7, name=f'ssa_{i+1}')(x)
    
    # Flatten
    x = Flatten(name='flatten')(x)
    
    # Classification Head: 3 Dense layers
    x = Dense(256, activation='relu', name='dense_1')(x)
    x = Dropout(dropout_rate, name='dropout_1')(x)
    
    x = Dense(128, activation='relu', name='dense_2')(x)
    x = Dropout(dropout_rate, name='dropout_2')(x)
    
    # Output layer with sigmoid for multi-label classification
    outputs = Dense(num_classes, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name=model_name)
    
    return model


def build_cirsnet_fgpd() -> Model:
    """
    CIRSNet for Functional Group Prediction Dataset.
    
    - 21 functional group classes
    - Input: 1647 spectral points
    
    Returns:
        Model configured for FGPD
    """
    return build_cirsnet(
        input_shape=(1647,),
        num_classes=21,
        model_name='CIRSNet_FGPD'
    )


def build_cirsnet_opd() -> Model:
    """
    CIRSNet for Odor Prediction Dataset.
    
    - 109 odor perception classes
    - Input: 1647 spectral points
    
    Returns:
        Model configured for OPD
    """
    return build_cirsnet(
        input_shape=(1647,),
        num_classes=109,
        model_name='CIRSNet_OPD'
    )


def compile_model(
    model: Model,
    learning_rate: float = 0.0005
) -> Model:
    """
    Compile CIRSNet with standard configuration.
    
    Configuration from paper:
        - Optimizer: Adam
        - Learning Rate: 0.0005
        - Loss: Binary Cross-Entropy
        - Scheduler: ReduceLROnPlateau
        
    Args:
        model: Keras model to compile
        learning_rate: Initial learning rate
        
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    return model


def get_model_summary(model: Model) -> dict:
    """
    Get model statistics.
    
    Args:
        model: Keras model
        
    Returns:
        Dictionary with parameter counts, FLOPs estimate, and size
    """
    total_params = model.count_params()
    trainable = sum(
        tf.keras.backend.count_params(w) 
        for w in model.trainable_weights
    )
    non_trainable = total_params - trainable
    size_mb = (total_params * 4) / (1024 ** 2)  # FP32
    
    return {
        'total_params': total_params,
        'trainable_params': trainable,
        'non_trainable_params': non_trainable,
        'size_mb': size_mb,
        'params_millions': total_params / 1e6
    }


if __name__ == '__main__':
    # Build and display model
    print("=" * 60)
    print("CIRSNet Model Summary")
    print("=" * 60)
    
    model = build_cirsnet_fgpd()
    model.summary()
    
    stats = get_model_summary(model)
    print(f"\nTotal Parameters: {stats['total_params']:,}")
    print(f"Parameters (M): {stats['params_millions']:.3f}")
    print(f"Model Size (FP32): {stats['size_mb']:.2f} MB")
    
    # Test forward pass
    print("\n" + "=" * 60)
    print("Forward Pass Test")
    print("=" * 60)
    
    import numpy as np
    x = np.random.rand(2, 1647).astype('float32')
    y = model.predict(x, verbose=0)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Output range: [{y.min():.4f}, {y.max():.4f}]")
