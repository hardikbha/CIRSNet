"""
Spectral-Spatial Attention (SSA) Module

The SSA module focuses on 'where' salient information exists in the spectra.
It uses both average and max pooling to capture:
- Global intensity trends (average pooling)
- Sharp, dominant peaks with exact positions (max pooling)

Together, they enable robust representation of spectral features including
peak shapes, positions, and intensities.

Reference: CIRSNet Paper, Section III-B
"""

import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv1D, Concatenate


class SSA(Layer):
    """
    Spectral-Spatial Attention Module.
    
    Given an intermediate feature map F ∈ R^(L×C):
    1. Average pooling along channel axis: F_avg ∈ R^(L×1)
    2. Max pooling along channel axis: F_max ∈ R^(L×1)
    3. Concatenate: F_concat ∈ R^(L×2)
    4. Conv1D + Sigmoid: Attention weights A ∈ R^(L×1)
    5. Element-wise multiply: F_output = F ⊙ A
    
    Args:
        kernel_size: Kernel size for the attention convolution (default: 7)
        name: Layer name
        
    Input Shape:
        (batch_size, sequence_length, channels)
        
    Output Shape:
        Same as input: (batch_size, sequence_length, channels)
    """
    
    def __init__(self, kernel_size: int = 7, **kwargs):
        super(SSA, self).__init__(**kwargs)
        self.kernel_size = kernel_size
        
    def build(self, input_shape):
        """Build the attention convolution layer."""
        self.conv = Conv1D(
            filters=1,
            kernel_size=self.kernel_size,
            padding='same',
            activation='sigmoid',
            name=f'{self.name}_conv' if self.name else 'ssa_conv'
        )
        super(SSA, self).build(input_shape)
        
    def call(self, inputs, training=None):
        """
        Apply spectral-spatial attention.
        
        Args:
            inputs: Feature map of shape (batch, length, channels)
            training: Training mode flag (unused)
            
        Returns:
            Attention-weighted feature map of same shape as input
        """
        # Average pooling along channel axis: (batch, L, C) → (batch, L, 1)
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        
        # Max pooling along channel axis: (batch, L, C) → (batch, L, 1)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        
        # Concatenate: (batch, L, 2)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        
        # Conv1D + Sigmoid: (batch, L, 2) → (batch, L, 1)
        attention = self.conv(concat)
        
        # Element-wise multiplication: broadcast attention across channels
        output = inputs * attention
        
        return output
    
    def get_config(self):
        """Return layer configuration."""
        config = super(SSA, self).get_config()
        config.update({
            'kernel_size': self.kernel_size
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        """Create layer from config."""
        return cls(**config)


if __name__ == '__main__':
    # Test SSA module
    print("=" * 60)
    print("SSA Module Test")
    print("=" * 60)
    
    # Create sample input
    batch_size = 2
    seq_length = 100
    channels = 32
    
    x = tf.random.normal((batch_size, seq_length, channels))
    print(f"Input shape: {x.shape}")
    
    # Apply SSA
    ssa = SSA(kernel_size=7, name='test_ssa')
    y = ssa(x)
    print(f"Output shape: {y.shape}")
    
    # Verify shapes match
    assert x.shape == y.shape, "Output shape should match input shape"
    print("✓ Shape verification passed")
    
    # Check attention affects values
    assert not tf.reduce_all(tf.equal(x, y)), "Attention should modify values"
    print("✓ Attention modification verified")
    
    print("\nSSA Module working correctly!")
