"""
Data Augmentation for CIRSNet

Augmentation techniques for handling imbalanced spectral data:
1. Gaussian noise injection (SNR 2-20 dB)
2. Random vertical displacement (probability 0.3)
3. Random signal masking with zeros (probability 0.3)

These augmentations are applied ONLY to training data, NOT to test data.

Reference: CIRSNet Paper, Section IV-A
"""

import numpy as np
from typing import Tuple, Optional


def random_noise_injection(
    spectrum: np.ndarray,
    snr_min: float = 2.0,
    snr_max: float = 20.0
) -> np.ndarray:
    """
    Add Gaussian noise to spectrum with random SNR.
    
    The noise level is determined by a random SNR value in dB:
        SNR_dB = 10 * log10(signal_power / noise_power)
        
    Args:
        spectrum: Input spectrum of shape (L,)
        snr_min: Minimum SNR in dB (more noise)
        snr_max: Maximum SNR in dB (less noise)
        
    Returns:
        Noisy spectrum
    """
    # Random SNR in dB
    snr_db = np.random.uniform(snr_min, snr_max)
    
    # Signal power
    signal_power = np.mean(spectrum ** 2)
    
    # Calculate noise power from SNR
    # SNR_dB = 10 * log10(P_signal / P_noise)
    # P_noise = P_signal / 10^(SNR_dB / 10)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power)
    
    # Generate and add noise
    noise = np.random.normal(0, noise_std, spectrum.shape)
    noisy_spectrum = spectrum + noise
    
    return noisy_spectrum.astype(np.float32)


def vertical_displacement(
    spectrum: np.ndarray,
    probability: float = 0.3,
    max_shift: float = 0.1
) -> np.ndarray:
    """
    Apply random vertical shift to spectrum baseline.
    
    Simulates baseline drift commonly encountered in IR spectroscopy.
    
    Args:
        spectrum: Input spectrum of shape (L,)
        probability: Probability of applying the displacement
        max_shift: Maximum shift as fraction of spectrum range
        
    Returns:
        Displaced spectrum
    """
    if np.random.random() > probability:
        return spectrum.copy()
    
    # Calculate shift amount
    spectrum_range = np.max(spectrum) - np.min(spectrum)
    shift = np.random.uniform(-max_shift, max_shift) * spectrum_range
    
    displaced = spectrum + shift
    
    return displaced.astype(np.float32)


def signal_masking(
    spectrum: np.ndarray,
    probability: float = 0.3,
    mask_ratio_range: Tuple[float, float] = (0.05, 0.15)
) -> np.ndarray:
    """
    Randomly mask a portion of the spectrum with zeros.
    
    Simulates potential signal dropout in spectroscopy.
    
    Args:
        spectrum: Input spectrum of shape (L,)
        probability: Probability of applying masking
        mask_ratio_range: Range for mask length as fraction of spectrum length
        
    Returns:
        Masked spectrum
    """
    if np.random.random() > probability:
        return spectrum.copy()
    
    masked = spectrum.copy()
    length = len(spectrum)
    
    # Random mask length
    mask_ratio = np.random.uniform(*mask_ratio_range)
    mask_length = int(length * mask_ratio)
    
    # Random start position
    start = np.random.randint(0, length - mask_length)
    
    # Apply mask
    masked[start:start + mask_length] = 0.0
    
    return masked.astype(np.float32)


def augment_spectrum(
    spectrum: np.ndarray,
    snr_range: Tuple[float, float] = (2.0, 20.0),
    displacement_prob: float = 0.3,
    masking_prob: float = 0.3
) -> np.ndarray:
    """
    Apply full augmentation pipeline to a spectrum.
    
    Order of augmentations:
        1. Gaussian noise injection (always applied)
        2. Vertical displacement (with probability)
        3. Signal masking (with probability)
    
    Args:
        spectrum: Input spectrum of shape (L,)
        snr_range: (min_snr, max_snr) in dB for noise injection
        displacement_prob: Probability of vertical displacement
        masking_prob: Probability of signal masking
        
    Returns:
        Augmented spectrum
    """
    # Apply augmentations in order
    augmented = random_noise_injection(spectrum, snr_range[0], snr_range[1])
    augmented = vertical_displacement(augmented, probability=displacement_prob)
    augmented = signal_masking(augmented, probability=masking_prob)
    
    return augmented


def augment_batch(
    spectra: np.ndarray,
    snr_range: Tuple[float, float] = (2.0, 20.0),
    displacement_prob: float = 0.3,
    masking_prob: float = 0.3
) -> np.ndarray:
    """
    Apply augmentation to a batch of spectra.
    
    Args:
        spectra: Batch of spectra of shape (N, L)
        snr_range: SNR range for noise injection
        displacement_prob: Probability of vertical displacement
        masking_prob: Probability of signal masking
        
    Returns:
        Augmented batch of spectra
    """
    augmented = []
    for spectrum in spectra:
        aug_spectrum = augment_spectrum(
            spectrum,
            snr_range=snr_range,
            displacement_prob=displacement_prob,
            masking_prob=masking_prob
        )
        augmented.append(aug_spectrum)
    
    return np.array(augmented, dtype=np.float32)


if __name__ == '__main__':
    # Test augmentation
    print("=" * 60)
    print("CIRSNet Augmentation Test")
    print("=" * 60)
    
    # Create sample spectrum
    np.random.seed(42)
    spectrum = 0.5 + 0.3 * np.sin(np.linspace(0, 1647, 1647) / 100)
    spectrum = spectrum.astype(np.float32)
    
    print(f"Original spectrum shape: {spectrum.shape}")
    print(f"Original range: [{spectrum.min():.4f}, {spectrum.max():.4f}]")
    
    # Test noise injection
    noisy = random_noise_injection(spectrum, snr_min=10.0, snr_max=10.0)
    noise_diff = np.mean(np.abs(noisy - spectrum))
    print(f"\nNoise injection (SNR=10dB):")
    print(f"  Mean absolute difference: {noise_diff:.6f}")
    
    # Test vertical displacement
    displaced = vertical_displacement(spectrum, probability=1.0)
    shift = np.mean(displaced) - np.mean(spectrum)
    print(f"\nVertical displacement:")
    print(f"  Mean shift: {shift:.6f}")
    
    # Test signal masking
    masked = signal_masking(spectrum, probability=1.0)
    num_zeros = np.sum(masked == 0)
    print(f"\nSignal masking:")
    print(f"  Number of zeros: {num_zeros}")
    
    # Test full pipeline
    augmented = augment_spectrum(spectrum)
    print(f"\nFull augmentation pipeline:")
    print(f"  Output shape: {augmented.shape}")
    print(f"  Output range: [{augmented.min():.4f}, {augmented.max():.4f}]")
    
    print("\n✓ Augmentation test passed!")
