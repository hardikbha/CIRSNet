"""
IR Spectrum Preprocessing for CIRSNet

Preprocessing pipeline as described in the paper:
1. Cubic spline interpolation to 1647 points (3844-552 cm⁻¹, 2 cm⁻¹ resolution)
2. Min-Max normalization to [0, 1] range

Reference: CIRSNet Paper, Section IV-A
"""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import Tuple, Optional


# Standard wavenumber range used in CIRSNet
WAVENUMBER_MIN = 552      # cm⁻¹
WAVENUMBER_MAX = 3844     # cm⁻¹
RESOLUTION = 2            # cm⁻¹
NUM_POINTS = 1647         # (3844 - 552) / 2 + 1


def get_standard_wavenumbers() -> np.ndarray:
    """
    Get the standard wavenumber scale used in CIRSNet.
    
    Returns:
        np.ndarray: Wavenumbers from 3844 to 552 cm⁻¹ with 2 cm⁻¹ resolution
    """
    return np.linspace(WAVENUMBER_MAX, WAVENUMBER_MIN, NUM_POINTS)


def interpolate_spectrum(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    target_wavenumbers: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Interpolate spectrum to standard wavenumber scale using cubic spline.
    
    The paper uses cubic spline interpolation with 2 cm⁻¹ resolution
    standardized to 3844-552 cm⁻¹ range, resulting in 1647 feature points.
    
    Args:
        wavenumbers: Original wavenumber values
        intensities: Original intensity values
        target_wavenumbers: Target wavenumbers (default: standard scale)
        
    Returns:
        Interpolated intensities at standard wavenumbers
    """
    if target_wavenumbers is None:
        target_wavenumbers = get_standard_wavenumbers()
    
    # Sort by wavenumber (ascending) for interpolation
    sort_idx = np.argsort(wavenumbers)
    wn_sorted = wavenumbers[sort_idx]
    int_sorted = intensities[sort_idx]
    
    # Cubic spline interpolation
    cs = CubicSpline(wn_sorted, int_sorted, extrapolate=True)
    interpolated = cs(target_wavenumbers)
    
    return interpolated.astype(np.float32)


def normalize_spectrum(
    spectrum: np.ndarray,
    method: str = 'minmax'
) -> np.ndarray:
    """
    Normalize spectrum to [0, 1] range using Min-Max normalization.
    
    Args:
        spectrum: Input spectrum
        method: Normalization method ('minmax' or 'zscore')
        
    Returns:
        Normalized spectrum
    """
    if method == 'minmax':
        min_val = np.min(spectrum)
        max_val = np.max(spectrum)
        if max_val - min_val > 0:
            normalized = (spectrum - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(spectrum)
    elif method == 'zscore':
        mean = np.mean(spectrum)
        std = np.std(spectrum)
        if std > 0:
            normalized = (spectrum - mean) / std
        else:
            normalized = np.zeros_like(spectrum)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized.astype(np.float32)


def preprocess_spectrum(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    normalize: bool = True
) -> np.ndarray:
    """
    Full preprocessing pipeline for IR spectrum.
    
    Steps:
        1. Cubic spline interpolation to 1647 points
        2. Min-Max normalization to [0, 1]
    
    Args:
        wavenumbers: Original wavenumber values
        intensities: Original intensity values
        normalize: Whether to apply Min-Max normalization
        
    Returns:
        Preprocessed spectrum of shape (1647,)
    """
    # Interpolate to standard wavenumber scale
    spectrum = interpolate_spectrum(wavenumbers, intensities)
    
    # Normalize if requested
    if normalize:
        spectrum = normalize_spectrum(spectrum, method='minmax')
    
    return spectrum


def preprocess_batch(
    wavenumbers_list: list,
    intensities_list: list,
    normalize: bool = True
) -> np.ndarray:
    """
    Preprocess a batch of spectra.
    
    Args:
        wavenumbers_list: List of wavenumber arrays
        intensities_list: List of intensity arrays
        normalize: Whether to apply normalization
        
    Returns:
        Batch of preprocessed spectra of shape (N, 1647)
    """
    spectra = []
    for wn, intensity in zip(wavenumbers_list, intensities_list):
        spectrum = preprocess_spectrum(wn, intensity, normalize=normalize)
        spectra.append(spectrum)
    
    return np.array(spectra, dtype=np.float32)


if __name__ == '__main__':
    # Test preprocessing
    print("=" * 60)
    print("CIRSNet Preprocessing Test")
    print("=" * 60)
    
    # Simulate a spectrum
    np.random.seed(42)
    original_wn = np.linspace(4000, 500, 2000)  # Non-standard range
    original_int = 0.5 + 0.3 * np.sin(original_wn / 100) + 0.1 * np.random.rand(2000)
    
    print(f"Original shape: {original_int.shape}")
    print(f"Original wavenumber range: [{original_wn.min():.0f}, {original_wn.max():.0f}] cm⁻¹")
    
    # Preprocess
    processed = preprocess_spectrum(original_wn, original_int)
    
    print(f"\nProcessed shape: {processed.shape}")
    print(f"Standard wavenumber range: [{WAVENUMBER_MIN}, {WAVENUMBER_MAX}] cm⁻¹")
    print(f"Intensity range: [{processed.min():.4f}, {processed.max():.4f}]")
    
    assert processed.shape == (NUM_POINTS,), f"Expected shape ({NUM_POINTS},)"
    assert 0 <= processed.min() and processed.max() <= 1, "Values should be in [0, 1]"
    
    print("\n✓ Preprocessing test passed!")
