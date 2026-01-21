# CIRSNet: Chemometric Infrared Spectra Network

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.9+](https://img.shields.io/badge/TensorFlow-2.9+-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A lightweight deep learning model for FTIR spectral analysis optimized for real-time, edge-based applications.

<p align="center">
  <img src="figures/main_model.jpg" alt="CIRSNet Architecture" width="800"/>
</p>


## Highlights

- **Lightweight**: ~0.25M parameters (6× fewer than baselines)
- **Efficient**: ~2.5M FLOPs (200× fewer than AggMapNet)
- **Edge-ready**: Designed for NVIDIA Jetson Nano and handheld spectrometers
- **Multi-label**: Handles imbalanced functional group and odor prediction datasets
- **Attention-based**: Novel Spectral-Spatial Attention (SSA) module

## Architecture

```
Input (1647) → Reshape → [Conv1D + ReLU + MaxPool + SSA] × 3 → 
Flatten → Dense(256) → Dropout → Dense(128) → Dropout → Dense(C, sigmoid)
```

### Spectral-Spatial Attention (SSA) Module

The SSA module dynamically highlights salient spectral regions by:
1. **Average Pooling** → Global intensity trends
2. **Max Pooling** → Dominant peak positions and intensities
3. **Concat → Conv1D → Sigmoid** → Attention weights
4. **Element-wise multiply** → Refined features

## Installation

```bash
# Clone repository
git clone https://github.com/hardikbha/CIRSNet.git
cd CIRSNet

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- TensorFlow 2.9+
- NumPy, SciPy, scikit-learn

## Quick Start

```python
from cirsnet import build_cirsnet_fgpd, compile_model

# Build model for Functional Group Prediction (21 classes)
model = build_cirsnet_fgpd()
model = compile_model(model, learning_rate=0.0005)
model.summary()

# Or for Odor Prediction (109 classes)
from cirsnet import build_cirsnet_opd
model = build_cirsnet_opd()
```

## Training

```python
from cirsnet.training import CIRSNetTrainer

trainer = CIRSNetTrainer(
    input_shape=(1647,),
    num_classes=21,
    epochs=150,
    batch_size=64,
    augment=True  # Enable data augmentation
)

# Train with 5-fold cross-validation
from cirsnet.training import train_with_cross_validation
results = train_with_cross_validation(X, y, n_folds=5)
```

## Data Augmentation

Three augmentation techniques for handling imbalanced data (applied to training only):

```python
from cirsnet.data import augment_spectrum

augmented = augment_spectrum(
    spectrum,
    snr_range=(2.0, 20.0),      # Gaussian noise (SNR 2-20 dB)
    displacement_prob=0.3,       # Vertical shift (30%)
    masking_prob=0.3             # Signal masking (30%)
)
```

## Datasets

| Dataset | Samples | Classes | Description |
|---------|---------|---------|-------------|
| FGPD | 8,272 | 21 | Functional Group Prediction |
| OPD | 3,018 | 109 | Odor Perception Prediction |

Data from [NIST Chemistry WebBook](https://webbook.nist.gov/chemistry/).

## Results

### Functional Group Prediction (FGPD)

| Model | Accuracy | F1-Score | PARAMs (M) | FLOPs (M) |
|-------|----------|----------|------------|-----------|
| AggMapNet | 0.966 | 0.867 | 0.435 | 411.761 |
| Ameta et al. | - | - | 1.607 | 20.946 |
| **CIRSNet** | **0.971** | **0.884** | **0.251** | **2.494** |

### Odor Prediction (OPD)

| Model | F1-Score | Precision | Recall |
|-------|----------|-----------|--------|
| Ameta et al. | 0.3425 | 0.3074 | 0.386 |
| CIRSNet | 0.3344 | 0.2853 | 0.4035 |
| **CIRSNet (Aug)** | **0.3562** | **0.3133** | **0.4111** |

## Interpretability: Grad-CAM++ Visualization

CIRSNet predictions can be interpreted using Grad-CAM++ to highlight spectral regions contributing to classification:

<p align="center">
  <img src="figures/grad_cam.png" alt="Grad-CAM++ Visualization" width="600"/>
</p>

**Figure:** Grad-CAM++ visualization on FTIR spectrum showing attention weights. Red indicates high relevance regions (functional group peaks), blue indicates low relevance.

## Repository Structure


```
CIRSNet/
├── cirsnet/
│   ├── __init__.py
│   ├── models/
│   │   ├── ssa.py          # Spectral-Spatial Attention
│   │   └── cirsnet.py      # Main model
│   ├── data/
│   │   ├── preprocessing.py # Interpolation, normalization
│   │   └── augmentation.py  # Data augmentation
│   ├── training/
│   │   └── trainer.py       # Training utilities, CV
│   └── evaluation/
│       └── metrics.py       # Evaluation metrics
├── scripts/
│   └── demo_cirsnet.py      # Demo script
├── requirements.txt
└── README.md
```

## Citation

```bibtex
@article{ameta2025cirsnet,
  title={CIRSNet: A Lightweight Chemometric Infrared Spectral Network for Spectral Analysis},
  author={Ameta, Durgesh and Sharma, Hardik and Hambarde, Praful and Behera, Laxmidhar},
  journal={IEEE Transactions on Instrumentation and Measurement},
  year={2025}
}
```

## License

MIT License

## Authors

- Durgesh Ameta - IIT Mandi (IKSMHA Center)
- Hardik Sharma - IIT Mandi (CAIR)
- Praful Hambarde - IIT Mandi (CAIR)
- Laxmidhar Behera - IIT Mandi (Director)
