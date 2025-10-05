# Multimodal Audio Spoofing Detection Using BiLSTM

Comparative study of three fusion strategies (Early, Late, and Hybrid Fusion) for audio spoofing detection on the ASVspoof 2019 PA dataset using BiLSTM networks.

## 📋 Overview

This project implements and compares three multimodal fusion approaches for detecting spoofed audio:

- **Early Fusion**: Concatenates Mel spectrogram and MFCC features at the input level
- **Late Fusion**: Trains separate models for each modality and fuses predictions
- **Hybrid Fusion**: Uses separate processing branches with intermediate hidden state fusion

## 🎯 Features

- BiLSTM-based architecture for temporal modeling
- Dual modality feature extraction (Mel Spectrogram + MFCC)
- Comprehensive comparison of fusion strategies
- Optimized data caching for faster training
- GPU support with DataParallel

## 📊 Results

| Fusion Strategy | Best Val Accuracy | Training Time | Parameters |
|-----------------|-------------------|---------------|------------|
| Early Fusion    | 93.89%            | ~2h           | ~500K      |
| Late Fusion     | 92.15%            | ~3h           | ~1M        |
| Hybrid Fusion   | 94.07%            | ~2.5h         | ~750K      |

*Trained on ASVspoof 2019 PA training set with 54,000 samples*

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Installation

Clone repository
```
git clone https://github.com/madhusudanhasbe/Multimodal_BiLSTM_Audio_Censoring.git
cd Multimodal_BiLSTM_Audio_Censoring
```

Create virtual environment
```
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
```

Install dependencies
```
pip install -r requirements.txt
```

### Dataset Setup

1. Download ASVspoof 2019 PA dataset from [official website](https://datashare.ed.ac.uk/handle/10283/3336)
2. Extract files to `data/` directory

### Training

Train Early Fusion model
```
python scripts/train_early_fusion.py
```

Train Late Fusion model
```
python scripts/train_late_fusion.py
```

Train Hybrid Fusion model
```
python scripts/train_hybrid_fusion.py
```

### Evaluation

```
python scripts/evaluate_model.py --model early --checkpoint models/bilstm_early_fusion_best.pth
```

## 📁 Project Structure
- **src/** - Source code modules
  - **data/** - Data loading and preprocessing
  - **models/** - Model architectures (early_fusion.py, late_fusion.py, hybrid_fusion.py)
  - **training/** - Training and evaluation functions
  - **utils/** - Utility functions
- **scripts/** - Executable training scripts
- **notebooks/** - Jupyter notebooks for experiments
- **models/** - Saved model checkpoints (.pth files)
- **results/** - Training logs and plots
- **data/** - Dataset directory (not tracked in git)

## 🔧 Configuration

Modify `src/config.py` to adjust:
- Audio parameters (sample rate, feature dimensions)
- Training hyperparameters (batch size, learning rate, epochs)
- File paths

## 📈 Monitoring Training

Training logs and metrics are saved in `results/` directory.

## 🧪 Experiments

Jupyter notebooks demonstrating each fusion strategy are available in `notebooks/`:
- `earlyfusionbilstm.ipynb`
- `latefusionbilstm.ipynb`
- `hybridfusionbilstm.ipynb`