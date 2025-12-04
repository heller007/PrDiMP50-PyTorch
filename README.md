# PrDiMP50 PyTorch Implementation

A PyTorch implementation of PrDiMP50 (Probabilistic Discriminative Model Prediction for Visual Tracking), based on the paper "Learning Discriminative Model Prediction for Tracking" (ICCV 2019) and "Probabilistic Regression for Visual Tracking" (CVPR 2020).

## Overview

PrDiMP50 is a state-of-the-art visual object tracker that combines:
- **Discriminative Model Prediction (DiMP)**: Learns a discriminative model online for robust target localization
- **Probabilistic Regression**: Uses probabilistic regression instead of classification for better target estimation
- **IoU Refinement**: Employs an IoU prediction network for accurate bounding box refinement
- **ResNet-50 Backbone**: Uses ResNet-50 for feature extraction

## Features

- Full PyTorch implementation of PrDiMP50
- Training on GOT-10k dataset
- Evaluation on OTB, LaSOT, and GOT-10k benchmarks
- Online tracking with local optimization
- IoU-based bounding box refinement
- Comprehensive visualization tools

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

Or using conda:

```bash
conda env create -f environment.yml
conda activate prdimp50
```

### Setup

```bash
pip install -e .
```

## Quick Start

### Training

```bash
python scripts/train.py --config configs/train_got10k.yaml
```

### Testing

```bash
python scripts/test.py --config configs/test_otb.yaml
```

### Demo on Video

```bash
python scripts/demo_video.py --video path/to/video.mp4 --weights pretrained/prdimp50.pth
```

## Project Structure

```
PrDiMP50-Implementation/
├── prdimp/              # Core source code
│   ├── models/          # Network architectures
│   ├── training/        # Training logic
│   ├── tracking/        # Inference & online tracking
│   ├── datasets/        # Dataset loaders
│   ├── evaluation/      # Metrics & benchmark tools
│   ├── visualization/   # Visualization tools
│   └── utils/           # Common utilities
├── scripts/             # Entry-point scripts
├── configs/             # Configuration files
├── data/                # Dataset interfaces
└── experiments/         # Saved experiment logs
```

## Datasets

This implementation supports:
- **GOT-10k**: For training
- **OTB-100**: For evaluation
- **LaSOT**: For evaluation

Please download the datasets and place them in the `data/` directory. See `data/README.md` for details.

## Citation

If you use this code, please cite the original papers:

```bibtex
@inproceedings{bhat2019learning,
  title={Learning discriminative model prediction for tracking},
  author={Bhat, Goutam and Danelljan, Martin and Van Gool, Luc and Timofte, Radu},
  booktitle={ICCV},
  year={2019}
}

@inproceedings{danelljan2020probabilistic,
  title={Probabilistic regression for visual tracking},
  author={Danelljan, Martin and Bhat, Goutam and Khan, Fahad Shahbaz and Felsberg, Michael},
  booktitle={CVPR},
  year={2020}
}
```

## License

This implementation is for research purposes only.

