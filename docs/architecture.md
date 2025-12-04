# PrDiMP50 Architecture

## Overview

PrDiMP50 (Probabilistic Discriminative Model Prediction) is a state-of-the-art visual object tracker that combines discriminative model prediction with probabilistic regression for robust and accurate tracking.

## Key Components

### 1. ResNet-50 Backbone

The backbone network extracts multi-scale features from input images:

- **Layer 2**: Primary features at stride 8 (512 channels) - used for tracking
- **Layer 3**: Secondary features at stride 16 (1024 channels)
- **Layer 4**: Deep features at stride 32 (2048 channels) - optional

The backbone is pretrained on ImageNet and can be fine-tuned during training.

### 2. Classification Head (DiMP)

The classification head learns discriminative filters online for target localization:

- **Filter Generator**: Generates discriminative filters from target template features
- **Feature Adjustment**: Adjusts search region features before filter application
- **Online Learning**: Adapts to target appearance changes during tracking

**Architecture**:
```
Target Features → Filter Generator → Filters (4×4)
Search Features → Feature Adjustment → Adjusted Features
Filters × Adjusted Features → Classification Scores
```

### 3. Probabilistic Regression Head

Unlike traditional regression that predicts a single bbox, PrDiMP predicts both mean and variance:

- **Mean Prediction**: Expected bbox parameters (cx, cy, w, h)
- **Variance Prediction**: Uncertainty estimates for each parameter
- **Probabilistic Loss**: Negative log-likelihood loss for training

**Benefits**:
- Provides uncertainty estimates
- More robust to ambiguous cases
- Better handling of occlusions and distractors

### 4. IoU Refinement Network

The IoU network refines bounding box predictions:

- **Feature Extraction**: Extracts features from search region
- **IoU Prediction**: Predicts IoU score for candidate bboxes
- **Local Optimization**: Samples candidates around initial prediction and selects best

**Refinement Process**:
1. Generate initial bbox from classification + regression
2. Sample candidate bboxes around initial prediction
3. Predict IoU for each candidate
4. Select candidate with highest IoU

## Forward Pass

### Training

```
Input: Search Image, Target Image, Target Mask (optional)
  ↓
Backbone Feature Extraction
  ↓
Classification Head → Classification Scores
Regression Head → Bbox Mean & Variance
  ↓
Loss Computation (Focal Loss + NLL Loss)
```

### Inference

```
Input: Search Image, Target Features (pre-extracted)
  ↓
Backbone Feature Extraction (search only)
  ↓
Classification Head → Classification Scores
Regression Head → Bbox Mean & Variance
  ↓
Local Optimization → Best Bbox
  ↓
IoU Refinement → Refined Bbox
```

## Key Innovations

1. **Probabilistic Regression**: First tracker to use probabilistic regression with uncertainty estimates
2. **Discriminative Learning**: Online learning of discriminative filters (from DiMP)
3. **IoU Refinement**: Accurate bbox refinement using IoU prediction network
4. **Multi-scale Features**: Uses ResNet-50 features at multiple scales

## Model Parameters

- **Backbone**: ResNet-50 (~25M parameters)
- **Classification Head**: ~2M parameters
- **Regression Head**: ~1M parameters
- **IoU Network**: ~500K parameters
- **Total**: ~28.5M parameters

## References

- Bhat et al., "Learning Discriminative Model Prediction for Tracking", ICCV 2019
- Danelljan et al., "Probabilistic Regression for Visual Tracking", CVPR 2020

