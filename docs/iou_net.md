# IoU Network for Bounding Box Refinement

## Overview

The IoU Network is a key component of PrDiMP50 that refines bounding box predictions by predicting Intersection over Union (IoU) scores for candidate boxes.

## Motivation

Traditional trackers predict bounding boxes directly, but:
- Single predictions may not be optimal
- No way to evaluate prediction quality
- Difficult to handle ambiguous cases

IoU Network addresses these by:
- Predicting IoU scores for any candidate bbox
- Enabling local optimization around initial prediction
- Providing quality estimates for predictions

## Architecture

### Input

1. **Feature Maps**: Extracted from search region (B, C, H, W)
2. **Bounding Box Parameters**: (cx, cy, w, h) format

### Network Structure

```
Features → Feature Extractor (Conv layers)
  ↓
Global Average Pooling → Feature Vector
  ↓
Concatenate with Bbox Params → Combined Vector
  ↓
IoU Head (MLP) → IoU Score [0, 1]
```

### Components

1. **Feature Extractor**:
   - 2× Conv2d layers (C → hidden_dim → hidden_dim)
   - ReLU activations
   - Extracts spatial features

2. **IoU Head**:
   - Input: Feature vector + bbox params (hidden_dim + 4)
   - 2× Linear layers (hidden_dim)
   - Output: Single scalar (IoU score)
   - Sigmoid activation (IoU ∈ [0, 1])

## Refinement Process

### Algorithm

1. **Initial Prediction**: Get bbox from classification + regression heads
2. **Sample Candidates**: Generate N candidate boxes around initial prediction
   - Add Gaussian noise to center and size
   - Scale noise relative to bbox size
3. **Predict IoU**: For each candidate, predict IoU score
4. **Select Best**: Choose candidate with highest IoU
5. **Optional Iteration**: Can repeat with new candidates around best

### Candidate Sampling

```python
# Perturbations
perturbations = Gaussian(0, 0.1) * bbox_size

# Scale perturbations
center_perturb = perturbations[:2] * bbox_size * 0.1
size_perturb = perturbations[2:] * bbox_size * 0.1

# Generate candidates
candidates = initial_bbox + perturbations
```

### Number of Samples

- **Training**: 10-20 samples
- **Inference**: 10 samples (good balance of accuracy/speed)
- **High Accuracy**: 50+ samples (slower)

## Training

### Loss Function

Binary cross-entropy loss:

```
L_iou = -y * log(ŷ) - (1-y) * log(1-ŷ)
```

Where:
- `y` = ground truth IoU
- `ŷ` = predicted IoU

### Ground Truth IoU

For training, compute IoU between:
- Candidate bbox
- Ground truth bbox

### Training Data

- Sample positive pairs (high IoU)
- Sample negative pairs (low IoU)
- Balance positive/negative ratio

## Integration with PrDiMP50

### During Tracking

1. Classification head → initial location
2. Regression head → initial bbox
3. IoU Network → refine bbox

### Benefits

- **Accuracy**: Improves bbox accuracy by 2-5% IoU
- **Robustness**: Handles ambiguous cases better
- **Quality Estimation**: Provides confidence scores

## Implementation Details

### Feature Extraction

- Uses same features as classification head (layer2)
- Global average pooling for spatial aggregation
- Concatenates bbox params as additional input

### Efficiency

- Fast inference: ~1ms per refinement (10 samples)
- Can be disabled for speed-critical applications
- Parallelizable across samples

## Ablation Studies

Key findings from papers:

1. **IoU refinement improves accuracy**: +2-5% IoU
2. **More samples help**: Diminishing returns after 10-20
3. **Feature quality matters**: Better features → better IoU prediction
4. **Bbox parameterization**: (cx, cy, w, h) works well

## Usage Example

```python
# Initial prediction
initial_bbox = [cx, cy, w, h]

# Refine with IoU network
refined_bbox, iou_score = model.refine_bbox_with_iou(
    features,
    initial_bbox,
    search_region_size,
    num_samples=10
)

# Use refined bbox if IoU score is high
if iou_score > 0.5:
    final_bbox = refined_bbox
else:
    final_bbox = initial_bbox  # Fallback
```

## References

- Danelljan et al., "Probabilistic Regression for Visual Tracking", CVPR 2020
- Jiang et al., "Acquisition of Localization Confidence for Accurate Object Detection", ECCV 2018 (IoU-Net)

