# Training Pipeline

## Overview

The training pipeline for PrDiMP50 follows a supervised learning approach using the GOT-10k dataset.

## Dataset

### GOT-10k

- **Training Split**: 9,335 sequences
- **Validation Split**: 180 sequences
- **Test Split**: 180 sequences (evaluation only)

**Data Format**:
- Images: RGB images with bounding box annotations
- Bounding Boxes: Format (x, y, w, h) - top-left corner, width, height
- Masks: Optional segmentation masks for target region

## Data Pipeline

### 1. Data Loading

- Load image pairs: search image and target template
- Extract bounding boxes and generate labels
- Apply data augmentation

### 2. Data Augmentation

**Spatial Augmentations**:
- Random translation
- Random scale
- Random rotation
- Random flip (horizontal)

**Color Augmentations**:
- Color jittering
- Random brightness/contrast
- Gaussian noise

### 3. Label Generation

**Classification Labels**:
- Generate Gaussian-shaped labels centered at target location
- Label value: exp(-d²/(2σ²)) where d is distance from center
- σ = 0.1 × search_region_size

**Regression Targets**:
- Convert bbox to (cx, cy, w, h) format relative to search region
- Normalize by search region size

## Loss Functions

### 1. Classification Loss (Focal Loss)

```
L_cls = -α(1-p_t)^γ log(p_t)
```

Where:
- `p_t` = predicted probability
- `α` = 0.25 (focusing parameter)
- `γ` = 2.0 (modulating factor)

**Purpose**: Focuses learning on hard examples and handles class imbalance.

### 2. Regression Loss (Negative Log-Likelihood)

```
L_reg = 0.5 * log(2πσ²) + 0.5 * (y - μ)² / σ²
```

Where:
- `μ` = predicted mean
- `σ²` = predicted variance
- `y` = target value

**Purpose**: Learns both bbox prediction and uncertainty estimation.

### 3. Total Loss

```
L_total = λ_cls * L_cls + λ_reg * L_reg
```

Default weights: `λ_cls = 1.0`, `λ_reg = 1.0`

## Training Configuration

### Hyperparameters

- **Batch Size**: 16-32 (depending on GPU memory)
- **Learning Rate**: 0.0001 (initial)
- **Optimizer**: AdamW
- **Weight Decay**: 0.0001
- **Epochs**: 50-100
- **Gradient Clipping**: 10.0

### Learning Rate Schedule

- **Warmup**: 5 epochs with linear warmup
- **Main Training**: Cosine annealing or step decay
- **Final LR**: 0.00001

### Training Strategy

1. **Stage 1**: Freeze backbone, train heads only (10 epochs)
2. **Stage 2**: Fine-tune all layers with lower LR (40+ epochs)

## Training Process

### Step-by-Step

1. **Initialize Model**: Load pretrained ResNet-50 weights
2. **Create Data Loaders**: Training and validation loaders
3. **Setup Optimizer**: AdamW with weight decay
4. **Setup Scheduler**: Learning rate scheduler
5. **Training Loop**:
   - For each epoch:
     - For each batch:
       - Forward pass
       - Compute loss
       - Backward pass
       - Update weights
     - Validate
     - Save checkpoint
     - Update learning rate

### Validation

- Evaluate on validation set every epoch
- Track best validation loss
- Save best model checkpoint

## Checkpointing

### Checkpoint Contents

- Model state dict
- Optimizer state dict
- Epoch number
- Best validation loss
- Training history

### Checkpoint Frequency

- **Best Model**: Saved whenever validation loss improves
- **Regular Checkpoints**: Every 10 epochs
- **Final Checkpoint**: At end of training

## Monitoring

### Metrics Tracked

- Training loss (total, classification, regression)
- Validation loss
- Learning rate
- Training time per epoch

### Visualization

- Loss curves
- Learning rate schedule
- Sample predictions (optional)

## Tips for Training

1. **Start with frozen backbone** to stabilize training
2. **Use mixed precision** (FP16) for faster training
3. **Monitor gradient norms** to detect training issues
4. **Use validation set** to prevent overfitting
5. **Data augmentation** is crucial for generalization
6. **Learning rate warmup** helps stabilize training

## Troubleshooting

### Common Issues

1. **Loss not decreasing**: Check learning rate, data loading
2. **NaN losses**: Check for invalid bboxes, reduce learning rate
3. **Overfitting**: Increase augmentation, add dropout, reduce model capacity
4. **Out of memory**: Reduce batch size, use gradient accumulation

## References

- GOT-10k Dataset: https://got-10k.aitestunion.com/
- Focal Loss: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017

