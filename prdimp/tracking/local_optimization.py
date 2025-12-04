"""
Local optimization for bounding box refinement
"""

import torch
import torch.nn.functional as F
import numpy as np
from prdimp.tracking.bounding_box import BoundingBox


def optimize_bbox_local(classification_scores, bbox_mean, bbox_variance, 
                        search_region_size, stride=8, window_size=5):
    """
    Perform local optimization to find best bounding box
    
    Args:
        classification_scores: Classification scores (1, 1, H, W)
        bbox_mean: Predicted bbox means (1, H, W, 4)
        bbox_variance: Predicted bbox variances (1, H, W, 4)
        search_region_size: Size of search region (height, width)
        stride: Feature stride
        window_size: Window size for local search
    
    Returns:
        best_bbox: Best bounding box (cx, cy, w, h)
        confidence: Confidence score
    """
    # Find peak in classification scores
    scores = classification_scores.squeeze().cpu().numpy()
    H, W = scores.shape
    
    # Find maximum location
    max_idx = np.unravel_index(np.argmax(scores), scores.shape)
    peak_y, peak_x = max_idx
    
    # Local search around peak
    y_min = max(0, peak_y - window_size // 2)
    y_max = min(H, peak_y + window_size // 2 + 1)
    x_min = max(0, peak_x - window_size // 2)
    x_max = min(W, peak_x + window_size // 2 + 1)
    
    # Extract local region
    local_scores = scores[y_min:y_max, x_min:x_max]
    local_mean = bbox_mean[0, y_min:y_max, x_min:x_max].cpu().numpy()
    local_var = bbox_variance[0, y_min:y_max, x_min:x_max].cpu().numpy()
    
    # Weight by classification scores
    weights = local_scores / (local_scores.sum() + 1e-6)
    weights = weights[:, :, np.newaxis]
    
    # Weighted average of bbox predictions
    weighted_mean = (local_mean * weights).sum(axis=(0, 1))
    
    # Get bbox at peak location
    peak_bbox = local_mean[peak_y - y_min, peak_x - x_min]
    
    # Use peak bbox (more accurate than weighted average for small regions)
    best_bbox = peak_bbox
    
    # Convert to image coordinates
    cx = best_bbox[0]
    cy = best_bbox[1]
    w = best_bbox[2]
    h = best_bbox[3]
    
    confidence = float(scores[peak_y, peak_x])
    
    return [cx, cy, w, h], confidence


def refine_with_iou_net(model, features, initial_bbox, search_region_size):
    """
    Refine bounding box using IoU network
    
    Args:
        model: PrDiMP50 model
        features: Feature maps (1, C, H, W)
        initial_bbox: Initial bbox prediction (cx, cy, w, h)
        search_region_size: Size of search region
    
    Returns:
        refined_bbox: Refined bbox (cx, cy, w, h)
        iou_score: Predicted IoU
    """
    initial_bbox_tensor = torch.tensor(
        initial_bbox, dtype=torch.float32, device=features.device
    ).unsqueeze(0)
    
    refined_bbox, iou_score = model.refine_bbox_with_iou(
        features,
        initial_bbox_tensor,
        search_region_size
    )
    
    refined_bbox = refined_bbox.squeeze().cpu().numpy()
    iou_score = iou_score.item()
    
    return refined_bbox.tolist(), iou_score

