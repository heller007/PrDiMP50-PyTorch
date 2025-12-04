"""
Evaluation metrics for tracking
"""

import numpy as np
from typing import List, Tuple


def compute_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """
    Compute IoU between two bounding boxes
    
    Args:
        bbox1: [x, y, w, h]
        bbox2: [x, y, w, h]
    
    Returns:
        IoU score
    """
    x1_1, y1_1, w1, h1 = bbox1
    x1_2, y1_2, w2, h2 = bbox2
    
    x2_1 = x1_1 + w1
    y2_1 = y1_1 + h1
    x2_2 = x1_2 + w2
    y2_2 = y1_2 + h2
    
    # Intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    union = w1 * h1 + w2 * h2 - intersection
    
    return intersection / union if union > 0 else 0.0


def compute_success_plot(predicted_bboxes: List[List[float]], 
                        groundtruth_bboxes: List[List[float]],
                        thresholds: np.ndarray = None) -> Tuple[np.ndarray, float]:
    """
    Compute success plot (IoU vs threshold)
    
    Args:
        predicted_bboxes: List of predicted bboxes
        groundtruth_bboxes: List of groundtruth bboxes
        thresholds: IoU thresholds (default: 0 to 1, step 0.01)
    
    Returns:
        success_rates: Success rates at each threshold
        auc: Area under curve
    """
    if thresholds is None:
        thresholds = np.arange(0, 1.01, 0.01)
    
    ious = []
    for pred, gt in zip(predicted_bboxes, groundtruth_bboxes):
        iou = compute_iou(pred, gt)
        ious.append(iou)
    
    ious = np.array(ious)
    success_rates = []
    
    for threshold in thresholds:
        success_rate = np.mean(ious >= threshold)
        success_rates.append(success_rate)
    
    success_rates = np.array(success_rates)
    auc = np.mean(success_rates)
    
    return success_rates, auc


def compute_precision_plot(predicted_bboxes: List[List[float]],
                           groundtruth_bboxes: List[List[float]],
                           thresholds: np.ndarray = None) -> Tuple[np.ndarray, float]:
    """
    Compute precision plot (center error vs threshold)
    
    Args:
        predicted_bboxes: List of predicted bboxes
        groundtruth_bboxes: List of groundtruth bboxes
        thresholds: Distance thresholds in pixels
    
    Returns:
        precision_rates: Precision rates at each threshold
        prec_20: Precision at 20 pixels
    """
    if thresholds is None:
        thresholds = np.arange(0, 51, 1)
    
    center_errors = []
    for pred, gt in zip(predicted_bboxes, groundtruth_bboxes):
        # Center coordinates
        pred_cx = pred[0] + pred[2] / 2
        pred_cy = pred[1] + pred[3] / 2
        gt_cx = gt[0] + gt[2] / 2
        gt_cy = gt[1] + gt[3] / 2
        
        error = np.sqrt((pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2)
        center_errors.append(error)
    
    center_errors = np.array(center_errors)
    precision_rates = []
    
    for threshold in thresholds:
        precision_rate = np.mean(center_errors <= threshold)
        precision_rates.append(precision_rate)
    
    precision_rates = np.array(precision_rates)
    prec_20 = precision_rates[20] if len(precision_rates) > 20 else precision_rates[-1]
    
    return precision_rates, prec_20

