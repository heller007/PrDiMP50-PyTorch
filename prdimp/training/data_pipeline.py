"""
Data pipeline for training: sample pairs and create targets
"""

import torch
import numpy as np
import cv2
from typing import Dict, Tuple


def sample_target_search_pair(image, bbox, search_factor=2.0, output_sz=256):
    """
    Sample target template and search region from image
    
    Args:
        image: Input image (H, W, 3) numpy array
        bbox: Bounding box [x, y, w, h] in image coordinates
        search_factor: Factor for search region size relative to target
        output_sz: Output size for both target and search
    
    Returns:
        target_image: Target template (output_sz, output_sz, 3)
        search_image: Search region (output_sz, output_sz, 3)
        target_bbox: Target bbox in target image coordinates
        search_bbox: Target bbox in search image coordinates
    """
    H, W = image.shape[:2]
    x, y, w, h = bbox
    
    # Target template: crop around bbox with some context
    context = 0.5
    target_sz = max(w, h) * (1 + context)
    target_center = (x + w / 2, y + h / 2)
    
    # Crop target
    target_bbox_crop = [
        target_center[0] - target_sz / 2,
        target_center[1] - target_sz / 2,
        target_sz,
        target_sz
    ]
    target_image = crop_and_resize(image, target_bbox_crop, output_sz)
    
    # Convert target bbox to target image coordinates
    scale = output_sz / target_sz
    target_bbox = [
        (x - target_bbox_crop[0]) * scale,
        (y - target_bbox_crop[1]) * scale,
        w * scale,
        h * scale
    ]
    
    # Search region: larger area around target
    search_sz = target_sz * search_factor
    search_center = target_center
    
    # Add some random offset for data augmentation
    offset_factor = 0.1
    offset_x = np.random.uniform(-offset_factor, offset_factor) * search_sz
    offset_y = np.random.uniform(-offset_factor, offset_factor) * search_sz
    search_center = (search_center[0] + offset_x, search_center[1] + offset_y)
    
    # Ensure search region is within image
    search_center = (
        np.clip(search_center[0], search_sz / 2, W - search_sz / 2),
        np.clip(search_center[1], search_sz / 2, H - search_sz / 2)
    )
    
    search_bbox_crop = [
        search_center[0] - search_sz / 2,
        search_center[1] - search_sz / 2,
        search_sz,
        search_sz
    ]
    search_image = crop_and_resize(image, search_bbox_crop, output_sz)
    
    # Convert target bbox to search image coordinates
    search_bbox = [
        (x - search_bbox_crop[0]) * scale,
        (y - search_bbox_crop[1]) * scale,
        w * scale,
        h * scale
    ]
    
    return target_image, search_image, target_bbox, search_bbox


def crop_and_resize(image, bbox, output_sz):
    """
    Crop and resize image region
    
    Args:
        image: Input image (H, W, 3)
        bbox: Bounding box [x, y, w, h]
        output_sz: Output size
    
    Returns:
        Cropped and resized image (output_sz, output_sz, 3)
    """
    x, y, w, h = bbox
    x, y, w, h = int(x), int(y), int(w), int(h)
    
    # Crop
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image.shape[1], x + w)
    y2 = min(image.shape[0], y + h)
    
    crop = image[y1:y2, x1:x2]
    
    # Pad if necessary
    if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0]:
        pad_x1 = max(0, -x1)
        pad_y1 = max(0, -y1)
        pad_x2 = max(0, x2 - image.shape[1])
        pad_y2 = max(0, y2 - image.shape[0])
        crop = cv2.copyMakeBorder(
            crop, pad_y1, pad_y2, pad_x1, pad_x2,
            cv2.BORDER_REPLICATE
        )
    
    # Resize
    crop_resized = cv2.resize(crop, (output_sz, output_sz))
    
    return crop_resized


def create_classification_target(search_bbox, output_sz, stride=8):
    """
    Create classification target (Gaussian response map)
    
    Args:
        search_bbox: Target bbox in search image [cx, cy, w, h]
        output_sz: Size of search image
        stride: Feature stride
    
    Returns:
        Classification target (H, W) with Gaussian response
    """
    H = W = output_sz // stride
    
    cx, cy = search_bbox[0] / stride, search_bbox[1] / stride
    w, h = search_bbox[2] / stride, search_bbox[3] / stride
    
    # Create Gaussian response
    y_coords, x_coords = np.meshgrid(
        np.arange(H), np.arange(W), indexing='ij'
    )
    
    # Gaussian centered at target
    sigma = min(w, h) / 3.0
    response = np.exp(
        -((x_coords - cx) ** 2 + (y_coords - cy) ** 2) / (2 * sigma ** 2)
    )
    
    return response.astype(np.float32)


def create_regression_target(search_bbox, output_sz, stride=8):
    """
    Create regression target (bbox parameters per pixel)
    
    Args:
        search_bbox: Target bbox in search image [cx, cy, w, h]
        output_sz: Size of search image
        stride: Feature stride
    
    Returns:
        Regression target (H, W, 4) with bbox parameters
    """
    H = W = output_sz // stride
    
    cx, cy = search_bbox[0] / stride, search_bbox[1] / stride
    w, h = search_bbox[2] / stride, search_bbox[3] / stride
    
    # Create coordinate grids
    y_coords, x_coords = np.meshgrid(
        np.arange(H), np.arange(W), indexing='ij'
    )
    
    # Relative bbox parameters
    target = np.zeros((H, W, 4), dtype=np.float32)
    target[:, :, 0] = cx - x_coords  # delta_x
    target[:, :, 1] = cy - y_coords  # delta_y
    target[:, :, 2] = w
    target[:, :, 3] = h
    
    return target

