"""
Search region utilities for tracking
"""

import numpy as np
import cv2
from prdimp.tracking.bounding_box import BoundingBox


def get_search_region(image, bbox, search_factor=2.0, output_sz=256):
    """
    Extract search region around target
    
    Args:
        image: Input image (H, W, 3)
        bbox: Target bounding box (x, y, w, h)
        search_factor: Factor for search region size
        output_sz: Output size
    
    Returns:
        search_image: Search region (output_sz, output_sz, 3)
        search_bbox: Target bbox in search region coordinates
        scale: Scale factor from original to search region
    """
    H, W = image.shape[:2]
    x, y, w, h = bbox
    
    # Compute search region size
    target_sz = max(w, h)
    search_sz = target_sz * search_factor
    
    # Center of search region (target center)
    center_x = x + w / 2
    center_y = y + h / 2
    
    # Crop search region
    x1 = int(center_x - search_sz / 2)
    y1 = int(center_y - search_sz / 2)
    x2 = int(center_x + search_sz / 2)
    y2 = int(center_y + search_sz / 2)
    
    # Pad if necessary
    pad_x1 = max(0, -x1)
    pad_y1 = max(0, -y1)
    pad_x2 = max(0, x2 - W)
    pad_y2 = max(0, y2 - H)
    
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(W, x2)
    y2 = min(H, y2)
    
    crop = image[y1:y2, x1:x2]
    
    if pad_x1 > 0 or pad_y1 > 0 or pad_x2 > 0 or pad_y2 > 0:
        crop = cv2.copyMakeBorder(
            crop, pad_y1, pad_y2, pad_x1, pad_x2,
            cv2.BORDER_REPLICATE
        )
    
    # Resize to output size
    scale = output_sz / search_sz
    search_image = cv2.resize(crop, (output_sz, output_sz))
    
    # Convert bbox to search region coordinates
    search_x = (x - x1 + pad_x1) * scale
    search_y = (y - y1 + pad_y1) * scale
    search_w = w * scale
    search_h = h * scale
    
    search_bbox = [search_x, search_y, search_w, search_h]
    
    return search_image, search_bbox, scale


def get_target_template(image, bbox, output_sz=128):
    """
    Extract target template
    
    Args:
        image: Input image (H, W, 3)
        bbox: Target bounding box (x, y, w, h)
        output_sz: Output size
    
    Returns:
        target_image: Target template (output_sz, output_sz, 3)
        scale: Scale factor
    """
    H, W = image.shape[:2]
    x, y, w, h = bbox
    
    # Add context
    context = 0.5
    target_sz = max(w, h) * (1 + context)
    
    center_x = x + w / 2
    center_y = y + h / 2
    
    # Crop
    x1 = int(center_x - target_sz / 2)
    y1 = int(center_y - target_sz / 2)
    x2 = int(center_x + target_sz / 2)
    y2 = int(center_y + target_sz / 2)
    
    # Pad if necessary
    pad_x1 = max(0, -x1)
    pad_y1 = max(0, -y1)
    pad_x2 = max(0, x2 - W)
    pad_y2 = max(0, y2 - H)
    
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(W, x2)
    y2 = min(H, y2)
    
    crop = image[y1:y2, x1:x2]
    
    if pad_x1 > 0 or pad_y1 > 0 or pad_x2 > 0 or pad_y2 > 0:
        crop = cv2.copyMakeBorder(
            crop, pad_y1, pad_y2, pad_x1, pad_x2,
            cv2.BORDER_REPLICATE
        )
    
    # Resize
    scale = output_sz / target_sz
    target_image = cv2.resize(crop, (output_sz, output_sz))
    
    return target_image, scale

