"""
PrDiMP50 Tracker: Main tracking interface
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional, Tuple
from prdimp.models.prdimp import PrDiMP50
from prdimp.tracking.search_region import get_search_region, get_target_template
from prdimp.tracking.local_optimization import optimize_bbox_local, refine_with_iou_net
from prdimp.tracking.bounding_box import BoundingBox


class PrDiMPTracker:
    """
    PrDiMP50 Tracker for online visual tracking
    """
    
    def __init__(self, model: PrDiMP50, device='cuda', search_factor=2.0, 
                 use_iou_refinement=True):
        """
        Args:
            model: PrDiMP50 model
            device: Device for computation
            search_factor: Factor for search region size
            use_iou_refinement: Whether to use IoU refinement
        """
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        self.search_factor = search_factor
        self.use_iou_refinement = use_iou_refinement
        
        # Template features (updated online)
        self.target_features = None
        self.target_scale = None
    
    def initialize(self, image: np.ndarray, bbox: list):
        """
        Initialize tracker with first frame
        
        Args:
            image: First frame (H, W, 3) BGR
            bbox: Initial bounding box [x, y, w, h]
        """
        # Extract target template
        target_image, self.target_scale = get_target_template(image, bbox)
        
        # Convert to tensor and normalize
        target_tensor = self._preprocess_image(target_image)
        
        # Extract target features
        with torch.no_grad():
            target_features = self.model.backbone(target_tensor)
            self.target_features = target_features['layer2']  # Use layer2 features
    
    def track(self, image: np.ndarray) -> Tuple[list, float]:
        """
        Track object in new frame
        
        Args:
            image: Current frame (H, W, 3) BGR
        
        Returns:
            bbox: Predicted bounding box [x, y, w, h] in image coordinates
            confidence: Confidence score
        """
        if self.target_features is None:
            raise ValueError("Tracker not initialized. Call initialize() first.")
        
        # Get previous bbox estimate (from last frame or initialization)
        # For simplicity, we'll use search region around previous location
        # In practice, you'd maintain state of previous bbox
        prev_bbox = getattr(self, 'prev_bbox', None)
        if prev_bbox is None:
            # Use a default search region (should be improved with state management)
            H, W = image.shape[:2]
            center_x, center_y = W / 2, H / 2
            search_sz = max(H, W) * 0.3
            prev_bbox = [
                center_x - search_sz / 2,
                center_y - search_sz / 2,
                search_sz,
                search_sz
            ]
        
        # Extract search region
        search_image, search_bbox, scale = get_search_region(
            image, prev_bbox, self.search_factor
        )
        
        # Preprocess
        search_tensor = self._preprocess_image(search_image)
        search_region_size = (search_image.shape[0], search_image.shape[1])
        
        # Predict
        with torch.no_grad():
            predictions = self.model.predict(
                search_tensor,
                self.target_features,
                search_region_size
            )
        
        # Extract predictions
        cls_scores = predictions['classification_scores']
        bbox_mean = predictions['bbox_mean']
        bbox_variance = predictions['bbox_variance']
        
        # Local optimization
        best_bbox, confidence = optimize_bbox_local(
            cls_scores,
            bbox_mean,
            bbox_variance,
            search_region_size,
            stride=8
        )
        
        # IoU refinement
        if self.use_iou_refinement:
            search_features = self.model.backbone(search_tensor)
            search_feat = search_features['layer2']
            
            best_bbox_tensor = torch.tensor(
                best_bbox, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            
            refined_bbox, iou_score = self.model.refine_bbox_with_iou(
                search_feat,
                best_bbox_tensor,
                search_region_size
            )
            best_bbox = refined_bbox.squeeze().cpu().numpy().tolist()
        
        # Convert back to image coordinates
        # best_bbox is in search region coordinates
        cx, cy, w, h = best_bbox
        
        # Convert to original image coordinates
        x1 = prev_bbox[0] - (prev_bbox[2] * self.search_factor - prev_bbox[2]) / 2
        y1 = prev_bbox[1] - (prev_bbox[3] * self.search_factor - prev_bbox[3]) / 2
        
        # Scale back
        img_cx = x1 + cx / scale
        img_cy = y1 + cy / scale
        img_w = w / scale
        img_h = h / scale
        
        # Convert to (x, y, w, h) format
        img_bbox = [
            img_cx - img_w / 2,
            img_cy - img_h / 2,
            img_w,
            img_h
        ]
        
        # Clip to image boundaries
        H, W = image.shape[:2]
        img_bbox[0] = max(0, min(img_bbox[0], W))
        img_bbox[1] = max(0, min(img_bbox[1], H))
        img_bbox[2] = max(10, min(img_bbox[2], W - img_bbox[0]))
        img_bbox[3] = max(10, min(img_bbox[3], H - img_bbox[1]))
        
        # Update previous bbox for next frame
        self.prev_bbox = img_bbox
        
        return img_bbox, confidence
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input
        
        Args:
            image: Image (H, W, 3) BGR
        
        Returns:
            Preprocessed tensor (1, 3, H, W) RGB, normalized
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor and normalize
        image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float()
        image_tensor = image_tensor / 255.0
        
        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor.to(self.device)

