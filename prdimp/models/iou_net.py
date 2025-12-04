"""
IoU prediction network for bounding box refinement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IoUNet(nn.Module):
    """
    IoU prediction network that refines bounding box predictions
    by predicting IoU scores for candidate boxes.
    """
    
    def __init__(self, in_channels=512, hidden_dim=256):
        """
        Args:
            in_channels: Number of input feature channels
            hidden_dim: Hidden dimension for IoU prediction network
        """
        super(IoUNet, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        
        # Feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # IoU prediction head
        # Takes features and bbox parameters as input
        self.iou_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),  # +4 for bbox params
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # IoU is in [0, 1]
        )
    
    def forward(self, features, bbox_params):
        """
        Predict IoU for given features and bbox parameters
        
        Args:
            features: Feature maps (B, C, H, W)
            bbox_params: Bounding box parameters (B, 4) or (B, H, W, 4)
                        Format: [center_x, center_y, width, height]
        
        Returns:
            iou_scores: Predicted IoU scores (B, 1) or (B, H, W, 1)
        """
        # Extract features
        feat = self.feature_extractor(features)
        
        # Global average pooling to get feature vector per spatial location
        if len(bbox_params.shape) == 2:
            # Single bbox per image
            feat_pooled = F.adaptive_avg_pool2d(feat, (1, 1))  # (B, hidden_dim, 1, 1)
            feat_pooled = feat_pooled.view(feat_pooled.size(0), -1)  # (B, hidden_dim)
            
            # Concatenate with bbox params
            combined = torch.cat([feat_pooled, bbox_params], dim=1)  # (B, hidden_dim + 4)
            
            # Predict IoU
            iou = self.iou_head(combined)  # (B, 1)
            
        else:
            # Multiple bboxes (per-pixel predictions)
            B, H, W, _ = bbox_params.shape
            feat_flat = feat.permute(0, 2, 3, 1)  # (B, H, W, hidden_dim)
            feat_flat = feat_flat.reshape(B * H * W, self.hidden_dim)
            
            bbox_flat = bbox_params.reshape(B * H * W, 4)
            
            # Concatenate
            combined = torch.cat([feat_flat, bbox_flat], dim=1)  # (B*H*W, hidden_dim + 4)
            
            # Predict IoU
            iou = self.iou_head(combined)  # (B*H*W, 1)
            iou = iou.view(B, H, W, 1)
        
        return iou
    
    def refine_bbox(self, features, initial_bbox, search_region_size, num_samples=10):
        """
        Refine bounding box by sampling candidates and selecting best IoU
        
        Args:
            features: Feature maps (B, C, H, W)
            initial_bbox: Initial bbox prediction (B, 4) [cx, cy, w, h]
            search_region_size: Size of search region
            num_samples: Number of candidate boxes to sample
        
        Returns:
            refined_bbox: Refined bbox (B, 4)
            best_iou: Best IoU score (B, 1)
        """
        B = features.size(0)
        device = features.device
        
        # Sample candidate boxes around initial prediction
        # Add small perturbations
        perturbations = torch.randn(B, num_samples, 4, device=device) * 0.1
        
        # Scale perturbations relative to bbox size
        initial_bbox_expanded = initial_bbox.unsqueeze(1)  # (B, 1, 4)
        scale = initial_bbox_expanded[:, :, 2:4]  # width, height
        perturbations[:, :, 0:2] *= scale * 0.1  # center perturbations
        perturbations[:, :, 2:4] *= scale * 0.1  # size perturbations
        
        candidate_bboxes = initial_bbox_expanded + perturbations  # (B, num_samples, 4)
        
        # Ensure valid bboxes
        candidate_bboxes[:, :, 2:4] = torch.clamp(candidate_bboxes[:, :, 2:4], min=10)
        candidate_bboxes[:, :, 0] = torch.clamp(
            candidate_bboxes[:, :, 0],
            min=candidate_bboxes[:, :, 2] / 2,
            max=search_region_size[1] - candidate_bboxes[:, :, 2] / 2
        )
        candidate_bboxes[:, :, 1] = torch.clamp(
            candidate_bboxes[:, :, 1],
            min=candidate_bboxes[:, :, 3] / 2,
            max=search_region_size[0] - candidate_bboxes[:, :, 3] / 2
        )
        
        # Predict IoU for all candidates
        best_bboxes = []
        best_ious = []
        
        for i in range(B):
            # Repeat features for all candidates
            feat_repeated = features[i:i+1].repeat(num_samples, 1, 1, 1)
            bbox_candidates = candidate_bboxes[i]  # (num_samples, 4)
            
            # Predict IoU
            ious = self.forward(feat_repeated, bbox_candidates)  # (num_samples, 1)
            
            # Select best
            best_idx = ious.argmax()
            best_bboxes.append(bbox_candidates[best_idx])
            best_ious.append(ious[best_idx])
        
        refined_bbox = torch.stack(best_bboxes)  # (B, 4)
        best_iou = torch.stack(best_ious)  # (B, 1)
        
        return refined_bbox, best_iou

