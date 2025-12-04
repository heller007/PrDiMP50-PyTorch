"""
PrDiMP50: Main model combining all components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from prdimp.models.backbone import ResNet50Backbone
from prdimp.models.classification_head import ClassificationHead
from prdimp.models.bbox_regression import BBoxRegressionHead
from prdimp.models.iou_net import IoUNet


class PrDiMP50(nn.Module):
    """
    PrDiMP50: Probabilistic Discriminative Model Prediction for Visual Tracking
    
    Combines:
    - ResNet-50 backbone for feature extraction
    - Classification head for discriminative target localization
    - Probabilistic regression head for bbox prediction
    - IoU network for bbox refinement
    """
    
    def __init__(self, backbone_pretrained=True, frozen_backbone_layers=None):
        """
        Args:
            backbone_pretrained: Whether to use pretrained ResNet-50
            frozen_backbone_layers: Layers to freeze in backbone
        """
        super(PrDiMP50, self).__init__()
        
        # Backbone
        self.backbone = ResNet50Backbone(
            pretrained=backbone_pretrained,
            frozen_layers=frozen_backbone_layers
        )
        
        # Feature dimension from layer2 (primary features)
        feat_dim = self.backbone.get_feature_dim('layer2')
        
        # Classification head (for target localization)
        self.classification_head = ClassificationHead(
            in_channels=feat_dim,
            filter_size=4,
            num_filters=1
        )
        
        # Probabilistic regression head (for bbox prediction)
        self.regression_head = BBoxRegressionHead(
            in_channels=feat_dim,
            hidden_dim=256
        )
        
        # IoU refinement network
        self.iou_net = IoUNet(
            in_channels=feat_dim,
            hidden_dim=256
        )
    
    def forward(self, search_images, target_images, target_masks=None):
        """
        Forward pass during training
        
        Args:
            search_images: Search region images (B, 3, H, W)
            target_images: Target template images (B, 3, H_t, W_t)
            target_masks: Optional target masks (B, 1, H_t, W_t)
        
        Returns:
            Dictionary containing:
            - classification_scores: (B, 1, H, W)
            - bbox_mean: (B, 4, H, W)
            - bbox_variance: (B, 4, H, W)
        """
        # Extract features
        search_features = self.backbone(search_images)
        target_features = self.backbone(target_images)
        
        # Use layer2 features (stride 8)
        search_feat = search_features['layer2']
        target_feat = target_features['layer2']
        
        # Classification scores
        if target_masks is not None:
            target_mask_feat = F.interpolate(
                target_masks,
                size=target_feat.shape[2:],
                mode='bilinear',
                align_corners=False
            )
        else:
            target_mask_feat = None
        
        classification_scores = self.classification_head(
            search_feat,
            target_feat,
            target_mask_feat
        )
        
        # Probabilistic regression
        bbox_mean, bbox_variance = self.regression_head(search_feat)
        
        return {
            'classification_scores': classification_scores,
            'bbox_mean': bbox_mean,
            'bbox_variance': bbox_variance
        }
    
    def predict(self, search_image, target_features, search_region_size):
        """
        Prediction during tracking
        
        Args:
            search_image: Single search region image (1, 3, H, W)
            target_features: Pre-extracted target features (1, C, H_t, W_t)
            search_region_size: Size of search region (height, width)
        
        Returns:
            Dictionary containing:
            - classification_scores: (1, 1, H, W)
            - bbox_mean: (1, H, W, 4)
            - bbox_variance: (1, H, W, 4)
        """
        # Extract search features
        search_features = self.backbone(search_image)
        search_feat = search_features['layer2']
        
        # Classification scores
        classification_scores = self.classification_head(
            search_feat,
            target_features,
            None
        )
        
        # Probabilistic regression
        bbox_mean, bbox_variance = self.regression_head.predict_bbox(
            search_feat,
            search_region_size,
            stride=8
        )
        
        return {
            'classification_scores': classification_scores,
            'bbox_mean': bbox_mean,
            'bbox_variance': bbox_variance
        }
    
    def refine_bbox_with_iou(self, features, initial_bbox, search_region_size):
        """
        Refine bounding box using IoU network
        
        Args:
            features: Feature maps (1, C, H, W)
            initial_bbox: Initial bbox (1, 4) [cx, cy, w, h]
            search_region_size: Size of search region
        
        Returns:
            refined_bbox: Refined bbox (1, 4)
            iou_score: IoU score (1, 1)
        """
        return self.iou_net.refine_bbox(
            features,
            initial_bbox,
            search_region_size,
            num_samples=10
        )

