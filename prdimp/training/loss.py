"""
Loss functions for PrDiMP50 training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PrDiMPLoss(nn.Module):
    """
    Combined loss for PrDiMP50 training:
    - Classification loss (focal loss)
    - Probabilistic regression loss (negative log-likelihood)
    """
    
    def __init__(self, cls_weight=1.0, reg_weight=1.0, focal_alpha=0.25, focal_gamma=2.0):
        """
        Args:
            cls_weight: Weight for classification loss
            reg_weight: Weight for regression loss
            focal_alpha: Alpha parameter for focal loss
            focal_gamma: Gamma parameter for focal loss
        """
        super(PrDiMPLoss, self).__init__()
        
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
    
    def focal_loss(self, pred, target, mask=None):
        """
        Focal loss for classification
        
        Args:
            pred: Predicted scores (B, 1, H, W)
            target: Target labels (B, 1, H, W) in [0, 1]
            mask: Optional mask for valid regions (B, 1, H, W)
        
        Returns:
            Focal loss value
        """
        # Binary cross entropy
        bce = F.binary_cross_entropy_with_logits(
            pred, target, reduction='none'
        )
        
        # Focal weight
        p_t = torch.exp(-bce)
        focal_weight = self.focal_alpha * (1 - p_t) ** self.focal_gamma
        
        loss = focal_weight * bce
        
        if mask is not None:
            loss = loss * mask
        
        return loss.mean()
    
    def probabilistic_regression_loss(self, mean_pred, var_pred, target_bbox, mask=None):
        """
        Negative log-likelihood loss for probabilistic regression
        
        Args:
            mean_pred: Predicted mean (B, 4, H, W) or (B, H, W, 4)
            var_pred: Predicted variance (B, 4, H, W) or (B, H, W, 4)
            target_bbox: Target bbox parameters (B, 4, H, W) or (B, H, W, 4)
            mask: Optional mask for valid regions
        
        Returns:
            NLL loss value
        """
        # Ensure consistent format (B, H, W, 4)
        if len(mean_pred.shape) == 4 and mean_pred.shape[1] == 4:
            mean_pred = mean_pred.permute(0, 2, 3, 1)
            var_pred = var_pred.permute(0, 2, 3, 1)
        
        if len(target_bbox.shape) == 4 and target_bbox.shape[1] == 4:
            target_bbox = target_bbox.permute(0, 2, 3, 1)
        
        # Compute negative log-likelihood under Gaussian assumption
        # NLL = 0.5 * log(2*pi*var) + 0.5 * (target - mean)^2 / var
        diff = target_bbox - mean_pred
        nll = 0.5 * torch.log(2 * math.pi * var_pred + 1e-6) + 0.5 * (diff ** 2) / (var_pred + 1e-6)
        
        if mask is not None:
            if len(mask.shape) == 4 and mask.shape[1] == 1:
                mask = mask.permute(0, 2, 3, 1)
            nll = nll * mask
        
        return nll.mean()
    
    def forward(self, predictions, targets):
        """
        Compute combined loss
        
        Args:
            predictions: Dictionary with 'classification_scores', 'bbox_mean', 'bbox_variance'
            targets: Dictionary with 'classification_labels', 'bbox_targets', 'mask'
        
        Returns:
            Dictionary with individual and total losses
        """
        # Classification loss
        cls_loss = self.focal_loss(
            predictions['classification_scores'],
            targets['classification_labels'],
            targets.get('mask')
        )
        
        # Regression loss
        reg_loss = self.probabilistic_regression_loss(
            predictions['bbox_mean'],
            predictions['bbox_variance'],
            targets['bbox_targets'],
            targets.get('mask')
        )
        
        # Total loss
        total_loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss
        
        return {
            'total_loss': total_loss,
            'classification_loss': cls_loss,
            'regression_loss': reg_loss
        }

