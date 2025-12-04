"""
Bounding box regression head for probabilistic regression
Based on PrDiMP paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class BBoxRegressionHead(nn.Module):
    """
    Probabilistic bounding box regression head.
    Predicts both mean and variance for bounding box parameters.
    """
    
    def __init__(self, in_channels=512, hidden_dim=256):
        """
        Args:
            in_channels: Number of input feature channels
            hidden_dim: Hidden dimension for regression network
        """
        super(BBoxRegressionHead, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        
        # Shared feature extraction
        self.shared_layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Mean prediction (4 values: center_x, center_y, width, height)
        self.mean_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 4, kernel_size=1)
        )
        
        # Variance prediction (4 values for uncertainty)
        self.var_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 4, kernel_size=1)
        )
        
        # Initialize variance head to predict small positive values
        self._init_variance_head()
    
    def _init_variance_head(self):
        """Initialize variance head to predict reasonable initial variances"""
        for m in self.var_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, -2.0)  # After sigmoid, gives ~0.12
    
    def forward(self, features):
        """
        Forward pass: predict mean and variance for bbox parameters
        
        Args:
            features: Input features (B, C, H, W)
        
        Returns:
            mean: Predicted mean bbox parameters (B, 4, H, W)
            variance: Predicted variance (B, 4, H, W)
        """
        # Shared feature extraction
        shared = self.shared_layers(features)
        
        # Predict mean (can be negative/positive)
        mean = self.mean_head(shared)
        
        # Predict variance (must be positive, use softplus)
        var_logit = self.var_head(shared)
        variance = F.softplus(var_logit) + 1e-6  # Ensure positive
        
        return mean, variance
    
    def predict_bbox(self, features, search_region_size, stride=16):
        """
        Predict bounding box from features
        
        Args:
            features: Input features (B, C, H, W)
            search_region_size: Size of search region (height, width)
            stride: Feature stride relative to input image
        
        Returns:
            bbox_mean: Mean bbox predictions (B, H, W, 4) in format [cx, cy, w, h]
            bbox_variance: Variance predictions (B, H, W, 4)
        """
        mean, variance = self.forward(features)
        
        # Convert to (B, H, W, 4) format
        mean = mean.permute(0, 2, 3, 1)  # (B, H, W, 4)
        variance = variance.permute(0, 2, 3, 1)  # (B, H, W, 4)
        
        # Scale predictions to image coordinates
        H, W = mean.shape[1:3]
        scale_x = search_region_size[1] / (W * stride)
        scale_y = search_region_size[0] / (H * stride)
        
        # Adjust center coordinates
        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, device=mean.device, dtype=mean.dtype),
            torch.arange(W, device=mean.device, dtype=mean.dtype),
            indexing='ij'
        )
        
        # Add grid offsets to center predictions
        mean[:, :, :, 0] = mean[:, :, :, 0] * scale_x + x_coords * stride
        mean[:, :, :, 1] = mean[:, :, :, 1] * scale_y + y_coords * stride
        mean[:, :, :, 2] = mean[:, :, :, 2] * scale_x  # width
        mean[:, :, :, 3] = mean[:, :, :, 3] * scale_y  # height
        
        return mean, variance

