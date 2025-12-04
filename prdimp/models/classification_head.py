"""
Classification head for discriminative model prediction
Based on DiMP architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationHead(nn.Module):
    """
    Classification head that learns discriminative filters for target localization.
    This is the core component of DiMP that enables online learning.
    """
    
    def __init__(self, in_channels=512, filter_size=4, num_filters=1):
        """
        Args:
            in_channels: Number of input feature channels
            filter_size: Size of the learned filter (spatial dimension)
            num_filters: Number of filters to learn
        """
        super(ClassificationHead, self).__init__()
        
        self.in_channels = in_channels
        self.filter_size = filter_size
        self.num_filters = num_filters
        
        # Filter generation network
        # Takes target features and generates discriminative filters
        self.filter_generator = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_filters * filter_size * filter_size, kernel_size=1)
        )
        
        # Feature adjustment network
        self.feature_adjust = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, search_features, target_features, target_mask=None):
        """
        Forward pass: generate filters and apply to search features
        
        Args:
            search_features: Features from search region (B, C, H, W)
            target_features: Features from target template (B, C, H_t, W_t)
            target_mask: Optional mask for target region (B, 1, H_t, W_t)
        
        Returns:
            Classification scores (B, 1, H, W)
        """
        B, C, H, W = search_features.shape
        
        # Generate filters from target features
        if target_mask is not None:
            # Weight target features by mask
            target_features = target_features * target_mask
        
        # Average pool target features to fixed size
        target_pooled = F.adaptive_avg_pool2d(target_features, (self.filter_size, self.filter_size))
        
        # Generate filters
        filter_params = self.filter_generator(target_pooled)  # (B, num_filters*filter_size^2, 1, 1)
        filters = filter_params.view(B, self.num_filters, self.filter_size, self.filter_size)
        
        # Adjust search features
        adjusted_features = self.feature_adjust(search_features)
        
        # Apply filters using efficient tensor operations
        # Each filter is a spatial filter applied across all channels
        # We reshape to apply filters efficiently
        
        # Reshape filters: (B, num_filters, filter_size, filter_size) -> (B*num_filters, 1, filter_size, filter_size)
        filters_reshaped = filters.view(B * self.num_filters, 1, self.filter_size, self.filter_size)
        
        # Expand adjusted features for each filter: (B, C, H, W) -> (B*num_filters, C, H, W)
        adjusted_expanded = adjusted_features.repeat(1, self.num_filters, 1, 1)
        adjusted_expanded = adjusted_expanded.view(B * self.num_filters, C, H, W)
        
        # Apply filter to each channel and sum
        # Use depthwise convolution: each filter is applied to all channels independently
        # Then sum over channels
        scores_per_channel = []
        for c in range(C):
            feat_channel = adjusted_expanded[:, c:c+1, :, :]  # (B*num_filters, 1, H, W)
            score_c = F.conv2d(feat_channel, filters_reshaped, 
                             padding=self.filter_size // 2,
                             groups=B * self.num_filters)  # (B*num_filters, 1, H, W)
            scores_per_channel.append(score_c)
        
        # Sum over channels: (B*num_filters, 1, H, W)
        scores_flat = sum(scores_per_channel)
        
        # Reshape back: (B, num_filters, H, W)
        scores = scores_flat.view(B, self.num_filters, H, W)
        
        # Sum over filters if multiple
        if self.num_filters > 1:
            scores = scores.sum(dim=1, keepdim=True)
        
        return scores

