"""
Feature map visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import torch


def visualize_features(features, save_path=None):
    """
    Visualize feature maps
    
    Args:
        features: Feature tensor (B, C, H, W) or (C, H, W)
        save_path: Optional path to save visualization
    """
    if len(features.shape) == 4:
        features = features[0]  # Take first batch
    
    features = features.detach().cpu().numpy()
    C, H, W = features.shape
    
    # Visualize first 16 channels
    n_channels = min(16, C)
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    
    for i in range(n_channels):
        row = i // 4
        col = i % 4
        feat_map = features[i]
        
        axes[row, col].imshow(feat_map, cmap='hot')
        axes[row, col].set_title(f'Channel {i}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()

