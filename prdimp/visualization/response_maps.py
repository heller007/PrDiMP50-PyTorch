"""
Response map visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import cv2


def visualize_response_map(response_map, image=None, save_path=None):
    """
    Visualize classification response map
    
    Args:
        response_map: Response map tensor (1, 1, H, W) or (H, W)
        image: Optional image to overlay on
        save_path: Optional path to save visualization
    """
    if len(response_map.shape) == 4:
        response_map = response_map.squeeze()
    elif len(response_map.shape) == 3:
        response_map = response_map.squeeze()
    
    response_map = response_map.detach().cpu().numpy()
    
    fig, axes = plt.subplots(1, 2 if image is not None else 1, figsize=(12, 6))
    
    if image is not None:
        # Overlay on image
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize response map to image size
        H, W = image.shape[:2]
        response_resized = cv2.resize(response_map, (W, H))
        
        axes[0].imshow(image)
        axes[0].set_title('Image')
        axes[0].axis('off')
        
        axes[1].imshow(response_resized, cmap='hot', alpha=0.7)
        axes[1].imshow(image, alpha=0.3)
        axes[1].set_title('Response Map Overlay')
        axes[1].axis('off')
    else:
        axes.imshow(response_map, cmap='hot')
        axes.set_title('Response Map')
        axes.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()

