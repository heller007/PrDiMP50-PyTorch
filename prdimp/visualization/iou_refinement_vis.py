"""
IoU refinement visualization
Shows how IoU network refines bounding boxes
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import cv2
from typing import List, Tuple


def visualize_iou_refinement(image, initial_bboxes, refined_bboxes, iou_scores,
                            search_region=None, save_path=None):
    """
    Visualize IoU refinement process
    
    Args:
        image: Input image (H, W, 3) BGR or RGB
        initial_bboxes: List of initial bboxes [(cx, cy, w, h), ...]
        refined_bboxes: List of refined bboxes [(cx, cy, w, h), ...]
        iou_scores: List of IoU scores [float, ...]
        search_region: Optional search region bbox (x, y, w, h)
        save_path: Optional path to save visualization
    """
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Convert BGR to RGB if needed
        if image.dtype == np.uint8:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
    else:
        image_rgb = image
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Initial bboxes
    axes[0].imshow(image_rgb)
    axes[0].set_title('Initial Bounding Boxes', fontsize=14, fontweight='bold')
    
    for i, bbox in enumerate(initial_bboxes):
        cx, cy, w, h = bbox
        x = cx - w / 2
        y = cy - h / 2
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2, edgecolor='red', facecolor='none', linestyle='--'
        )
        axes[0].add_patch(rect)
        axes[0].text(x, y - 5, f'Init {i+1}', color='red', fontsize=10, fontweight='bold')
    
    if search_region:
        sr_x, sr_y, sr_w, sr_h = search_region
        sr_rect = patches.Rectangle(
            (sr_x, sr_y), sr_w, sr_h,
            linewidth=2, edgecolor='blue', facecolor='none', linestyle=':'
        )
        axes[0].add_patch(sr_rect)
        axes[0].text(sr_x, sr_y - 5, 'Search Region', color='blue', fontsize=10)
    
    axes[0].axis('off')
    
    # Plot 2: Refined bboxes with IoU scores
    axes[1].imshow(image_rgb)
    axes[1].set_title('Refined Bounding Boxes (IoU Refinement)', fontsize=14, fontweight='bold')
    
    for i, (bbox, iou) in enumerate(zip(refined_bboxes, iou_scores)):
        cx, cy, w, h = bbox
        x = cx - w / 2
        y = cy - h / 2
        
        # Color based on IoU score
        color = plt.cm.viridis(iou)  # Green for high IoU, purple for low
        
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=3, edgecolor=color, facecolor='none', linestyle='-'
        )
        axes[1].add_patch(rect)
        axes[1].text(
            x, y - 5, f'Refined {i+1}\nIoU: {iou:.3f}',
            color=color, fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
        )
    
    if search_region:
        sr_x, sr_y, sr_w, sr_h = search_region
        sr_rect = patches.Rectangle(
            (sr_x, sr_y), sr_w, sr_h,
            linewidth=2, edgecolor='blue', facecolor='none', linestyle=':'
        )
        axes[1].add_patch(sr_rect)
    
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def visualize_iou_sampling(image, initial_bbox, candidate_bboxes, iou_scores,
                          num_show=20, save_path=None):
    """
    Visualize IoU sampling process showing candidate boxes
    
    Args:
        image: Input image (H, W, 3)
        initial_bbox: Initial bbox (cx, cy, w, h)
        candidate_bboxes: List of candidate bboxes [(cx, cy, w, h), ...]
        iou_scores: List of IoU scores [float, ...]
        num_show: Number of candidates to show
        save_path: Optional path to save visualization
    """
    if len(image.shape) == 3 and image.shape[2] == 3:
        if image.dtype == np.uint8:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
    else:
        image_rgb = image
    
    # Sort by IoU score
    sorted_indices = np.argsort(iou_scores)[::-1]
    top_candidates = sorted_indices[:num_show]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Initial bbox and all candidates
    axes[0].imshow(image_rgb)
    axes[0].set_title(f'Initial Bbox + Top {num_show} Candidates', fontsize=14, fontweight='bold')
    
    # Draw initial bbox
    cx, cy, w, h = initial_bbox
    x = cx - w / 2
    y = cy - h / 2
    rect = patches.Rectangle(
        (x, y), w, h,
        linewidth=3, edgecolor='red', facecolor='none', linestyle='--'
    )
    axes[0].add_patch(rect)
    axes[0].text(x, y - 5, 'Initial', color='red', fontsize=12, fontweight='bold')
    
    # Draw top candidates
    for idx in top_candidates:
        bbox = candidate_bboxes[idx]
        iou = iou_scores[idx]
        cx, cy, w, h = bbox
        x = cx - w / 2
        y = cy - h / 2
        
        # Alpha based on IoU
        alpha = iou
        color = plt.cm.viridis(iou)
        
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=1, edgecolor=color, facecolor='none', alpha=alpha
        )
        axes[0].add_patch(rect)
    
    axes[0].axis('off')
    
    # Plot 2: Best candidate
    axes[1].imshow(image_rgb)
    axes[1].set_title('Best Refined Bbox', fontsize=14, fontweight='bold')
    
    # Draw initial
    cx, cy, w, h = initial_bbox
    x = cx - w / 2
    y = cy - h / 2
    rect = patches.Rectangle(
        (x, y), w, h,
        linewidth=2, edgecolor='red', facecolor='none', linestyle='--'
    )
    axes[1].add_patch(rect)
    
    # Draw best
    best_idx = sorted_indices[0]
    best_bbox = candidate_bboxes[best_idx]
    best_iou = iou_scores[best_idx]
    cx, cy, w, h = best_bbox
    x = cx - w / 2
    y = cy - h / 2
    rect = patches.Rectangle(
        (x, y), w, h,
        linewidth=3, edgecolor='green', facecolor='none', linestyle='-'
    )
    axes[1].add_patch(rect)
    axes[1].text(
        x, y - 5, f'Best\nIoU: {best_iou:.3f}',
        color='green', fontsize=12, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )
    
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_iou_distribution(iou_scores, save_path=None):
    """
    Plot distribution of IoU scores
    
    Args:
        iou_scores: List or array of IoU scores
        save_path: Optional path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(iou_scores, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('IoU Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('IoU Score Distribution', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot(iou_scores, vert=True)
    axes[1].set_ylabel('IoU Score', fontsize=12)
    axes[1].set_title('IoU Score Box Plot', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Add statistics
    mean_iou = np.mean(iou_scores)
    std_iou = np.std(iou_scores)
    max_iou = np.max(iou_scores)
    min_iou = np.min(iou_scores)
    
    stats_text = f'Mean: {mean_iou:.3f}\nStd: {std_iou:.3f}\nMax: {max_iou:.3f}\nMin: {min_iou:.3f}'
    axes[1].text(1.1, 0.5, stats_text, transform=axes[1].transAxes,
                 fontsize=10, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


