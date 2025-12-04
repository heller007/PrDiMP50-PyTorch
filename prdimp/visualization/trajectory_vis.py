"""
Trajectory visualization for tracking results
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from typing import List, Tuple, Optional
from collections import deque


def visualize_trajectory(image, trajectory, bboxes, frame_idx=None, 
                        show_bbox=True, show_trajectory=True, 
                        trajectory_length=50, save_path=None):
    """
    Visualize tracking trajectory over an image
    
    Args:
        image: Input image (H, W, 3) BGR or RGB
        trajectory: List of (x, y) center points [(x1, y1), (x2, y2), ...]
        bboxes: List of bboxes [(x, y, w, h), ...] or [(cx, cy, w, h), ...]
        frame_idx: Current frame index
        show_bbox: Whether to show current bounding box
        show_trajectory: Whether to show trajectory path
        trajectory_length: Maximum length of trajectory to show
        save_path: Optional path to save visualization
    """
    if len(image.shape) == 3 and image.shape[2] == 3:
        if image.dtype == np.uint8:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
    else:
        image_rgb = image
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image_rgb)
    
    # Show trajectory path
    if show_trajectory and len(trajectory) > 1:
        # Limit trajectory length
        traj_to_show = trajectory[-trajectory_length:] if len(trajectory) > trajectory_length else trajectory
        
        # Convert to numpy array
        traj_array = np.array(traj_to_show)
        
        # Plot trajectory with color gradient (old to new)
        for i in range(len(traj_array) - 1):
            alpha = (i + 1) / len(traj_array)
            color = plt.cm.viridis(alpha)
            ax.plot(
                [traj_array[i][0], traj_array[i+1][0]],
                [traj_array[i][1], traj_array[i+1][1]],
                color=color, linewidth=2, alpha=0.7
            )
        
        # Mark start point
        if len(traj_array) > 0:
            ax.plot(traj_array[0][0], traj_array[0][1], 'go', 
                   markersize=10, label='Start', markeredgecolor='black', markeredgewidth=2)
        
        # Mark current point
        if len(traj_array) > 0:
            ax.plot(traj_array[-1][0], traj_array[-1][1], 'ro',
                   markersize=12, label='Current', markeredgecolor='black', markeredgewidth=2)
    
    # Show current bounding box
    if show_bbox and len(bboxes) > 0:
        current_bbox = bboxes[-1]
        
        # Handle both (x, y, w, h) and (cx, cy, w, h) formats
        if len(current_bbox) == 4:
            # Assume (cx, cy, w, h) if center is inside bbox
            cx, cy, w, h = current_bbox
            x = cx - w / 2
            y = cy - h / 2
            
            # Check if it's actually (x, y, w, h) format
            if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
                # Try (x, y, w, h) format
                x, y, w, h = current_bbox
            
            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=3, edgecolor='red', facecolor='none', linestyle='-'
            )
            ax.add_patch(rect)
    
    ax.set_title(f'Tracking Trajectory{f" - Frame {frame_idx}" if frame_idx is not None else ""}',
                fontsize=14, fontweight='bold')
    ax.axis('off')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def visualize_tracking_video_summary(images, trajectories, bboxes_list, 
                                     num_frames=10, save_path=None):
    """
    Create a summary visualization showing multiple frames with trajectories
    
    Args:
        images: List of images (H, W, 3)
        trajectories: List of trajectories, each is list of (x, y) points
        bboxes_list: List of bbox lists for each frame
        num_frames: Number of frames to show
        save_path: Optional path to save visualization
    """
    num_frames = min(num_frames, len(images))
    
    # Select evenly spaced frames
    frame_indices = np.linspace(0, len(images) - 1, num_frames, dtype=int)
    
    cols = 5
    rows = (num_frames + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, frame_idx in enumerate(frame_indices):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        image = images[frame_idx]
        if len(image.shape) == 3 and image.shape[2] == 3:
            if image.dtype == np.uint8:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
        else:
            image_rgb = image
        
        ax.imshow(image_rgb)
        
        # Show trajectory up to this frame
        if frame_idx < len(trajectories):
            traj = trajectories[frame_idx]
            if len(traj) > 1:
                traj_array = np.array(traj)
                ax.plot(traj_array[:, 0], traj_array[:, 1], 'b-', linewidth=2, alpha=0.7)
                ax.plot(traj_array[0, 0], traj_array[0, 1], 'go', markersize=8)
                ax.plot(traj_array[-1, 0], traj_array[-1, 1], 'ro', markersize=8)
        
        # Show bbox
        if frame_idx < len(bboxes_list) and len(bboxes_list[frame_idx]) > 0:
            bbox = bboxes_list[frame_idx][-1]
            if len(bbox) == 4:
                cx, cy, w, h = bbox
                x = cx - w / 2
                y = cy - h / 2
                rect = patches.Rectangle(
                    (x, y), w, h,
                    linewidth=2, edgecolor='red', facecolor='none'
                )
                ax.add_patch(rect)
        
        ax.set_title(f'Frame {frame_idx}', fontsize=10)
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_frames, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle('Tracking Trajectory Summary', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_trajectory_statistics(trajectories, save_path=None):
    """
    Plot statistics about tracking trajectories
    
    Args:
        trajectories: List of trajectories, each is list of (x, y) points
        save_path: Optional path to save plot
    """
    # Compute statistics
    speeds = []
    accelerations = []
    path_lengths = []
    
    for traj in trajectories:
        if len(traj) < 2:
            continue
        
        traj_array = np.array(traj)
        
        # Compute speeds (distance between consecutive points)
        diffs = np.diff(traj_array, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        speeds.extend(distances.tolist())
        
        # Compute accelerations (change in speed)
        if len(distances) > 1:
            accels = np.diff(distances)
            accelerations.extend(accels.tolist())
        
        # Total path length
        path_lengths.append(np.sum(distances))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Speed distribution
    if speeds:
        axes[0, 0].hist(speeds, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel('Speed (pixels/frame)', fontsize=12)
        axes[0, 0].set_ylabel('Frequency', fontsize=12)
        axes[0, 0].set_title('Speed Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Acceleration distribution
    if accelerations:
        axes[0, 1].hist(accelerations, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('Acceleration (pixels/frame²)', fontsize=12)
        axes[0, 1].set_ylabel('Frequency', fontsize=12)
        axes[0, 1].set_title('Acceleration Distribution', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Path length distribution
    if path_lengths:
        axes[1, 0].hist(path_lengths, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 0].set_xlabel('Total Path Length (pixels)', fontsize=12)
        axes[1, 0].set_ylabel('Frequency', fontsize=12)
        axes[1, 0].set_title('Path Length Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Trajectory length distribution
    traj_lengths = [len(traj) for traj in trajectories]
    axes[1, 1].hist(traj_lengths, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 1].set_xlabel('Trajectory Length (frames)', fontsize=12)
    axes[1, 1].set_ylabel('Frequency', fontsize=12)
    axes[1, 1].set_title('Trajectory Length Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


