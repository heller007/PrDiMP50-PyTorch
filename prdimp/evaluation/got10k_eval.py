"""
GOT-10k evaluation
"""

import numpy as np
import cv2
import os
import torch
from tqdm import tqdm
from prdimp.tracking.tracker import PrDiMPTracker
from prdimp.models.prdimp import PrDiMP50
from prdimp.evaluation.metrics import compute_iou


def evaluate_got10k(model_path, dataset_root, device='cuda'):
    """
    Evaluate on GOT-10k test set
    
    Args:
        model_path: Path to model checkpoint
        dataset_root: Root directory of GOT-10k dataset
        device: Device for computation
    
    Returns:
        Dictionary with evaluation results
    """
    # Load model
    model = PrDiMP50()
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create tracker
    tracker = PrDiMPTracker(model, device=device)
    
    # Load test sequences
    test_dir = os.path.join(dataset_root, 'test')
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"GOT-10k test directory not found: {test_dir}")
    
    video_list_file = os.path.join(test_dir, 'list.txt')
    with open(video_list_file, 'r') as f:
        video_list = [line.strip() for line in f.readlines()]
    
    all_results = {}
    
    for video_name in tqdm(video_list, desc="Evaluating GOT-10k"):
        video_dir = os.path.join(test_dir, video_name)
        gt_file = os.path.join(video_dir, 'groundtruth.txt')
        
        if not os.path.exists(gt_file):
            continue
        
        # Load groundtruth
        with open(gt_file, 'r') as f:
            gt_lines = f.readlines()
        
        gt_bboxes = []
        for line in gt_lines:
            parts = line.strip().split(',')
            if len(parts) >= 4:
                bbox = [float(p) for p in parts[:4]]
                gt_bboxes.append(bbox)
        
        # Load images
        img_files = sorted([
            f for f in os.listdir(video_dir)
            if f.endswith('.jpg') or f.endswith('.png')
        ])
        
        # Track sequence
        predicted_bboxes = []
        
        for frame_idx, img_file in enumerate(img_files):
            img_path = os.path.join(video_dir, img_file)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
            
            if frame_idx == 0:
                # Initialize with first frame (provided in GOT-10k)
                initial_bbox = gt_bboxes[0]
                tracker.initialize(image, initial_bbox)
                predicted_bboxes.append(initial_bbox)
            else:
                # Track
                bbox, confidence = tracker.track(image)
                predicted_bboxes.append(bbox)
        
        # Compute average IoU
        ious = []
        for pred, gt in zip(predicted_bboxes, gt_bboxes[:len(predicted_bboxes)]):
            iou = compute_iou(pred, gt)
            ious.append(iou)
        
        avg_iou = np.mean(ious) if ious else 0.0
        
        all_results[video_name] = {
            'average_iou': avg_iou,
            'ious': ious
        }
    
    # Average over all sequences
    overall_avg_iou = np.mean([r['average_iou'] for r in all_results.values()])
    
    return {
        'overall_average_iou': overall_avg_iou,
        'per_sequence': all_results
    }

