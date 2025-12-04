"""
GOT-10k dataset loader
"""

import os
import numpy as np
import cv2
from torch.utils.data import Dataset
from typing import Dict, List
from prdimp.training.data_pipeline import (
    sample_target_search_pair,
    create_classification_target,
    create_regression_target
)
from prdimp.datasets.transforms import get_train_transforms


class GOT10kDataset(Dataset):
    """
    GOT-10k dataset for training
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Root directory of GOT-10k dataset
            split: 'train' or 'val'
            transform: Optional transforms
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform if transform is not None else get_train_transforms()
        
        # Load video list
        list_file = os.path.join(root_dir, split, 'list.txt')
        if not os.path.exists(list_file):
            raise FileNotFoundError(f"GOT-10k {split} list not found: {list_file}")
        
        with open(list_file, 'r') as f:
            self.video_list = [line.strip() for line in f.readlines()]
        
        # Load all frame pairs
        self.samples = []
        self._load_samples()
    
    def _load_samples(self):
        """Load all training samples"""
        for video_name in self.video_list:
            video_dir = os.path.join(self.root_dir, self.split, video_name)
            groundtruth_file = os.path.join(video_dir, 'groundtruth.txt')
            
            if not os.path.exists(groundtruth_file):
                continue
            
            # Load groundtruth
            with open(groundtruth_file, 'r') as f:
                gt_lines = f.readlines()
            
            # Load images
            img_files = sorted([
                f for f in os.listdir(video_dir)
                if f.endswith('.jpg') or f.endswith('.png')
            ])
            
            if len(img_files) == 0:
                continue
            
            # Parse bboxes
            bboxes = []
            for line in gt_lines:
                parts = line.strip().split(',')
                if len(parts) >= 4:
                    bbox = [float(p) for p in parts[:4]]
                    bboxes.append(bbox)
            
            # Create samples (use first frame as target, others as search)
            if len(bboxes) > 1:
                target_img_path = os.path.join(video_dir, img_files[0])
                target_bbox = bboxes[0]
                
                # Sample pairs
                for i in range(1, min(len(img_files), len(bboxes))):
                    search_img_path = os.path.join(video_dir, img_files[i])
                    search_bbox = bboxes[i]
                    
                    self.samples.append({
                        'target_image': target_img_path,
                        'target_bbox': target_bbox,
                        'search_image': search_img_path,
                        'search_bbox': search_bbox
                    })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load images
        target_img = cv2.imread(sample['target_image'])
        search_img = cv2.imread(sample['search_image'])
        
        if target_img is None or search_img is None:
            # Return a dummy sample if images are missing
            return self.__getitem__((idx + 1) % len(self.samples))
        
        # Sample target and search regions
        target_image, search_image, target_bbox, search_bbox = sample_target_search_pair(
            search_img,
            sample['search_bbox'],
            search_factor=2.0,
            output_sz=256
        )
        
        # Create targets
        cls_target = create_classification_target(search_bbox, 256, stride=8)
        reg_target = create_regression_target(search_bbox, 256, stride=8)
        
        # Apply transforms
        target_image, _ = self.transform(target_image, None)
        search_image, _ = self.transform(search_image, None)
        
        # Convert to tensors
        import torch
        target_image = torch.from_numpy(target_image).float()
        search_image = torch.from_numpy(search_image).float()
        cls_target = torch.from_numpy(cls_target).float().unsqueeze(0)
        reg_target = torch.from_numpy(reg_target).float()
        
        return {
            'target_image': target_image,
            'search_image': search_image,
            'cls_label': cls_target,
            'bbox_target': reg_target
        }

