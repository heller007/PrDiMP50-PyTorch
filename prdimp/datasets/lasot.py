"""
LaSOT dataset loader for evaluation
"""

import os
import numpy as np
import cv2
from torch.utils.data import Dataset
from typing import List, Dict


class LaSOTDataset(Dataset):
    """
    LaSOT dataset for evaluation
    """
    
    def __init__(self, root_dir):
        """
        Args:
            root_dir: Root directory of LaSOT dataset
        """
        self.root_dir = root_dir
        self.sequences = []
        self._load_sequences()
    
    def _load_sequences(self):
        """Load all sequences"""
        # LaSOT structure: root_dir/category/sequence_name/
        categories = [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        
        for category in categories:
            category_dir = os.path.join(self.root_dir, category)
            sequences = [d for d in os.listdir(category_dir) if os.path.isdir(os.path.join(category_dir, d))]
            
            for seq_name in sequences:
                seq_dir = os.path.join(category_dir, seq_name)
                img_dir = os.path.join(seq_dir, 'img')
                gt_file = os.path.join(seq_dir, 'groundtruth.txt')
                
                if not os.path.exists(img_dir) or not os.path.exists(gt_file):
                    continue
                
                # Load groundtruth
                with open(gt_file, 'r') as f:
                    gt_lines = f.readlines()
                
                bboxes = []
                for line in gt_lines:
                    parts = line.strip().split(',')
                    if len(parts) >= 4:
                        bbox = [float(p) for p in parts[:4]]
                        bboxes.append(bbox)
                
                # Load image files
                img_files = sorted([
                    f for f in os.listdir(img_dir)
                    if f.endswith('.jpg') or f.endswith('.png')
                ])
                
                if len(img_files) > 0 and len(bboxes) > 0:
                    self.sequences.append({
                        'name': f"{category}-{seq_name}",
                        'category': category,
                        'image_dir': img_dir,
                        'images': img_files,
                        'groundtruth': bboxes
                    })
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        return seq
    
    def get_sequence(self, idx):
        """Get full sequence data"""
        return self.sequences[idx]

