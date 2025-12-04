"""
Bounding box utilities
"""

import numpy as np
from typing import Tuple, List


class BoundingBox:
    """
    Bounding box representation and utilities
    """
    
    def __init__(self, x, y, w, h, format='xywh'):
        """
        Args:
            x, y, w, h: Bounding box parameters
            format: 'xywh' (x, y, width, height) or 'xyxy' (x1, y1, x2, y2)
        """
        if format == 'xyxy':
            self.x1, self.y1, self.x2, self.y2 = x, y, w, h
            self.x = self.x1
            self.y = self.y1
            self.w = self.x2 - self.x1
            self.h = self.y2 - self.y1
        else:
            self.x, self.y, self.w, self.h = x, y, w, h
            self.x1 = self.x
            self.y1 = self.y
            self.x2 = self.x + self.w
            self.y2 = self.y + self.h
    
    def to_xywh(self):
        """Convert to (x, y, w, h) format"""
        return [self.x, self.y, self.w, self.h]
    
    def to_xyxy(self):
        """Convert to (x1, y1, x2, y2) format"""
        return [self.x1, self.y1, self.x2, self.y2]
    
    def to_cxcywh(self):
        """Convert to (center_x, center_y, width, height) format"""
        cx = self.x + self.w / 2
        cy = self.y + self.h / 2
        return [cx, cy, self.w, self.h]
    
    @classmethod
    def from_cxcywh(cls, cx, cy, w, h):
        """Create from (center_x, center_y, width, height) format"""
        x = cx - w / 2
        y = cy - h / 2
        return cls(x, y, w, h)
    
    def area(self):
        """Compute area"""
        return self.w * self.h
    
    def iou(self, other):
        """Compute IoU with another bounding box"""
        x1 = max(self.x1, other.x1)
        y1 = max(self.y1, other.y1)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = self.area() + other.area() - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def clip(self, img_width, img_height):
        """Clip bbox to image boundaries"""
        self.x1 = max(0, min(self.x1, img_width))
        self.y1 = max(0, min(self.y1, img_height))
        self.x2 = max(0, min(self.x2, img_width))
        self.y2 = max(0, min(self.y2, img_height))
        self.x = self.x1
        self.y = self.y1
        self.w = self.x2 - self.x1
        self.h = self.y2 - self.y1
        return self

