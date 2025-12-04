"""
Data augmentation transforms for tracking
"""

import numpy as np
import cv2
from typing import Tuple


class Compose:
    """Compose multiple transforms"""
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, image, bbox=None):
        for t in self.transforms:
            image, bbox = t(image, bbox)
        return image, bbox


class RandomHorizontalFlip:
    """Random horizontal flip"""
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, image, bbox=None):
        if np.random.rand() < self.p:
            image = cv2.flip(image, 1)
            if bbox is not None:
                H, W = image.shape[:2]
                x, y, w, h = bbox
                x = W - x - w
                bbox = [x, y, w, h]
        return image, bbox


class RandomColorJitter:
    """Random color jittering"""
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
    
    def __call__(self, image, bbox=None):
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        
        # Brightness
        if self.brightness > 0:
            alpha = 1.0 + np.random.uniform(-self.brightness, self.brightness)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * alpha, 0, 255)
        
        # Saturation
        if self.saturation > 0:
            alpha = 1.0 + np.random.uniform(-self.saturation, self.saturation)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * alpha, 0, 255)
        
        # Hue
        if self.hue > 0:
            delta = np.random.uniform(-self.hue * 180, self.hue * 180)
            hsv[:, :, 0] = (hsv[:, :, 0] + delta) % 180
        
        # Convert back to BGR
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        return image, bbox


class ToTensor:
    """Convert numpy array to tensor"""
    def __call__(self, image, bbox=None):
        # Convert BGR to RGB and normalize
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = np.transpose(image_rgb, (2, 0, 1)).astype(np.float32) / 255.0
        
        # Normalize with ImageNet stats
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        
        return image_tensor, bbox


def get_train_transforms():
    """Get training transforms"""
    return Compose([
        RandomHorizontalFlip(p=0.5),
        RandomColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ToTensor()
    ])


def get_test_transforms():
    """Get test transforms (no augmentation)"""
    return Compose([
        ToTensor()
    ])

