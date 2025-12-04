"""
ResNet-50 Backbone for feature extraction
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50Backbone(nn.Module):
    """
    ResNet-50 backbone for feature extraction.
    Extracts features from multiple layers for multi-scale tracking.
    """
    
    def __init__(self, pretrained=True, frozen_layers=None):
        """
        Args:
            pretrained: Whether to use pretrained weights
            frozen_layers: List of layer indices to freeze (e.g., [0, 1, 2])
        """
        super(ResNet50Backbone, self).__init__()
        
        # Load pretrained ResNet-50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Extract layers for multi-scale features
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # stride 4
        self.layer2 = resnet.layer2  # stride 8
        self.layer3 = resnet.layer3  # stride 16
        self.layer4 = resnet.layer4  # stride 32
        
        # Freeze specified layers
        if frozen_layers is not None:
            self._freeze_layers(frozen_layers)
    
    def _freeze_layers(self, layer_indices):
        """Freeze specified layers"""
        layers = [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]
        for idx in layer_indices:
            if 0 <= idx < len(layers):
                for param in layers[idx].parameters():
                    param.requires_grad = False
    
    def forward(self, x):
        """
        Forward pass through ResNet-50
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            Dictionary of features at different scales:
            - 'layer2': Features at stride 8 (for tracking)
            - 'layer3': Features at stride 16 (for tracking)
            - 'layer4': Features at stride 32 (optional)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)  # stride 8
        feat_l2 = x
        
        x = self.layer3(x)  # stride 16
        feat_l3 = x
        
        x = self.layer4(x)  # stride 32
        feat_l4 = x
        
        return {
            'layer2': feat_l2,  # Primary features for tracking
            'layer3': feat_l3,  # Secondary features
            'layer4': feat_l4   # Optional deeper features
        }
    
    def get_feature_dim(self, layer='layer2'):
        """
        Get the feature dimension for a specific layer
        
        Args:
            layer: Layer name ('layer2', 'layer3', or 'layer4')
        
        Returns:
            Feature dimension
        """
        dims = {
            'layer2': 512,
            'layer3': 1024,
            'layer4': 2048
        }
        return dims.get(layer, 512)

