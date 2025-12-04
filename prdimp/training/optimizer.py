"""
Optimizer configuration for training
"""

import torch.optim as optim
from torch.optim import Adam, SGD, AdamW


def build_optimizer(model, config):
    """
    Build optimizer based on configuration
    
    Args:
        model: PyTorch model
        config: Configuration dictionary with optimizer settings
    
    Returns:
        Optimizer instance
    """
    optimizer_type = config.get('type', 'adam').lower()
    lr = config.get('lr', 1e-4)
    weight_decay = config.get('weight_decay', 1e-4)
    momentum = config.get('momentum', 0.9)
    
    # Separate parameters for backbone and heads
    backbone_params = []
    head_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    
    # Different learning rates for backbone and heads
    backbone_lr = config.get('backbone_lr', lr * 0.1)  # Lower LR for pretrained backbone
    
    param_groups = [
        {'params': backbone_params, 'lr': backbone_lr, 'weight_decay': weight_decay},
        {'params': head_params, 'lr': lr, 'weight_decay': weight_decay}
    ]
    
    if optimizer_type == 'adam':
        optimizer = Adam(param_groups, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'adamw':
        optimizer = AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'sgd':
        optimizer = SGD(param_groups, lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    return optimizer

