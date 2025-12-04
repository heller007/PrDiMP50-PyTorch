"""
Learning rate scheduler configuration
"""

import torch.optim.lr_scheduler as lr_scheduler


def build_scheduler(optimizer, config):
    """
    Build learning rate scheduler based on configuration
    
    Args:
        optimizer: Optimizer instance
        config: Configuration dictionary with scheduler settings
    
    Returns:
        Scheduler instance
    """
    scheduler_type = config.get('type', 'step').lower()
    
    if scheduler_type == 'step':
        step_size = config.get('step_size', 30)
        gamma = config.get('gamma', 0.1)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif scheduler_type == 'multistep':
        milestones = config.get('milestones', [30, 60, 90])
        gamma = config.get('gamma', 0.1)
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
    
    elif scheduler_type == 'cosine':
        T_max = config.get('T_max', 50)
        eta_min = config.get('eta_min', 0)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    
    elif scheduler_type == 'exponential':
        gamma = config.get('gamma', 0.95)
        scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    
    elif scheduler_type == 'plateau':
        mode = config.get('mode', 'min')
        factor = config.get('factor', 0.1)
        patience = config.get('patience', 10)
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    return scheduler

