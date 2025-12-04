"""
Checkpoint utilities
"""

import torch
import os
from typing import Dict, Any


def save_checkpoint(state: Dict[str, Any], filepath: str):
    """
    Save checkpoint
    
    Args:
        state: State dictionary to save
        filepath: Path to save checkpoint
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)


def load_checkpoint(filepath: str) -> Dict[str, Any]:
    """
    Load checkpoint
    
    Args:
        filepath: Path to checkpoint file
    
    Returns:
        State dictionary
    """
    return torch.load(filepath, map_location='cpu')

