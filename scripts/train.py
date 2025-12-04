"""
Training script for PrDiMP50
"""

import argparse
import torch
from torch.utils.data import DataLoader
from prdimp.models.model_factory import build_model
from prdimp.datasets.got10k import GOT10kDataset
from prdimp.training.trainer import Trainer
from prdimp.utils.config import load_config
from prdimp.utils.misc import set_seed


def main():
    parser = argparse.ArgumentParser(description='Train PrDiMP50')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load config
    config = load_config(args.config)
    
    # Build model
    model = build_model(**config['model'])
    
    # Create datasets
    train_dataset = GOT10kDataset(
        root_dir=config['data']['train']['root_dir'],
        split=config['data']['train']['split']
    )
    
    val_dataset = None
    if 'val' in config['data']:
        val_dataset = GOT10kDataset(
            root_dir=config['data']['val']['root_dir'],
            split=config['data']['val']['split']
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training'].get('num_workers', 4),
        pin_memory=True
    )
    
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=config['training'].get('num_workers', 4),
            pin_memory=True
        )
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, config['training'])
    
    # Train
    trainer.train(config['training']['num_epochs'])


if __name__ == '__main__':
    main()

