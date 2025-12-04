"""
Training loop for PrDiMP50
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from prdimp.training.loss import PrDiMPLoss
from prdimp.training.optimizer import build_optimizer
from prdimp.training.lr_scheduler import build_scheduler
from prdimp.utils.logging import get_logger
from prdimp.utils.checkpoint import save_checkpoint, load_checkpoint


class Trainer:
    """
    Trainer for PrDiMP50 model
    """
    
    def __init__(self, model, train_loader, val_loader, config):
        """
        Args:
            model: PrDiMP50 model
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Loss function
        self.criterion = PrDiMPLoss(
            cls_weight=config.get('cls_weight', 1.0),
            reg_weight=config.get('reg_weight', 1.0)
        )
        
        # Optimizer
        self.optimizer = build_optimizer(model, config.get('optimizer', {}))
        
        # Scheduler
        self.scheduler = build_scheduler(self.optimizer, config.get('scheduler', {}))
        
        # Device
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device)
        
        # Logging
        self.logger = get_logger(config.get('log_dir', 'experiments'))
        self.start_epoch = 0
        
        # Resume from checkpoint if specified
        if config.get('resume'):
            self._load_checkpoint(config['resume'])
    
    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint"""
        checkpoint = load_checkpoint(checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch']
        self.logger.info(f"Resumed from epoch {self.start_epoch}")
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        cls_loss_sum = 0.0
        reg_loss_sum = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            search_images = batch['search_image'].to(self.device)
            target_images = batch['target_image'].to(self.device)
            cls_labels = batch['cls_label'].to(self.device)
            bbox_targets = batch['bbox_target'].to(self.device)
            masks = batch.get('mask', None)
            if masks is not None:
                masks = masks.to(self.device)
            
            # Forward pass
            predictions = self.model(search_images, target_images)
            
            # Prepare targets
            targets = {
                'classification_labels': cls_labels,
                'bbox_targets': bbox_targets,
                'mask': masks
            }
            
            # Compute loss
            losses = self.criterion(predictions, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            losses['total_loss'].backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += losses['total_loss'].item()
            cls_loss_sum += losses['classification_loss'].item()
            reg_loss_sum += losses['regression_loss'].item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': losses['total_loss'].item(),
                'cls': losses['classification_loss'].item(),
                'reg': losses['regression_loss'].item()
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_cls_loss = cls_loss_sum / len(self.train_loader)
        avg_reg_loss = reg_loss_sum / len(self.train_loader)
        
        return {
            'total_loss': avg_loss,
            'classification_loss': avg_cls_loss,
            'regression_loss': avg_reg_loss
        }
    
    def validate(self):
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                search_images = batch['search_image'].to(self.device)
                target_images = batch['target_image'].to(self.device)
                cls_labels = batch['cls_label'].to(self.device)
                bbox_targets = batch['bbox_target'].to(self.device)
                masks = batch.get('mask', None)
                if masks is not None:
                    masks = masks.to(self.device)
                
                predictions = self.model(search_images, target_images)
                
                targets = {
                    'classification_labels': cls_labels,
                    'bbox_targets': bbox_targets,
                    'mask': masks
                }
                
                losses = self.criterion(predictions, targets)
                total_loss += losses['total_loss'].item()
        
        avg_loss = total_loss / len(self.val_loader)
        return {'val_loss': avg_loss}
    
    def train(self, num_epochs):
        """Main training loop"""
        best_val_loss = float('inf')
        
        for epoch in range(self.start_epoch, num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            if self.val_loader is not None:
                val_metrics = self.validate()
                val_loss = val_metrics['val_loss']
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        {
                            'epoch': epoch + 1,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'val_loss': val_loss,
                        },
                        os.path.join(self.config.get('checkpoint_dir', 'checkpoints'), 'best.pth')
                    )
            
            # Update learning rate
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics['val_loss'])
            else:
                self.scheduler.step()
            
            # Log metrics
            self.logger.info(
                f"Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {train_metrics['total_loss']:.4f} "
                f"(Cls: {train_metrics['classification_loss']:.4f}, "
                f"Reg: {train_metrics['regression_loss']:.4f})"
            )
            if self.val_loader is not None:
                self.logger.info(f"Val Loss: {val_metrics['val_loss']:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('save_freq', 10) == 0:
                save_checkpoint(
                    {
                        'epoch': epoch + 1,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                    },
                    os.path.join(
                        self.config.get('checkpoint_dir', 'checkpoints'),
                        f'checkpoint_epoch_{epoch + 1}.pth'
                    )
                )

