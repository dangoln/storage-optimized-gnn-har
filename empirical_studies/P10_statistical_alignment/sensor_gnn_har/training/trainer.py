"""
Training loop with multi-source domain alignment.
Handles CORAL+MMD loss computation, alignment warmup schedule,
early stopping, and metrics tracking.
"""
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Optional, Tuple
from torch.utils.data import DataLoader

from ..models.classifier import SensorGNNClassifier
from ..models.losses import MultiSourceAlignmentLoss
from ..config import TrainingConfig, AlignmentConfig


class Trainer:
    """
    Training manager for SensorGNN models with domain alignment.
    """

    def __init__(self, model: SensorGNNClassifier,
                 training_config: TrainingConfig,
                 alignment_config: AlignmentConfig,
                 device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.training_config = training_config
        self.alignment_config = alignment_config

        # Loss functions
        self.ce_loss = nn.CrossEntropyLoss()

        if alignment_config.method == 'coral_mmd':
            self.alignment_loss = MultiSourceAlignmentLoss(
                coral_weight=alignment_config.coral_weight,
                mmd_weight=alignment_config.mmd_weight,
                mmd_kernel=alignment_config.mmd_kernel,
                mmd_bandwidth=alignment_config.mmd_bandwidth,
                use_source_weighting=alignment_config.use_source_weighting,
                weighting_temperature=alignment_config.weighting_temperature,
            )
        else:
            self.alignment_loss = None

        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=training_config.lr,
            weight_decay=training_config.weight_decay,
        )

        # Scheduler
        if training_config.scheduler == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=training_config.scheduler_T_max)
        elif training_config.scheduler == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=30, gamma=0.5)
        else:
            self.scheduler = None

        # Tracking
        self.history = {
            'train_loss': [], 'train_acc': [], 'val_acc': [],
            'alignment_loss': [], 'ce_loss': [], 'lr': [],
        }
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.patience_counter = 0

    def _get_alignment_weight(self, epoch: int) -> float:
        """
        Warmup schedule for alignment loss.
        Ramps linearly from 0 to 1 over warmup_epochs.
        """
        warmup = self.alignment_config.alignment_warmup_epochs
        if warmup <= 0:
            return 1.0
        return min(1.0, epoch / warmup)

    def train_epoch(self, train_loader: DataLoader, epoch: int,
                    so_technique: str = 'none', so_kwargs: dict = None) -> Dict:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_align = 0.0
        correct = 0
        total = 0

        alignment_weight = self._get_alignment_weight(epoch)

        for batch in train_loader:
            x, y, domains = batch
            x = x.to(self.device)
            y = y.to(self.device)
            domains = domains.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            logits, graph_embeddings = self.model(
                x, domains, so_technique, so_kwargs)

            # Classification loss
            ce = self.ce_loss(logits, y)

            # Alignment loss
            if self.alignment_loss is not None and alignment_weight > 0:
                align_loss, align_info = self.alignment_loss(
                    graph_embeddings, domains)
                loss = ce + alignment_weight * align_loss
                total_align += align_loss.item()
            else:
                loss = ce
                align_info = {}

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)

            self.optimizer.step()

            total_loss += loss.item()
            total_ce += ce.item()
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        n_batches = len(train_loader)
        metrics = {
            'loss': total_loss / n_batches,
            'ce_loss': total_ce / n_batches,
            'alignment_loss': total_align / n_batches,
            'accuracy': correct / total if total > 0 else 0,
            'alignment_weight': alignment_weight,
        }

        return metrics

    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader,
                 so_technique: str = 'none', so_kwargs: dict = None) -> Dict:
        """Evaluate on test set."""
        self.model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for batch in test_loader:
            x, y, domains = batch
            x = x.to(self.device)
            y = y.to(self.device)

            logits, _ = self.model(x, None, so_technique, so_kwargs)
            preds = logits.argmax(dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

        accuracy = correct / total if total > 0 else 0

        # F1 macro
        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

        return {
            'accuracy': accuracy,
            'f1_macro': f1,
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels),
            'num_samples': total,
        }

    def train(self, train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None,
              so_technique: str = 'none',
              so_kwargs: dict = None,
              verbose: bool = True) -> Dict:
        """
        Full training loop with early stopping.

        If val_loader is None, uses training loss for early stopping.
        In LODO, we typically don't have a validation set from the target domain,
        so we split a small portion of source data as validation.
        """
        start_time = time.time()
        config = self.training_config

        for epoch in range(config.max_epochs):
            # Train
            train_metrics = self.train_epoch(
                train_loader, epoch, so_technique, so_kwargs)

            # Validate
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader, so_technique, so_kwargs)
                val_acc = val_metrics['accuracy']
            else:
                val_acc = train_metrics['accuracy']

            # Track history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_acc)
            self.history['alignment_loss'].append(train_metrics['alignment_loss'])
            self.history['ce_loss'].append(train_metrics['ce_loss'])
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)

            # Early stopping
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = {k: v.cpu().clone()
                                          for k, v in self.model.state_dict().items()}
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # Scheduler step
            if self.scheduler is not None:
                self.scheduler.step()

            if verbose and (epoch % 10 == 0 or epoch == config.max_epochs - 1):
                print(f"  Epoch {epoch:3d} | loss={train_metrics['loss']:.4f} "
                      f"ce={train_metrics['ce_loss']:.4f} "
                      f"align={train_metrics['alignment_loss']:.4f} "
                      f"train_acc={train_metrics['accuracy']:.4f} "
                      f"val_acc={val_acc:.4f} "
                      f"lr={current_lr:.6f}")

            if self.patience_counter >= config.patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch}")
                break

        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        training_time = time.time() - start_time
        epochs_trained = epoch + 1

        return {
            'training_time_seconds': training_time,
            'epochs_trained': epochs_trained,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
        }
