"""
Trainer for Sensor-Graph models.
Supports standard training and DANN (Phase 2).
"""

import copy
import torch


class Trainer:
    """
    Handles model training with early stopping and best-checkpoint saving.
    """

    def __init__(self, model, optimizer, device,
                 max_grad_norm=1.0, scheduler=None, patience=20):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.criterion = torch.nn.CrossEntropyLoss()
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.patience = patience

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.best_weights = None
        self.epochs_no_improve = 0
        self.stopped_early = False

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0

        for batch in train_loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(batch)
            loss = self.criterion(out, batch.y)
            loss.backward()

            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )

            self.optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            pred = out.argmax(dim=1)
            total_correct += (pred == batch.y).sum().item()
            total_samples += batch.num_graphs

        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples,
        }

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(self.device)
                out = self.model(batch)
                loss = self.criterion(out, batch.y)

                total_loss += loss.item() * batch.num_graphs
                pred = out.argmax(dim=1)
                total_correct += (pred == batch.y).sum().item()
                total_samples += batch.num_graphs

        return {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples,
        }

    def update_checkpoint(self, val_acc, epoch):
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_epoch = epoch
            self.best_weights = copy.deepcopy(self.model.state_dict())
            self.epochs_no_improve = 0
            return True
        else:
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience:
                self.stopped_early = True
            return False

    def restore_best(self):
        if self.best_weights is not None:
            self.model.load_state_dict(self.best_weights)
