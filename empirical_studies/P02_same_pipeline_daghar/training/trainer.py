import copy
import torch


class Trainer:
    """
    Handles model training with validation tracking, early stopping,
    and best-checkpoint saving.

    Features:
    - Tracks validation accuracy every epoch
    - Saves an in-memory copy of the best model weights (best val acc)
    - Early stopping: halts training when val acc has not improved for
      `patience` epochs, preventing wasted compute and overfitting
    - Optional gradient clipping (max_grad_norm)
    - Optional LR scheduler step after each epoch
    """

    def __init__(self, model, optimizer, device,
                 max_grad_norm: float = None,
                 scheduler=None,
                 patience: int = 10):
        """
        Args:
            model:         GNN model (GCN or GAT)
            optimizer:     torch optimizer
            device:        torch.device
            max_grad_norm: if set, clips gradient norm to this value
            scheduler:     optional LR scheduler (stepped once per epoch)
            patience:      epochs without val improvement before stopping
        """
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.criterion = torch.nn.CrossEntropyLoss()
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.patience = patience

        # Checkpointing state
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.best_weights = None      # deep copy of best model state_dict
        self.epochs_no_improve = 0
        self.stopped_early = False

    def train_epoch(self, train_loader):
        """
        Train for one epoch.

        Args:
            train_loader: PyTorch Geometric DataLoader

        Returns:
            dict with 'loss' and 'accuracy'
        """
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
            "accuracy": total_correct / total_samples
        }

    def validate(self, val_loader):
        """
        Validate model on validation set.

        Args:
            val_loader: PyTorch Geometric DataLoader

        Returns:
            dict with 'loss' and 'accuracy'
        """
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
            "accuracy": total_correct / total_samples
        }

    def update_checkpoint(self, val_acc: float, epoch: int) -> bool:
        """
        Check if val_acc is a new best. If so, save a checkpoint.
        Update the early-stopping counter.

        Args:
            val_acc: validation accuracy for the current epoch
            epoch:   current epoch number (1-indexed)

        Returns:
            True if this epoch is a new best, False otherwise
        """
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
        """
        Load the best saved weights back into the model.
        Call this after the training loop, before evaluation.
        """
        if self.best_weights is not None:
            self.model.load_state_dict(self.best_weights)
