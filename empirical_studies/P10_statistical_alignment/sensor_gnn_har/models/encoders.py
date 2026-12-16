"""
CNN encoder for per-node (per-channel) feature extraction.
Supports Domain-Specific Batch Normalization (DSBN).
"""
import torch
import torch.nn as nn
from typing import List, Optional


class DomainSpecificBatchNorm1d(nn.Module):
    """
    Domain-Specific Batch Normalization.

    Maintains separate BN statistics (running_mean, running_var, weight, bias)
    for each source domain. During training, uses the domain label to select
    the appropriate BN. During evaluation (test on unseen target domain),
    uses the averaged statistics across all source domains.
    """

    def __init__(self, num_features: int, num_domains: int, momentum: float = 0.1,
                 eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.num_domains = num_domains

        # Create per-domain BN layers
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(num_features, momentum=momentum, eps=eps)
            for _ in range(num_domains)
        ])

        # Shared BN for test time (will use averaged stats)
        self.shared_bn = nn.BatchNorm1d(num_features, momentum=momentum, eps=eps)

    def forward(self, x: torch.Tensor, domain_labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, C) or (B, C, L)
            domain_labels: (B,) integer domain IDs. None during eval.
        """
        if self.training and domain_labels is not None:
            # Process each domain separately through its own BN
            output = torch.zeros_like(x)
            for d in range(self.num_domains):
                mask = (domain_labels == d)
                if mask.sum() > 1:  # BN needs at least 2 samples
                    output[mask] = self.bns[d](x[mask])
                elif mask.sum() == 1:
                    # Single sample: use running stats (eval mode temporarily)
                    self.bns[d].eval()
                    output[mask] = self.bns[d](x[mask])
                    self.bns[d].train()
            return output
        else:
            # Test time: use averaged statistics
            self._update_shared_stats()
            return self.shared_bn(x)

    def _update_shared_stats(self):
        """Average running stats across all domain-specific BNs."""
        with torch.no_grad():
            mean_sum = torch.zeros_like(self.shared_bn.running_mean)
            var_sum = torch.zeros_like(self.shared_bn.running_var)
            weight_sum = torch.zeros_like(self.shared_bn.weight)
            bias_sum = torch.zeros_like(self.shared_bn.bias)

            count = 0
            for bn in self.bns:
                if bn.running_mean is not None:
                    mean_sum += bn.running_mean
                    var_sum += bn.running_var
                    weight_sum += bn.weight
                    bias_sum += bn.bias
                    count += 1

            if count > 0:
                self.shared_bn.running_mean.copy_(mean_sum / count)
                self.shared_bn.running_var.copy_(var_sum / count)
                self.shared_bn.weight.copy_(weight_sum / count)
                self.shared_bn.bias.copy_(bias_sum / count)


class CNNEncoder(nn.Module):
    """
    1D CNN encoder that processes each sensor channel independently.
    Converts raw time-series (or projected features) into per-node embeddings.

    Input:  (B, 6, feat_dim) — 6 nodes, each with feat_dim features
    Output: (B, 6, embedding_dim) — 6 node embeddings
    """

    def __init__(self, input_dim: int, channels: List[int] = [32, 64],
                 kernel_size: int = 5, embedding_dim: int = 64,
                 dropout: float = 0.3, use_dsbn: bool = True,
                 num_domains: int = 5):
        super().__init__()
        self.use_dsbn = use_dsbn
        self.input_dim = input_dim

        layers = []
        in_ch = 1  # Each node is processed as a 1-channel 1D signal

        for i, out_ch in enumerate(channels):
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size,
                                    padding=kernel_size // 2))
            if use_dsbn:
                layers.append(DomainSpecificBatchNorm1d(out_ch, num_domains))
            else:
                layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_ch = out_ch

        self.conv_layers = nn.ModuleList(layers)
        self.use_dsbn = use_dsbn

        # Adaptive pooling → embedding
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels[-1], embedding_dim)

    def _forward_single_node(self, x: torch.Tensor,
                              domain_labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Process a single node's features through the CNN.
        Args:
            x: (B, 1, feat_dim)
            domain_labels: (B,) domain IDs
        Returns:
            embedding: (B, embedding_dim)
        """
        h = x
        for layer in self.conv_layers:
            if isinstance(layer, DomainSpecificBatchNorm1d):
                # Reshape for BN: (B, C, L) — BN operates on C dimension
                h = layer(h, domain_labels)
            else:
                h = layer(h)

        h = self.pool(h).squeeze(-1)  # (B, channels[-1])
        h = self.fc(h)  # (B, embedding_dim)
        return h

    def forward(self, x: torch.Tensor,
                domain_labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, 6, feat_dim) — node features
            domain_labels: (B,) domain IDs for DSBN

        Returns:
            node_embeddings: (B, 6, embedding_dim)
        """
        B, N, F = x.shape
        embeddings = []

        for node_idx in range(N):
            node_feat = x[:, node_idx, :].unsqueeze(1)  # (B, 1, feat_dim)
            emb = self._forward_single_node(node_feat, domain_labels)  # (B, emb_dim)
            embeddings.append(emb)

        return torch.stack(embeddings, dim=1)  # (B, 6, embedding_dim)
