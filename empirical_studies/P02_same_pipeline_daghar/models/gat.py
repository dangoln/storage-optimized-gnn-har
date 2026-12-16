import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, BatchNorm
from .base_gnn import BaseGNN


class GATModel(BaseGNN):
    """
    Improved GAT model for HAR classification.

    Key improvements over the original:
    - Dropout on both input features and between layers (reduces overfitting)
    - Batch normalisation after each GAT layer (stabilises training)
    - Residual / skip connection from input -> final layer (eases gradient flow)
    - Multi-head output in second layer before aggregation (richer representations)
    - Deeper architecture: 3 GAT layers instead of 2
    - ELU activations retained (well-suited to attention networks)

    Tuned defaults (v2):
    - heads=2 (was 4): with only 9 input features, 4 heads gave each head a
      ~2-dimensional subspace — too small for meaningful attention patterns.
      2 heads gives each a richer ~4-dimensional subspace.
    - dropout=0.2 (was 0.3): lighter regularisation lets the model converge
      faster in the first 15 epochs instead of fighting the dropout penalty.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        heads: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.dropout = dropout

        # Layer 1: in_channels -> hidden_channels (concat multi-head)
        self.gat1 = GATConv(
            in_channels,
            hidden_channels,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.bn1 = BatchNorm(hidden_channels * heads)

        # Layer 2: hidden*heads -> hidden (still multi-head, concat)
        self.gat2 = GATConv(
            hidden_channels * heads,
            hidden_channels,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.bn2 = BatchNorm(hidden_channels * heads)

        # Layer 3: hidden*heads -> hidden (single head, no concat)
        self.gat3 = GATConv(
            hidden_channels * heads,
            hidden_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )
        self.bn3 = BatchNorm(hidden_channels)

        # Skip connection: project input to match layer-3 output dim
        # Applied after global pooling: (in_channels -> hidden_channels)
        self.skip_proj = nn.Linear(in_channels, hidden_channels, bias=False)

        # Classifier
        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Save raw input for skip connection (pooled later)
        x_in = x  # shape: [N, in_channels]

        # Input dropout
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 1
        x = self.gat1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2
        x = self.gat2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 3
        x = self.gat3(x, edge_index)
        x = self.bn3(x)
        x = F.elu(x)

        # Global pooling
        x = self.pool(x, batch)                   # [B, hidden_channels]

        # Skip connection: pool raw input and project
        x_skip = self.pool(x_in, batch)           # [B, in_channels]
        x_skip = self.skip_proj(x_skip)           # [B, hidden_channels]

        x = x + x_skip                            # residual addition

        return self.fc(x)
