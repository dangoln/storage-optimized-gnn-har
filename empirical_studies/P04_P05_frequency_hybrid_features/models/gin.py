import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, BatchNorm, global_add_pool
from .base_gnn import BaseGNN


class GINModel(BaseGNN):
    """
    Graph Isomorphism Network (GIN) for HAR classification.

    GIN is provably the most expressive message-passing GNN under the
    Weisfeiler-Leman framework.  Its sum-aggregation with a learned
    epsilon parameter may capture discriminative patterns (e.g. subtle
    differences between stair-up and stair-down) that mean-aggregation
    architectures like GCN smooth over.

    Each GINConv layer wraps a 2-layer MLP.  We use global *add* pooling
    (matching GIN theory) rather than mean pooling.

    Architecture: 3 GINConv layers + batch norm + dropout + global add pool + FC
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.dropout = dropout

        # GINConv layer 1
        mlp1 = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.conv1 = GINConv(mlp1, train_eps=True)
        self.bn1 = BatchNorm(hidden_channels)

        # GINConv layer 2
        mlp2 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.conv2 = GINConv(mlp2, train_eps=True)
        self.bn2 = BatchNorm(hidden_channels)

        # GINConv layer 3
        mlp3 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.conv3 = GINConv(mlp3, train_eps=True)
        self.bn3 = BatchNorm(hidden_channels)

        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        # GIN theory prescribes sum (add) pooling, not mean
        x = global_add_pool(x, batch)
        return self.fc(x)
