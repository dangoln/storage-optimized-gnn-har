import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .base_gnn import BaseGNN


class GCNModel(BaseGNN):
    def __init__(self, in_channels, hidden_channels, num_classes):
        super().__init__()

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.fc = torch.nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))

        x = self.pool(x, batch)
        return self.fc(x)
