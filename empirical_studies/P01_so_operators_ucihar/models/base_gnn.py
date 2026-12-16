import torch
from torch_geometric.nn import global_mean_pool


class BaseGNN(torch.nn.Module):
    def pool(self, x, batch):
        return global_mean_pool(x, batch)
