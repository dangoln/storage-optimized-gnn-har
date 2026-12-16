import torch
from .graph_baseline import GraphBaseline


class GraphRED(GraphBaseline):
    """
    Sparsified graph using random edge dropping.
    """

    def __init__(self, config):
        super().__init__(config)
        self.drop_ratio = config.get("red_drop_ratio", 0.2)

    def _apply_structure(self, data):
        edge_index = data.edge_index

        num_edges = edge_index.shape[1]
        keep_edges = int(num_edges * (1 - self.drop_ratio))

        perm = torch.randperm(num_edges)[:keep_edges]
        data.edge_index = edge_index[:, perm]

        return data
