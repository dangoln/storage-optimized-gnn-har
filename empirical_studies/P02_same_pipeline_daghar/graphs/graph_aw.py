import torch
from .graph_baseline import GraphBaseline


class GraphAW(GraphBaseline):
    """
    Adaptive Windowing - reduces timesteps based on activity variance.
    
    Strategy: Keep only timesteps (nodes) with high variance across sensor readings.
    This reduces the temporal resolution while preserving informative moments.
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: dict with 'aw_variance_threshold' parameter
        """
        super().__init__(config)
        self.variance_threshold = self.config.get("aw_variance_threshold", 0.1)
    
    def _apply_structure(self, data):
        """
        Keep only high-variance timesteps.
        
        Args:
            data: PyG Data object with x [num_nodes, num_features]
            
        Returns:
            Modified data with reduced nodes
        """
        x = data.x  # [num_nodes, num_features]
        
        # Compute variance per node (timestep) across all features
        variance = x.var(dim=1)  # [num_nodes]
        
        # Create mask for nodes to keep
        mask = variance > self.variance_threshold
        keep_indices = torch.where(mask)[0]
        
        # Safety check: keep at least one node
        if len(keep_indices) == 0:
            # If no nodes pass threshold, keep the node with highest variance
            keep_indices = torch.tensor([variance.argmax().item()], dtype=torch.long)
            mask[keep_indices[0]] = True
        
        # Filter nodes
        data.x = x[keep_indices]
        
        # Filter edges: keep only edges where both endpoints are kept
        edge_index = data.edge_index
        keep_edge_mask = mask[edge_index[0]] & mask[edge_index[1]]
        filtered_edges = edge_index[:, keep_edge_mask]
        
        # Reindex nodes to be contiguous (0, 1, 2, ...)
        node_mapping = torch.full((x.shape[0],), -1, dtype=torch.long)
        node_mapping[keep_indices] = torch.arange(len(keep_indices))
        data.edge_index = node_mapping[filtered_edges]
        
        return data
