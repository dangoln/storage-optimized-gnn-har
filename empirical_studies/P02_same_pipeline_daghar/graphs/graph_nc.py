import torch
from .graph_baseline import GraphBaseline


class GraphNC(GraphBaseline):
    """
    Node Coarsening (NC) - Reduces nodes by merging similar/adjacent nodes.
    
    Strategy: Group consecutive timesteps and merge them through averaging.
    This reduces temporal resolution while preserving overall patterns.
    
    For DAGHAR-standardized UCIHAR temporal graphs:
    - Original: 60 nodes (timesteps)
    - After NC: ~30 nodes (if nc_ratio=0.5)
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: dict with 'nc_ratio' parameter (target ratio of nodes to keep)
        """
        super().__init__(config)
        self.coarsen_ratio = self.config.get("nc_ratio", 0.5)
    
    def _apply_structure(self, data):
        """
        Coarsen graph by merging consecutive nodes.
        
        Args:
            data: PyG Data object with x [num_nodes, num_features]
            
        Returns:
            Modified data with reduced nodes
        """
        x = data.x  # [num_nodes, num_features]
        edge_index = data.edge_index
        num_nodes = x.shape[0]
        
        # Determine target number of nodes
        target_nodes = max(1, int(num_nodes * self.coarsen_ratio))
        
        # Calculate coarsening factor (how many nodes to merge)
        k = max(1, num_nodes // target_nodes)
        
        # Group nodes and average their features
        new_nodes = []
        node_mapping = torch.full((num_nodes,), -1, dtype=torch.long)
        
        new_node_id = 0
        for i in range(0, num_nodes, k):
            # Get group of nodes to merge
            group_end = min(i + k, num_nodes)
            group = x[i:group_end]
            
            # Average features in the group
            merged_node = group.mean(dim=0)
            new_nodes.append(merged_node)
            
            # Map old node IDs to new node ID
            for j in range(i, group_end):
                node_mapping[j] = new_node_id
            
            new_node_id += 1
        
        # Update node features
        data.x = torch.stack(new_nodes)
        
        # Remap edges to new node IDs
        src_nodes = edge_index[0]
        dst_nodes = edge_index[1]
        
        new_src = node_mapping[src_nodes]
        new_dst = node_mapping[dst_nodes]
        
        # Filter out self-loops and invalid edges
        valid_mask = (new_src >= 0) & (new_dst >= 0) & (new_src != new_dst)
        new_edge_index = torch.stack([new_src[valid_mask], new_dst[valid_mask]])
        
        # Remove duplicate edges
        new_edge_index = self._remove_duplicate_edges(new_edge_index)
        
        data.edge_index = new_edge_index
        
        return data
    
    def _remove_duplicate_edges(self, edge_index):
        """
        Remove duplicate edges from edge_index.
        
        Args:
            edge_index: tensor of shape [2, num_edges]
            
        Returns:
            edge_index without duplicates
        """
        if edge_index.shape[1] == 0:
            return edge_index
        
        # Convert edges to unique identifiers
        num_nodes = edge_index.max().item() + 1
        edge_ids = edge_index[0] * num_nodes + edge_index[1]
        
        # Get unique edges
        unique_edge_ids, inverse_indices = torch.unique(edge_ids, return_inverse=True)
        
        # Reconstruct edge_index from unique IDs
        unique_edges = torch.stack([
            unique_edge_ids // num_nodes,
            unique_edge_ids % num_nodes
        ])
        
        return unique_edges
