import torch
from .graph_baseline import GraphBaseline


class GraphGS(GraphBaseline):
    """
    Graph Sparsification (GS) - Reduces edges by keeping only important ones.
    
    Strategy: Keep edges based on feature similarity between connected nodes.
    Removes weak connections while preserving strong relationships.
    
    For DAGHAR-standardized UCIHAR temporal graphs:
    - Original: ~418 edges per graph
    - After GS: ~293 edges (if gs_ratio=0.7)
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: dict with 'gs_ratio' parameter (ratio of edges to keep)
        """
        super().__init__(config)
        self.keep_ratio = self.config.get("gs_ratio", 0.7)
    
    def _apply_structure(self, data):
        """
        Sparsify graph by keeping only important edges.
        
        Args:
            data: PyG Data object with x [num_nodes, num_features] and edge_index
            
        Returns:
            Modified data with reduced edges
        """
        x = data.x
        edge_index = data.edge_index
        
        if edge_index.shape[1] == 0:
            # No edges to sparsify
            return data
        
        # Compute edge importance scores based on feature similarity
        edge_scores = self._compute_edge_scores(x, edge_index)
        
        # Determine how many edges to keep
        num_edges = edge_index.shape[1]
        num_keep = max(1, int(num_edges * self.keep_ratio))
        
        # Keep top edges
        _, top_indices = torch.topk(edge_scores, num_keep)
        
        data.edge_index = edge_index[:, top_indices]
        
        return data
    
    def _compute_edge_scores(self, x, edge_index):
        """
        Compute importance score for each edge based on feature similarity.
        
        Uses cosine similarity between connected nodes:
        - High similarity (close to 1) = important edge
        - Low similarity (close to 0 or negative) = less important edge
        
        Args:
            x: node features [num_nodes, num_features]
            edge_index: edge indices [2, num_edges]
            
        Returns:
            edge_scores: tensor of shape [num_edges]
        """
        src_nodes = edge_index[0]  # source node indices
        dst_nodes = edge_index[1]  # destination node indices
        
        # Get features for source and destination nodes
        src_features = x[src_nodes]  # [num_edges, num_features]
        dst_features = x[dst_nodes]  # [num_edges, num_features]
        
        # Compute cosine similarity for each edge
        # cosine_similarity = (a · b) / (||a|| * ||b||)
        edge_scores = torch.nn.functional.cosine_similarity(
            src_features, 
            dst_features, 
            dim=1
        )
        
        # Shift scores to be positive (cosine similarity ranges from -1 to 1)
        # This ensures all scores are >= 0
        edge_scores = (edge_scores + 1) / 2
        
        return edge_scores
