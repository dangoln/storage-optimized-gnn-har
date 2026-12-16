"""
Full SensorGNN classifier that assembles all components:
    NodeFeatureExtractor → CNNEncoder (with DSBN) → SensorGraph → GNN → Classifier

Supports all 4 GNN variants and SO techniques applied at the graph level.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

from .encoders import CNNEncoder
from .gnns import GNNBackbone
from ..data.features import NodeFeatureExtractor
from ..data.graph import SensorGraph


class SensorGNNClassifier(nn.Module):
    """
    End-to-end model for sensor-based HAR with GNN message passing.

    Architecture:
        1. NodeFeatureExtractor: raw (B, 6, 60) → normalized+projected (B, 6, proj_dim)
        2. CNNEncoder (with DSBN): (B, 6, proj_dim) → (B, 6, emb_dim)
        3. SensorGraph: provides edge_index and learnable edge_weights
        4. GNNBackbone: (B, 6, emb_dim) → (B, 6, gnn_out_dim) via message passing
        5. Graph readout: mean pool over 6 nodes → (B, gnn_out_dim)
        6. Classifier head: (B, gnn_out_dim) → (B, num_classes)
    """

    def __init__(self, config):
        """
        Args:
            config: ExperimentConfig dataclass
        """
        super().__init__()
        self.config = config

        # 1. Node feature extractor
        self.feature_extractor = NodeFeatureExtractor(
            use_time=config.features.use_time,
            use_freq=config.features.use_freq,
            time_dim=config.features.time_dim,
            freq_dim=config.features.freq_dim,
            projection_dim=config.features.projection_dim,
            normalize=config.features.normalize_per_channel,
        )

        # 2. CNN encoder (per-node)
        self.cnn_encoder = CNNEncoder(
            input_dim=config.features.projection_dim,
            channels=config.encoder.channels,
            kernel_size=config.encoder.kernel_size,
            embedding_dim=config.encoder.embedding_dim,
            dropout=config.encoder.dropout,
            use_dsbn=config.encoder.use_dsbn,
            num_domains=config.encoder.num_domains,
        )

        # 3. Sensor graph with learnable edges
        self.sensor_graph = SensorGraph(
            fixed_edges=config.graph.fixed_edges,
            use_learnable_weights=config.graph.use_learnable_edges,
            init_weight=config.graph.edge_init_weight,
        )

        # 4. GNN backbone
        self.gnn = GNNBackbone(
            variant=config.gnn.variant,
            input_dim=config.encoder.embedding_dim,
            hidden_dim=config.gnn.hidden_dim,
            output_dim=config.gnn.output_dim,
            num_layers=config.gnn.num_layers,
            dropout=config.gnn.dropout,
            gat_heads=config.gnn.gat_heads,
        )

        # 5. Classifier head
        from ..config import NUM_CLASSES
        self.classifier = nn.Sequential(
            nn.Linear(config.gnn.output_dim, config.gnn.output_dim),
            nn.ReLU(),
            nn.Dropout(config.encoder.dropout),
            nn.Linear(config.gnn.output_dim, NUM_CLASSES),
        )

        # Track current SO technique
        self._current_so = 'none'

    def get_graph_embeddings(self, x: torch.Tensor,
                              domain_labels: Optional[torch.Tensor] = None,
                              so_technique: str = 'none',
                              so_kwargs: dict = None) -> torch.Tensor:
        """
        Forward pass up to graph-level embeddings (before classifier).
        Used for computing alignment losses.

        Args:
            x: (B, 6, 60) raw sensor data
            domain_labels: (B,) domain IDs for DSBN
            so_technique: SO technique to apply
            so_kwargs: additional SO params

        Returns:
            graph_embeddings: (B, gnn_out_dim)
        """
        if so_kwargs is None:
            so_kwargs = {}

        # 1. Extract and project node features
        node_features = self.feature_extractor(x)  # (B, 6, proj_dim)

        # 2. CNN encode each node
        node_embeddings = self.cnn_encoder(node_features, domain_labels)  # (B, 6, emb_dim)

        # 3. Get graph structure (with optional SO)
        if so_technique != 'none':
            so_kwargs_full = dict(so_kwargs)
            if so_technique == 'AW':
                so_kwargs_full['node_features'] = node_features
            edge_index, edge_weights = self.sensor_graph.apply_so_technique(
                so_technique, **so_kwargs_full)

            # For NC, we need to coarsen node embeddings too
            if so_technique == 'NC':
                node_embeddings = self._coarsen_nodes(node_embeddings)
        else:
            edge_index = self.sensor_graph.get_edge_index()
            edge_weights = self.sensor_graph.get_edge_weights()

        # 4. GNN message passing
        gnn_out = self.gnn(node_embeddings, edge_index, edge_weights)  # (B, N, gnn_out_dim)

        # 5. Graph readout: mean pooling over nodes
        graph_embedding = gnn_out.mean(dim=1)  # (B, gnn_out_dim)

        return graph_embedding

    def forward(self, x: torch.Tensor,
                domain_labels: Optional[torch.Tensor] = None,
                so_technique: str = 'none',
                so_kwargs: dict = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Args:
            x: (B, 6, 60) raw sensor data
            domain_labels: (B,) domain IDs
            so_technique: SO technique name
            so_kwargs: SO parameters

        Returns:
            logits: (B, num_classes) classification logits
            graph_embedding: (B, gnn_out_dim) for alignment loss
        """
        graph_embedding = self.get_graph_embeddings(
            x, domain_labels, so_technique, so_kwargs)

        logits = self.classifier(graph_embedding)

        return logits, graph_embedding

    def _coarsen_nodes(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Coarsen 6 nodes to 3 super-nodes by averaging corresponding accel-gyro pairs.
        Mapping: (accel_x, gyro_x) → super_0, (accel_y, gyro_y) → super_1, etc.
        """
        B, N, D = node_embeddings.shape
        if N != 6:
            return node_embeddings  # Already coarsened or different graph

        super_nodes = torch.stack([
            (node_embeddings[:, 0] + node_embeddings[:, 3]) / 2,  # x-axis
            (node_embeddings[:, 1] + node_embeddings[:, 4]) / 2,  # y-axis
            (node_embeddings[:, 2] + node_embeddings[:, 5]) / 2,  # z-axis
        ], dim=1)  # (B, 3, D)

        return super_nodes

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters by component."""
        counts = {
            'feature_extractor': sum(p.numel() for p in self.feature_extractor.parameters()),
            'cnn_encoder': sum(p.numel() for p in self.cnn_encoder.parameters()),
            'sensor_graph': sum(p.numel() for p in self.sensor_graph.parameters()),
            'gnn': sum(p.numel() for p in self.gnn.parameters()),
            'classifier': sum(p.numel() for p in self.classifier.parameters()),
        }
        counts['total'] = sum(counts.values())
        return counts

    def get_model_size_mb(self) -> float:
        """Estimate model size in MB."""
        total_params = sum(p.numel() for p in self.parameters())
        return total_params * 4 / (1024 * 1024)  # float32 = 4 bytes
