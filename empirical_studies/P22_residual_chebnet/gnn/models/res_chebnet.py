"""
P22 — Residual ChebNet backbone (Yang et al. 2024, GDA-inspired).

Drop-in replacement for SensorGraphModel's message-passing stack:

  * ChebConv (K-th order Chebyshev spectral filters). Unlike SAGE, ChebConv
    consumes `edge_weight` through the normalized graph Laplacian — so the
    P21 blended |rho| scores act as a true WEIGHTED adjacency, not just
    topology. lambda_max is fixed at 2.0 (standard for sym-normalized L).
  * Residual blocks (Yang Fig. 1): h <- ReLU(BN(Cheb(h))) + h, identity
    shortcut, which prevents over-smoothing when stacking >2 graph layers.

Everything upstream (per-node CNN encoder, edge-type embedding trick) and
downstream (mean-pool readout, DANN wrapper, classifier) is inherited from
SensorGraphModel unchanged — the backbone swap is the single P22 lever.

Interface-compatible with DomainAdversarialWrapper:
  forward(data) -> logits, get_graph_embedding(data) -> [B, gnn_hidden],
  and a `.classifier` attribute the wrapper replaces with Identity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv, BatchNorm, global_mean_pool

from models.sensor_graph import SensorGraphModel


class ResChebNetModel(SensorGraphModel):
    """SensorGraphModel with the GNN stack replaced by residual ChebConv blocks."""

    def __init__(self, config):
        # Parent builds the CNN encoders, edge-type embedding, classifier and a
        # (discarded) conv stack; force a known-valid gnn_type for that step.
        parent_cfg = dict(config)
        parent_cfg["gnn_type"] = "sage"
        super().__init__(parent_cfg)
        self.config = config

        embed_dim  = config.get("cnn_embed_dim", 64)
        gnn_hidden = config.get("gnn_hidden", 64)
        K          = int(config.get("cheb_K", 3))
        blocks     = int(config.get("cheb_blocks", 2))
        assert K >= 1 and blocks >= 1

        # Replace the parent's conv stack with residual ChebConv blocks.
        self.gnn_convs = nn.ModuleList()
        self.gnn_bns   = nn.ModuleList()
        for i in range(blocks):
            in_dim = embed_dim if i == 0 else gnn_hidden
            self.gnn_convs.append(ChebConv(in_dim, gnn_hidden, K=K,
                                           normalization="sym"))
            self.gnn_bns.append(BatchNorm(gnn_hidden))
        # Identity shortcut needs matching dims; project once if they differ.
        self.res_proj = (nn.Linear(embed_dim, gnn_hidden)
                         if embed_dim != gnn_hidden else nn.Identity())
        self.cheb_K, self.cheb_blocks = K, blocks

    # ── shared message-passing core ──────────────────────────────────────────
    def _message_passing(self, data):
        x = data.x                                  # [total_nodes, T]
        edge_index = data.edge_index
        batch = data.batch
        edge_weight = getattr(data, "edge_weight", None)   # P22 weighted adjacency

        # 1. CNN encoding (inherited)
        h = self.encode_nodes(x)                    # [total_nodes, embed_dim]

        # 2. Edge-type embedding trick (inherited convention, unchanged)
        if self.use_edge_type and hasattr(data, "edge_type"):
            edge_type_emb = self.edge_type_embed(data.edge_type)
            src_nodes = edge_index[0]
            h = h.clone()
            h.index_add_(0, src_nodes, edge_type_emb * 0.1)

        # 3. Residual ChebConv blocks: h <- ReLU(BN(Cheb(h))) + shortcut
        for i, (conv, bn) in enumerate(zip(self.gnn_convs, self.gnn_bns)):
            shortcut = self.res_proj(h) if i == 0 else h
            z = F.dropout(h, p=self.dropout, training=self.training)
            z = conv(z, edge_index, edge_weight=edge_weight,
                     batch=batch, lambda_max=2.0)
            z = bn(z)
            z = F.relu(z)
            h = z + shortcut                        # identity mapping (Yang Fig. 1)

        # 4. Graph-level readout
        return global_mean_pool(h, batch)           # [batch_size, gnn_hidden]

    def forward(self, data):
        return self.classifier(self._message_passing(data))

    def get_graph_embedding(self, data):
        return self._message_passing(data)
