"""
GNN variants for message passing on the 6-node sensor graph.
All variants support weighted edges for learnable edge weights and SO techniques.

Implements: GCN, GAT, GraphSAGE, GIN
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class WeightedGCNLayer(nn.Module):
    """Graph Convolutional layer with edge weight support."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, in_dim) node features
            edge_index: (2, E) edge indices
            edge_weights: (E,) edge weights in [0, 1]
        """
        B, N, _ = x.shape
        src, dst = edge_index[0], edge_index[1]

        # Compute degree for normalization
        if edge_weights is not None:
            # Weighted degree
            deg = torch.zeros(N, device=x.device)
            deg.scatter_add_(0, dst, edge_weights)
            deg = deg.clamp(min=1e-6)
            norm = 1.0 / deg.sqrt()
        else:
            deg = torch.zeros(N, device=x.device)
            deg.scatter_add_(0, dst, torch.ones(len(dst), device=x.device))
            deg = deg.clamp(min=1e-6)
            norm = 1.0 / deg.sqrt()

        # Message passing: aggregate weighted neighbor features
        h = self.linear(x)  # (B, N, out_dim)

        # Gather source features
        src_feats = h[:, src, :]  # (B, E, out_dim)

        # Apply edge weights
        if edge_weights is not None:
            src_feats = src_feats * edge_weights.unsqueeze(0).unsqueeze(-1)

        # Apply normalization
        src_norm = norm[src].unsqueeze(0).unsqueeze(-1)
        dst_norm = norm[dst].unsqueeze(0).unsqueeze(-1)
        messages = src_feats * src_norm * dst_norm

        # Aggregate
        out = torch.zeros_like(h)
        dst_expanded = dst.unsqueeze(0).unsqueeze(-1).expand(B, -1, h.shape[-1])
        out.scatter_add_(1, dst_expanded, messages)

        # Add self-loop
        out = out + h

        return out


class WeightedGATLayer(nn.Module):
    """Graph Attention layer with edge weight support."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4, concat: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads if concat else out_dim
        self.concat = concat

        self.W = nn.Linear(in_dim, self.head_dim * num_heads, bias=False)
        self.a_src = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))

        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x.shape
        src, dst = edge_index[0], edge_index[1]

        h = self.W(x)  # (B, N, heads * head_dim)
        h = h.view(B, N, self.num_heads, self.head_dim)  # (B, N, H, D)

        # Compute attention scores
        src_scores = (h[:, src] * self.a_src).sum(-1)  # (B, E, H)
        dst_scores = (h[:, dst] * self.a_dst).sum(-1)  # (B, E, H)
        attn = self.leaky_relu(src_scores + dst_scores)  # (B, E, H)

        # Apply edge weights as attention bias
        if edge_weights is not None:
            attn = attn + edge_weights.unsqueeze(0).unsqueeze(-1).log().clamp(min=-10)

        # Softmax per destination node
        attn_max = torch.zeros(B, N, self.num_heads, device=x.device)
        dst_exp = dst.unsqueeze(0).unsqueeze(-1).expand(B, -1, self.num_heads)
        attn_max.scatter_reduce_(1, dst_exp, attn, reduce='amax', include_self=False)
        attn = (attn - attn_max[:, dst]).exp()

        attn_sum = torch.zeros(B, N, self.num_heads, device=x.device)
        attn_sum.scatter_add_(1, dst_exp, attn)
        attn = attn / (attn_sum[:, dst] + 1e-8)

        # Aggregate
        messages = h[:, src] * attn.unsqueeze(-1)  # (B, E, H, D)
        out = torch.zeros(B, N, self.num_heads, self.head_dim, device=x.device)
        dst_exp4 = dst.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(B, -1, self.num_heads, self.head_dim)
        out.scatter_add_(1, dst_exp4, messages)

        if self.concat:
            out = out.view(B, N, -1)  # (B, N, H*D)
        else:
            out = out.mean(dim=2)  # (B, N, D)

        return out


class WeightedSAGELayer(nn.Module):
    """GraphSAGE layer with edge weight support (mean aggregation)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear_self = nn.Linear(in_dim, out_dim)
        self.linear_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x.shape
        src, dst = edge_index[0], edge_index[1]

        # Weighted mean aggregation of neighbor features
        src_feats = x[:, src, :]  # (B, E, in_dim)

        if edge_weights is not None:
            src_feats = src_feats * edge_weights.unsqueeze(0).unsqueeze(-1)

        agg = torch.zeros(B, N, x.shape[-1], device=x.device)
        dst_expanded = dst.unsqueeze(0).unsqueeze(-1).expand(B, -1, x.shape[-1])
        agg.scatter_add_(1, dst_expanded, src_feats)

        # Normalize by (weighted) degree
        if edge_weights is not None:
            deg = torch.zeros(N, device=x.device)
            deg.scatter_add_(0, dst, edge_weights)
        else:
            deg = torch.zeros(N, device=x.device)
            deg.scatter_add_(0, dst, torch.ones(len(dst), device=x.device))

        deg = deg.clamp(min=1e-6)
        agg = agg / deg.unsqueeze(0).unsqueeze(-1)

        # Combine self and neighbor
        out = self.linear_self(x) + self.linear_neigh(agg)
        return out


class WeightedGINLayer(nn.Module):
    """Graph Isomorphism Network layer with edge weight support."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x.shape
        src, dst = edge_index[0], edge_index[1]

        # Sum aggregation (GIN uses sum, not mean)
        src_feats = x[:, src, :]
        if edge_weights is not None:
            src_feats = src_feats * edge_weights.unsqueeze(0).unsqueeze(-1)

        agg = torch.zeros(B, N, x.shape[-1], device=x.device)
        dst_expanded = dst.unsqueeze(0).unsqueeze(-1).expand(B, -1, x.shape[-1])
        agg.scatter_add_(1, dst_expanded, src_feats)

        # GIN update: MLP((1 + eps) * x + agg)
        h = (1 + self.eps) * x + agg  # (B, N, in_dim)

        # Apply MLP per node (reshape for BatchNorm)
        h_flat = h.view(B * N, -1)
        h_flat = self.mlp(h_flat)
        h = h_flat.view(B, N, -1)

        return h


class GNNBackbone(nn.Module):
    """
    Multi-layer GNN backbone supporting all 4 variants.
    """

    def __init__(self, variant: str, input_dim: int, hidden_dim: int,
                 output_dim: int, num_layers: int = 2, dropout: float = 0.3,
                 gat_heads: int = 4):
        super().__init__()
        self.variant = variant
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = output_dim if i == num_layers - 1 else hidden_dim

            if variant == 'GCN':
                self.layers.append(WeightedGCNLayer(in_d, out_d))
            elif variant == 'GAT':
                # For intermediate layers, concat heads; for last, average
                concat = (i < num_layers - 1)
                if concat:
                    self.layers.append(WeightedGATLayer(in_d, out_d, gat_heads, concat=True))
                else:
                    self.layers.append(WeightedGATLayer(in_d, out_d, gat_heads, concat=False))
            elif variant == 'GraphSAGE':
                self.layers.append(WeightedSAGELayer(in_d, out_d))
            elif variant == 'GIN':
                self.layers.append(WeightedGINLayer(in_d, out_d))
            else:
                raise ValueError(f"Unknown GNN variant: {variant}")

            self.norms.append(nn.LayerNorm(out_d))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, input_dim) node embeddings from CNN encoder
            edge_index: (2, E)
            edge_weights: (E,)

        Returns:
            h: (B, N, output_dim)
        """
        h = x
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            h_new = layer(h, edge_index, edge_weights)
            h_new = norm(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)

            # Residual connection if dimensions match
            if h.shape == h_new.shape:
                h = h + h_new
            else:
                h = h_new

        return h
