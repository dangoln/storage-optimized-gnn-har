"""
Domain alignment losses: CORAL, MMD, and multi-source domain weighting.
These replace DANN's adversarial training with direct distributional alignment.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


def compute_coral_loss(source_features: torch.Tensor,
                       target_features: torch.Tensor) -> torch.Tensor:
    """
    CORAL: CORrelation ALignment loss.
    Minimizes the distance between second-order statistics (covariance matrices)
    of source and target feature distributions.

    Args:
        source_features: (Ns, D)
        target_features: (Nt, D)

    Returns:
        coral_loss: scalar
    """
    d = source_features.shape[1]

    # Source covariance
    ns = source_features.shape[0]
    src_mean = source_features.mean(0, keepdim=True)
    src_centered = source_features - src_mean
    src_cov = (src_centered.T @ src_centered) / max(ns - 1, 1)

    # Target covariance
    nt = target_features.shape[0]
    tgt_mean = target_features.mean(0, keepdim=True)
    tgt_centered = target_features - tgt_mean
    tgt_cov = (tgt_centered.T @ tgt_centered) / max(nt - 1, 1)

    # Frobenius norm of covariance difference
    loss = (src_cov - tgt_cov).pow(2).sum() / (4 * d * d)

    return loss


def compute_mmd_loss(source_features: torch.Tensor,
                     target_features: torch.Tensor,
                     kernel: str = 'rbf',
                     bandwidth: Optional[float] = None) -> torch.Tensor:
    """
    Maximum Mean Discrepancy (MMD) loss.
    Measures the distance between source and target distributions in RKHS.

    Args:
        source_features: (Ns, D)
        target_features: (Nt, D)
        kernel: 'rbf', 'linear', or 'poly'
        bandwidth: RBF bandwidth. None = median heuristic.

    Returns:
        mmd_loss: scalar
    """
    if kernel == 'linear':
        return _mmd_linear(source_features, target_features)
    elif kernel == 'rbf':
        return _mmd_rbf(source_features, target_features, bandwidth)
    elif kernel == 'poly':
        return _mmd_poly(source_features, target_features)
    else:
        raise ValueError(f"Unknown kernel: {kernel}")


def _mmd_linear(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Linear MMD."""
    delta = src.mean(0) - tgt.mean(0)
    return delta.dot(delta)


def _mmd_rbf(src: torch.Tensor, tgt: torch.Tensor,
             bandwidth: Optional[float] = None) -> torch.Tensor:
    """Gaussian RBF kernel MMD with multi-bandwidth."""
    combined = torch.cat([src, tgt], dim=0)
    n_src = src.shape[0]

    # Pairwise distances
    dists = torch.cdist(combined, combined, p=2).pow(2)

    if bandwidth is None:
        # Median heuristic: use multiple bandwidths
        median_dist = torch.median(dists[dists > 0])
        bandwidths = [median_dist * f for f in [0.25, 0.5, 1.0, 2.0, 4.0]]
    else:
        bandwidths = [bandwidth]

    total_loss = torch.tensor(0.0, device=src.device)

    for bw in bandwidths:
        kernel_matrix = torch.exp(-dists / (2 * bw + 1e-8))

        # Split into source-source, target-target, source-target
        k_ss = kernel_matrix[:n_src, :n_src]
        k_tt = kernel_matrix[n_src:, n_src:]
        k_st = kernel_matrix[:n_src, n_src:]

        mmd = k_ss.mean() + k_tt.mean() - 2 * k_st.mean()
        total_loss = total_loss + mmd

    return total_loss / len(bandwidths)


def _mmd_poly(src: torch.Tensor, tgt: torch.Tensor,
              degree: int = 2, coef: float = 1.0) -> torch.Tensor:
    """Polynomial kernel MMD."""
    k_ss = (src @ src.T + coef).pow(degree).mean()
    k_tt = (tgt @ tgt.T + coef).pow(degree).mean()
    k_st = (src @ tgt.T + coef).pow(degree).mean()
    return k_ss + k_tt - 2 * k_st


class MultiSourceAlignmentLoss(nn.Module):
    """
    Combined CORAL + MMD alignment loss with multi-source domain weighting.

    In LODO, we train on 5 source domains. This module:
    1. Computes pairwise alignment between all source domain pairs
    2. Weights each source domain by its similarity to the centroid
       (dissimilar sources get downweighted)
    3. Returns a weighted sum of CORAL + MMD losses

    The alignment happens on the GNN output representations, so the GNN
    learns domain-invariant message passing.
    """

    def __init__(self, coral_weight: float = 1.0, mmd_weight: float = 1.0,
                 mmd_kernel: str = 'rbf', mmd_bandwidth: Optional[float] = None,
                 use_source_weighting: bool = True,
                 weighting_temperature: float = 1.0):
        super().__init__()
        self.coral_weight = coral_weight
        self.mmd_weight = mmd_weight
        self.mmd_kernel = mmd_kernel
        self.mmd_bandwidth = mmd_bandwidth
        self.use_source_weighting = use_source_weighting
        self.temperature = weighting_temperature

    def _compute_domain_weights(
        self, domain_features: Dict[int, torch.Tensor]
    ) -> Dict[int, float]:
        """
        Compute per-source domain weights based on distributional centrality.
        Domains closer to the centroid of all domains get higher weight.

        Args:
            domain_features: {domain_id: (Nd, D) features}

        Returns:
            weights: {domain_id: weight}
        """
        if not self.use_source_weighting or len(domain_features) <= 1:
            return {d: 1.0 for d in domain_features}

        # Compute domain centroids
        centroids = {}
        for d, feats in domain_features.items():
            centroids[d] = feats.mean(0)

        # Global centroid
        all_centroids = torch.stack(list(centroids.values()))
        global_centroid = all_centroids.mean(0)

        # Distance from each domain to global centroid
        distances = {}
        for d, c in centroids.items():
            distances[d] = (c - global_centroid).pow(2).sum().sqrt()

        # Convert to weights: closer = higher weight (inverse distance, softmax)
        dist_tensor = torch.stack(list(distances.values()))
        neg_dist = -dist_tensor / (self.temperature + 1e-8)
        weights_tensor = F.softmax(neg_dist, dim=0) * len(domain_features)

        weights = {}
        for i, d in enumerate(distances.keys()):
            weights[d] = weights_tensor[i].item()

        return weights

    def forward(self, features: torch.Tensor,
                domain_labels: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Compute multi-source alignment loss.

        Args:
            features: (B, D) GNN output features (graph-level embeddings)
            domain_labels: (B,) integer domain IDs

        Returns:
            total_loss: scalar alignment loss
            info: dict with per-component losses and weights
        """
        # Group features by domain
        unique_domains = domain_labels.unique()
        domain_features = {}
        for d in unique_domains:
            d_val = d.item()
            mask = (domain_labels == d)
            if mask.sum() >= 2:  # Need at least 2 samples for covariance
                domain_features[d_val] = features[mask]

        if len(domain_features) < 2:
            return torch.tensor(0.0, device=features.device), {'num_pairs': 0}

        # Compute domain weights
        domain_weights = self._compute_domain_weights(domain_features)

        # Pairwise alignment between all source domains
        total_coral = torch.tensor(0.0, device=features.device)
        total_mmd = torch.tensor(0.0, device=features.device)
        num_pairs = 0

        domain_ids = sorted(domain_features.keys())
        for i in range(len(domain_ids)):
            for j in range(i + 1, len(domain_ids)):
                di, dj = domain_ids[i], domain_ids[j]
                fi, fj = domain_features[di], domain_features[dj]

                pair_weight = (domain_weights[di] + domain_weights[dj]) / 2

                if self.coral_weight > 0:
                    coral = compute_coral_loss(fi, fj) * pair_weight
                    total_coral = total_coral + coral

                if self.mmd_weight > 0:
                    mmd = compute_mmd_loss(fi, fj, self.mmd_kernel,
                                           self.mmd_bandwidth) * pair_weight
                    total_mmd = total_mmd + mmd

                num_pairs += 1

        if num_pairs > 0:
            total_coral = total_coral / num_pairs
            total_mmd = total_mmd / num_pairs

        total_loss = self.coral_weight * total_coral + self.mmd_weight * total_mmd

        info = {
            'coral_loss': total_coral.item(),
            'mmd_loss': total_mmd.item(),
            'total_alignment_loss': total_loss.item(),
            'num_pairs': num_pairs,
            'domain_weights': domain_weights,
        }

        return total_loss, info
