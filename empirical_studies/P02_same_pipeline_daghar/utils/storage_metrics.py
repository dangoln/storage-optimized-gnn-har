"""
Storage Metrics Module
======================
Measures actual storage sizes (MB) alongside theoretical metrics (GSP/SRR).

Functions:
- get_model_size_mb: Physical .pth file size
- get_model_parameters: Parameter counts and memory
- get_graph_data_size_mb: Actual graph dataset storage
- get_inference_memory_mb: Estimated runtime memory
"""

import os
import torch


def get_model_size_mb(model):
    """
    Get actual model file size in MB by saving to disk.
    
    Args:
        model: PyTorch model
        
    Returns:
        float: Model size in MB
    """
    temp_path = "temp_model_size_check.pth"
    torch.save(model.state_dict(), temp_path)
    size_bytes = os.path.getsize(temp_path)
    size_mb = size_bytes / (1024 * 1024)
    os.remove(temp_path)
    return size_mb


def get_model_parameters(model):
    """
    Count parameters and calculate memory size.
    
    Args:
        model: PyTorch model
        
    Returns:
        dict: {total_params, trainable_params, param_size_mb}
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Assuming float32 (4 bytes per parameter)
    param_size_mb = (total_params * 4) / (1024 * 1024)
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "param_size_mb": param_size_mb
    }


def get_graph_data_size_mb(dataloader):
    """
    Calculate actual storage size of graph dataset in MB.
    
    Args:
        dataloader: PyTorch Geometric DataLoader
        
    Returns:
        dict: Storage statistics in MB
    """
    total_node_features_mb = 0
    total_edge_indices_mb = 0
    total_labels_mb = 0
    num_graphs = 0
    
    for batch in dataloader:
        # Node features (float32, 4 bytes each)
        node_features_bytes = batch.x.numel() * 4
        total_node_features_mb += node_features_bytes / (1024 * 1024)
        
        # Edge indices (int64, 8 bytes each)
        edge_indices_bytes = batch.edge_index.numel() * 8
        total_edge_indices_mb += edge_indices_bytes / (1024 * 1024)
        
        # Labels (int64, 8 bytes each)
        labels_bytes = batch.y.numel() * 8
        total_labels_mb += labels_bytes / (1024 * 1024)
        
        num_graphs += batch.num_graphs
    
    total_mb = total_node_features_mb + total_edge_indices_mb + total_labels_mb
    
    return {
        "total_mb": total_mb,
        "node_features_mb": total_node_features_mb,
        "edge_indices_mb": total_edge_indices_mb,
        "labels_mb": total_labels_mb,
        "num_graphs": num_graphs,
        "mb_per_graph": total_mb / num_graphs if num_graphs > 0 else 0
    }


def get_inference_memory_mb(model, sample_batch, device):
    """
    Estimate peak memory during inference.
    
    Args:
        model: PyTorch model
        sample_batch: Sample data batch
        device: torch.device
        
    Returns:
        float: Estimated memory in MB
    """
    model.eval()
    model = model.to(device)
    sample_batch = sample_batch.to(device)
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(sample_batch)
        memory_bytes = torch.cuda.max_memory_allocated()
    else:
        # For CPU/MPS: estimate based on model + batch size
        param_memory = get_model_parameters(model)["param_size_mb"]
        batch_features_mb = (sample_batch.x.numel() * 4) / (1024 * 1024)
        batch_edges_mb = (sample_batch.edge_index.numel() * 8) / (1024 * 1024)
        
        # Estimate: params + 2x batch (forward + activations)
        memory_bytes = (param_memory + 2 * (batch_features_mb + batch_edges_mb)) * 1024 * 1024
    
    return memory_bytes / (1024 * 1024)


def compute_storage_metrics(model, train_loader, sample_batch, device, baseline_storage=None):
    """
    Compute comprehensive storage metrics (theory + practical).
    
    Args:
        model: Trained model
        train_loader: Training data loader
        sample_batch: Sample batch for memory estimation
        device: torch.device
        baseline_storage: Optional baseline metrics for comparison
        
    Returns:
        dict: Complete storage metrics
    """
    # Model metrics
    model_params = get_model_parameters(model)
    model_size_mb = get_model_size_mb(model)
    inference_memory_mb = get_inference_memory_mb(model, sample_batch, device)
    
    # Graph data metrics
    data_metrics = get_graph_data_size_mb(train_loader)
    
    # Combined deployment size
    total_deployment_mb = model_size_mb + data_metrics["total_mb"]
    
    # Compute GSP (Graph Storage Proxy) - edge count
    total_edges = 0
    total_nodes = 0
    num_graphs = 0
    
    for batch in train_loader:
        total_edges += batch.edge_index.shape[1]
        total_nodes += batch.x.shape[0]
        num_graphs += batch.num_graphs
    
    gsp = total_edges
    
    # Storage reduction metrics (if baseline provided)
    srr = 0.0
    data_reduction_pct = 0.0
    total_reduction_pct = 0.0
    
    if baseline_storage:
        baseline_gsp = baseline_storage.get("gsp", 1)
        baseline_data_mb = baseline_storage.get("data_size_mb", 1)
        baseline_total_mb = baseline_storage.get("total_deployment_mb", 1)
        
        srr = 1 - (gsp / baseline_gsp) if baseline_gsp > 0 else 0.0
        data_reduction_pct = (1 - (data_metrics["total_mb"] / baseline_data_mb)) * 100 if baseline_data_mb > 0 else 0.0
        total_reduction_pct = (1 - (total_deployment_mb / baseline_total_mb)) * 100 if baseline_total_mb > 0 else 0.0
    
    return {
        # Theory metrics
        "gsp": gsp,
        "total_nodes": total_nodes,
        "num_graphs": num_graphs,
        "avg_edges_per_graph": gsp / num_graphs if num_graphs > 0 else 0,
        "avg_nodes_per_graph": total_nodes / num_graphs if num_graphs > 0 else 0,
        "srr": srr,
        
        # Practical metrics
        "model_size_mb": model_size_mb,
        "data_size_mb": data_metrics["total_mb"],
        "total_deployment_mb": total_deployment_mb,
        "inference_memory_mb": inference_memory_mb,
        "total_params": model_params["total_params"],
        "trainable_params": model_params["trainable_params"],
        
        # Reduction metrics
        "data_reduction_pct": data_reduction_pct,
        "total_reduction_pct": total_reduction_pct,
    }
