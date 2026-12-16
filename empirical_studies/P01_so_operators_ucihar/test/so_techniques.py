"""
Quick test script to verify NC and GS implementations work correctly.
Run this before running full experiments to catch any errors early.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch_geometric.data import Data
from graphs.graph_nc import GraphNC
from graphs.graph_gs import GraphGS

print("=" * 70)
print("Testing Storage Optimization Implementations")
print("=" * 70)
print()

# Create a dummy graph similar to UCIHAR structure
print("Creating test graph (128 nodes, ~300 edges)...")
num_nodes = 128
num_features = 9

x = torch.randn(num_nodes, num_features)

# Create edges (sequential + some random connections)
edges = []
# Sequential edges
for i in range(num_nodes - 1):
    edges.append([i, i+1])
    edges.append([i+1, i])

# Add some skip connections
for i in range(0, num_nodes-5, 5):
    edges.append([i, i+5])
    edges.append([i+5, i])

edge_index = torch.tensor(edges, dtype=torch.long).t()
y = torch.tensor([0], dtype=torch.long)

original_graph = Data(x=x, edge_index=edge_index, y=y)

print(f"Original graph: {original_graph.x.shape[0]} nodes, {original_graph.edge_index.shape[1]} edges")
print()

# Test Node Coarsening (NC)
print("-" * 70)
print("Testing Node Coarsening (NC)")
print("-" * 70)

try:
    config_nc = {"nc_ratio": 0.5}
    nc = GraphNC(config_nc)
    
    nc_graph, nc_storage = nc.build(original_graph.clone())
    
    print(f"✓ NC succeeded!")
    print(f"  Original: {original_graph.x.shape[0]} nodes, {original_graph.edge_index.shape[1]} edges")
    print(f"  After NC: {nc_graph.x.shape[0]} nodes, {nc_graph.edge_index.shape[1]} edges")
    print(f"  Node reduction: {(1 - nc_graph.x.shape[0]/original_graph.x.shape[0])*100:.1f}%")
    print(f"  Edge reduction: {(1 - nc_graph.edge_index.shape[1]/original_graph.edge_index.shape[1])*100:.1f}%")
    print(f"  Storage (GSP): {nc_storage['gsp']} edges")
    
    # Verify basic properties
    assert nc_graph.x.shape[0] > 0, "NC should have at least one node"
    assert nc_graph.edge_index.shape[1] >= 0, "NC edges should be non-negative"
    assert nc_graph.x.shape[0] <= original_graph.x.shape[0], "NC should reduce or maintain node count"
    assert nc_graph.x.shape[1] == original_graph.x.shape[1], "NC should preserve feature dimension"
    
    print("  ✓ All assertions passed")
    
except Exception as e:
    print(f"✗ NC failed with error: {e}")
    import traceback
    traceback.print_exc()

print()

# Test Graph Sparsification (GS)
print("-" * 70)
print("Testing Graph Sparsification (GS)")
print("-" * 70)

try:
    config_gs = {"gs_ratio": 0.7}
    gs = GraphGS(config_gs)
    
    gs_graph, gs_storage = gs.build(original_graph.clone())
    
    print(f"✓ GS succeeded!")
    print(f"  Original: {original_graph.x.shape[0]} nodes, {original_graph.edge_index.shape[1]} edges")
    print(f"  After GS: {gs_graph.x.shape[0]} nodes, {gs_graph.edge_index.shape[1]} edges")
    print(f"  Node reduction: {(1 - gs_graph.x.shape[0]/original_graph.x.shape[0])*100:.1f}%")
    print(f"  Edge reduction: {(1 - gs_graph.edge_index.shape[1]/original_graph.edge_index.shape[1])*100:.1f}%")
    print(f"  Storage (GSP): {gs_storage['gsp']} edges")
    
    # Verify basic properties
    assert gs_graph.x.shape[0] == original_graph.x.shape[0], "GS should preserve node count"
    assert gs_graph.edge_index.shape[1] > 0, "GS should have at least one edge"
    assert gs_graph.edge_index.shape[1] <= original_graph.edge_index.shape[1], "GS should reduce edge count"
    assert gs_graph.x.shape[1] == original_graph.x.shape[1], "GS should preserve feature dimension"
    
    print("  ✓ All assertions passed")
    
except Exception as e:
    print(f"✗ GS failed with error: {e}")
    import traceback
    traceback.print_exc()

print()
print("=" * 70)
print("Test Summary")
print("=" * 70)
print("If you see '✓' for both NC and GS, implementations are working!")
print("You can now run full experiments:")
print()
print("  python experiments/run_experiment.py nc --model gcn")
print("  python experiments/run_experiment.py gs --model gcn")
print()
print("=" * 70)
