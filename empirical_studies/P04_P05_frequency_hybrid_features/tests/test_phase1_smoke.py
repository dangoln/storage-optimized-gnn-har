"""
Phase 1 Smoke Test
===================
Validates the DAGHAR data loader end-to-end without requiring any Phase 2+
code (no training, no models).

CONFIG:
  All paths come from utils/config.py. If your Drive layout differs from
  the defaults, edit utils/config.py — do not pass paths on the command line.

USAGE (from the project/ directory):
    python tests/test_phase1_smoke.py            # full suite (3-5 min)
    python tests/test_phase1_smoke.py --skip_slow  # quick check (30 sec)

What this verifies:
  0. Config is valid and every dataset folder exists with its 3 CSVs.
  1. All 6 DAGHAR datasets load without error (train + validation + test).
  2. Shapes match the DAGHAR spec: [N, 60, 6].
  3. Label codes are in the expected 0-5 range, and each dataset's label
     set matches the DAGHAR paper (Table 3).
  4. Subject independence within each dataset: no user appears in more
     than one of train/val/test.
  5. Graph construction produces sensible graphs.
  6. LODO aggregation produces the expected sample counts.
  7. SO techniques (NC, GS) reduce edges by the expected ratios.
"""

import os
import sys
import argparse
import numpy as np

# Make the project package importable when running from project/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import get_config, validate_config
from data.daghar_loader import (
    DAGHAR_DATASETS,
    DAGHAR_DATASET_CLASSES,
    DAGHAR_TIMESTEPS,
    DAGHAR_CHANNELS,
    load_daghar_dataset,
    load_daghar_aggregated,
    create_temporal_graph,
    build_lodo_graphs,
    apply_graph_optimization,
)


OK, FAIL = "  ✓", "  ✗"
def ok(msg):   print(OK,   msg)
def fail(msg): print(FAIL, msg)

class TestFail(Exception):
    pass

def require(cond, msg):
    if not cond:
        fail(msg)
        raise TestFail(msg)
    ok(msg)


def test_config(cfg):
    print("\n[Test 0] Config preflight — paths and folder mapping")
    print("-" * 60)
    print(f"  data_root:    {cfg['data_root']}")
    print(f"  dataset → folder mapping:")
    valid, problems = validate_config(cfg, verbose=True)
    if not valid:
        raise TestFail("Config invalid:\n    " + "\n    ".join(problems))
    ok("config OK — all 6 dataset folders found with their CSVs")


def test_load_all_datasets(cfg):
    print("\n[Test 1] Loading all 6 datasets × 3 splits")
    print("-" * 60)
    fmap = cfg["dataset_folder_names"]
    summary_rows = []

    for dataset in DAGHAR_DATASETS:
        for split in ("train", "validation", "test"):
            X, y, users = load_daghar_dataset(
                cfg["data_root"], dataset, split, folder_map=fmap
            )
            require(
                X.shape[1] == DAGHAR_TIMESTEPS and X.shape[2] == DAGHAR_CHANNELS,
                f"{dataset:18s}/{split:10s}  shape {tuple(X.shape)}"
            )
            observed = set(int(c) for c in y.unique().tolist())
            expected = DAGHAR_DATASET_CLASSES[dataset]
            require(
                observed.issubset({0, 1, 2, 3, 4, 5}),
                f"{dataset:18s}/{split:10s}  label codes in 0-5"
            )
            require(
                observed == expected,
                f"{dataset:18s}/{split:10s}  classes match Table 3: "
                f"got {sorted(observed)}, expected {sorted(expected)}"
            )
            require(
                len(users) == len(y) and len(set(users.tolist())) >= 1,
                f"{dataset:18s}/{split:10s}  {len(set(users.tolist()))} unique users"
            )
            summary_rows.append((
                dataset, split, X.shape[0],
                len(set(users.tolist())), sorted(observed)
            ))

    print("\n  Summary:")
    print(f"  {'dataset':<18} {'split':<12} {'N':>6} {'#users':>7}  classes")
    print("  " + "-" * 60)
    for d, s, n, u, cls in summary_rows:
        print(f"  {d:<18} {s:<12} {n:>6} {u:>7}  {cls}")


def test_subject_independence(cfg):
    print("\n[Test 2] Subject independence within each dataset")
    print("-" * 60)
    fmap = cfg["dataset_folder_names"]
    for dataset in DAGHAR_DATASETS:
        _, _, u_tr  = load_daghar_dataset(cfg["data_root"], dataset, "train",      folder_map=fmap)
        _, _, u_val = load_daghar_dataset(cfg["data_root"], dataset, "validation", folder_map=fmap)
        _, _, u_te  = load_daghar_dataset(cfg["data_root"], dataset, "test",       folder_map=fmap)
        s_tr, s_val, s_te = set(u_tr.tolist()), set(u_val.tolist()), set(u_te.tolist())

        require(not (s_tr & s_val),
                f"{dataset:18s}  train ∩ val  = ∅  ({len(s_tr)} vs {len(s_val)} users)")
        require(not (s_tr & s_te),
                f"{dataset:18s}  train ∩ test = ∅  ({len(s_tr)} vs {len(s_te)} users)")
        require(not (s_val & s_te),
                f"{dataset:18s}  val  ∩ test = ∅  ({len(s_val)} vs {len(s_te)} users)")


def test_graph_construction(cfg):
    print("\n[Test 3] Graph construction on one sample")
    print("-" * 60)
    fmap = cfg["dataset_folder_names"]
    X, y, _ = load_daghar_dataset(cfg["data_root"], "UCI", "train", folder_map=fmap)
    g = create_temporal_graph(X[0].numpy(), int(y[0].item()), k=cfg["knn_neighbors"])

    require(
        g.x.shape == (DAGHAR_TIMESTEPS, DAGHAR_CHANNELS * 7),
        f"node feature shape  {tuple(g.x.shape)}  (expected (60, 42))"
    )
    require(
        g.edge_index.dim() == 2 and g.edge_index.shape[0] == 2,
        f"edge_index shape    {tuple(g.edge_index.shape)}"
    )
    n_edges = g.edge_index.shape[1]
    require(
        118 <= n_edges <= 500,
        f"edge count          {n_edges} edges  (sequential 118 + k-NN)"
    )
    require(
        g.edge_index.min().item() >= 0
        and g.edge_index.max().item() < DAGHAR_TIMESTEPS,
        f"edge indices bounded in [0, {DAGHAR_TIMESTEPS - 1}]"
    )
    require(
        g.y.shape == (1,) and 0 <= int(g.y.item()) <= 5,
        f"label               y={int(g.y.item())} shape {tuple(g.y.shape)}"
    )


def test_lodo_aggregation(cfg):
    print("\n[Test 4] LODO aggregation for target='UCI'")
    print("-" * 60)
    fmap = cfg["dataset_folder_names"]
    target = "UCI"
    sources = [d for d in DAGHAR_DATASETS if d != target]

    expected_train = 0
    for s in sources:
        _, y_s, _ = load_daghar_dataset(cfg["data_root"], s, "train", folder_map=fmap)
        expected_train += len(y_s)

    X_tr, y_tr, u_tr, src_tr = load_daghar_aggregated(
        cfg["data_root"], sources, "train", folder_map=fmap
    )
    require(
        len(y_tr) == expected_train,
        f"aggregated train size = {len(y_tr)} (expected {expected_train})"
    )
    require(
        X_tr.shape[1:] == (DAGHAR_TIMESTEPS, DAGHAR_CHANNELS),
        f"aggregated X shape    = {tuple(X_tr.shape)}"
    )
    require(
        set(src_tr.tolist()) == set(sources),
        f"source labels preserved: {sorted(set(src_tr.tolist()))}"
    )
    label_set = set(int(v) for v in y_tr.unique().tolist())
    require(
        label_set == {0, 1, 2, 3, 4, 5},
        f"aggregated label set  = {sorted(label_set)} (expected 0-5)"
    )


def test_build_lodo_graphs(cfg):
    print("\n[Test 5] build_lodo_graphs for target='UCI' (slow: 3-5 min)")
    print("-" * 60)
    result = build_lodo_graphs(
        cfg["data_root"],
        target_dataset="UCI",
        config=cfg,
        folder_map=cfg["dataset_folder_names"],
    )

    train_g = result["train_graphs"]
    val_g   = result["val_graphs"]
    test_g  = result["test_graphs"]

    require(len(train_g) == result["n_train"] and len(train_g) > 0,
            f"train graphs built: {len(train_g)}")
    require(len(val_g) == result["n_val"] and len(val_g) > 0,
            f"val graphs built:   {len(val_g)}")
    require(len(test_g) == result["n_test"] and len(test_g) > 0,
            f"test graphs built:  {len(test_g)}")
    require(result["target_dataset"] == "UCI" and "UCI" not in result["sources"],
            "target excluded from sources")

    avg_nodes = np.mean([g.x.shape[0] for g in train_g])
    avg_feats = train_g[0].x.shape[1]
    avg_edges = np.mean([g.edge_index.shape[1] for g in train_g])
    print(f"\n  avg nodes/graph:    {avg_nodes:.1f}")
    print(f"  node feature dim:   {avg_feats}")
    print(f"  avg edges/graph:    {avg_edges:.1f}")

    return result


def test_so_techniques(cfg, lodo_result):
    print("\n[Test 6] SO techniques (NC, GS) on LODO train graphs")
    print("-" * 60)
    sample = lodo_result["train_graphs"][:200]
    base_edges = np.sum([g.edge_index.shape[1] for g in sample])
    base_nodes = np.sum([g.x.shape[0] for g in sample])

    nc_graphs = apply_graph_optimization(sample, "nc",
                                          {"nc_ratio": cfg["nc_ratio"]})
    nc_edges = np.sum([g.edge_index.shape[1] for g in nc_graphs])
    nc_nodes = np.sum([g.x.shape[0] for g in nc_graphs])
    nc_node_red = 1 - nc_nodes / base_nodes
    nc_edge_red = 1 - nc_edges / base_edges
    require(0.45 <= nc_node_red <= 0.55,
            f"NC node reduction  = {nc_node_red*100:.1f}%  (expected ~50%)")
    require(nc_edge_red > 0.3,
            f"NC edge reduction  = {nc_edge_red*100:.1f}%  (expected >30%)")

    gs_graphs = apply_graph_optimization(sample, "gs",
                                          {"gs_ratio": cfg["gs_ratio"]})
    gs_edges = np.sum([g.edge_index.shape[1] for g in gs_graphs])
    gs_edge_red = 1 - gs_edges / base_edges
    require(0.28 <= gs_edge_red <= 0.32,
            f"GS edge reduction  = {gs_edge_red*100:.1f}%  (expected ~30%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip_slow", action="store_true",
        help="Skip the full LODO graph-build test (Test 5 and 6)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Phase 1 Smoke Test — DAGHAR data loader")
    print("=" * 60)

    cfg = get_config()

    try:
        test_config(cfg)
        test_load_all_datasets(cfg)
        test_subject_independence(cfg)
        test_graph_construction(cfg)
        test_lodo_aggregation(cfg)

        if not args.skip_slow:
            lodo = test_build_lodo_graphs(cfg)
            test_so_techniques(cfg, lodo)

    except TestFail as e:
        print(f"\n{FAIL}  SMOKE TEST FAILED: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  ALL TESTS PASSED — Phase 1 data layer is ready.")
    print("=" * 60)


if __name__ == "__main__":
    main()
