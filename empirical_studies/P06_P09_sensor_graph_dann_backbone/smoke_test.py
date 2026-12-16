"""
Phase 0 Smoke Test — Sensor-Graph Architecture
================================================
Quick sanity check that the sensor-graph representation works.

Runs TWO LODO folds (target=WISDM + target=UCI) with both:
  1. SensorGraphModel (CNN + GNN)
  2. CNNOnlyBaseline (CNN, no GNN)

Two targets give a more honest signal:
  - WISDM is an easier target (all P3-5 baselines got 66-77%)
  - UCI is medium difficulty (all P3-5 baselines got 51-71%)
  - Using both prevents over-optimistic conclusions from one easy fold

Comparing SensorGraph vs CNNOnly directly answers whether GNN
message passing on the 6-node sensor graph adds value.

Usage (from project root):
    python smoke_test.py

Go/No-Go criteria (based on MEAN of WISDM + UCI):
  - GO:      SensorGraph mean >= 63% AND beats CNNOnly by >= 2pp
  - WEAK GO: SensorGraph mean >= 58% OR CNNOnly mean >= 63%
  - NO-GO:   Both < 55%
"""

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from utils.config import get_config, print_config_summary
from utils.seed import set_seed
from data.daghar_loader import build_lodo_sensor_graphs
from models.sensor_graph import SensorGraphModel, CNNOnlyBaseline
from training.trainer import Trainer
from training.evaluator import evaluate


def run_one_smoke_fold(target, config, device, train_config):
    """Run one LODO fold for smoke testing."""
    fmap = config["dataset_folder_names"]

    print(f"\n  Building sensor graphs (target={target})...")
    lodo_data = build_lodo_sensor_graphs(
        config["data_root"], target, config=config, folder_map=fmap,
    )

    train_graphs = lodo_data["train_graphs"]
    val_graphs   = lodo_data["val_graphs"]
    test_graphs  = lodo_data["test_graphs"]

    bs = config["batch_size"]
    train_loader = DataLoader(train_graphs, batch_size=bs, shuffle=True)
    val_loader   = DataLoader(val_graphs,   batch_size=bs, shuffle=False)
    test_loader  = DataLoader(test_graphs,  batch_size=bs, shuffle=False)

    # Verify graph structure (print once)
    sample = train_graphs[0]
    print(f"\n  Sample graph:")
    print(f"    Nodes: {sample.x.shape[0]} x features {sample.x.shape[1]}")
    print(f"    Edges: {sample.edge_index.shape[1]}")
    if hasattr(sample, 'edge_type'):
        print(f"    Edge types: {sample.edge_type.unique().tolist()}")
    print(f"    Label: {sample.y.item()}")

    fold_results = {}

    for model_name, ModelClass in [
        ("SensorGraph", SensorGraphModel),
        ("CNNOnly",     CNNOnlyBaseline),
    ]:
        print(f"\n{'~'*60}")
        print(f"  {model_name} -> target={target}")
        print(f"{'~'*60}")

        set_seed(config["seed"])
        model = ModelClass(config).to(device)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    Parameters: {num_params:,}")

        optimizer = torch.optim.Adam(
            model.parameters(), lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_config["epochs"], eta_min=1e-5,
        )

        trainer = Trainer(model, optimizer, device,
                          scheduler=scheduler,
                          patience=train_config["patience"])

        start = time.time()
        for epoch in range(1, train_config["epochs"] + 1):
            tr = trainer.train_epoch(train_loader)
            vl = trainer.validate(val_loader)
            is_best = trainer.update_checkpoint(vl["accuracy"], epoch)

            if epoch % 10 == 0:
                print(f"    Ep {epoch:>3}: "
                      f"train_acc={tr['accuracy']*100:.1f}%  "
                      f"val_acc={vl['accuracy']*100:.1f}%"
                      f"{'  * best' if is_best else ''}")

            if trainer.stopped_early:
                print(f"    >> Early stopping at epoch {epoch}")
                break

        trainer.restore_best()
        elapsed = time.time() - start

        metrics = evaluate(model, test_loader, device)
        fold_results[model_name] = {
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "params": num_params,
            "time": elapsed,
            "best_epoch": trainer.best_epoch,
            "best_val_acc": trainer.best_val_acc,
        }

        print(f"    Best epoch: {trainer.best_epoch}  "
              f"Val acc: {trainer.best_val_acc*100:.2f}%")
        print(f"    TEST acc: {metrics['accuracy']*100:.2f}%  "
              f"F1: {metrics['f1_macro']*100:.2f}%  "
              f"Time: {elapsed:.0f}s")

    return fold_results


def run_smoke_test(targets=None):
    """Run the full Phase 0 smoke test on two targets."""
    if targets is None:
        targets = ["WISDM", "UCI"]

    config = get_config()
    device = torch.device(config["device"])

    # Smoke test training config (shorter than full runs)
    train_config = {
        "epochs": 60,
        "patience": 15,
    }

    print("\n" + "=" * 70)
    print("  PHASE 0 SMOKE TEST -- Sensor-Graph Architecture")
    print(f"  Targets: {targets}")
    print("=" * 70)
    print_config_summary(config)

    all_results = {}

    for target in targets:
        print(f"\n{'='*70}")
        print(f"  SMOKE TEST FOLD: target={target}")
        print(f"{'='*70}")
        all_results[target] = run_one_smoke_fold(
            target, config, device, train_config
        )

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  SMOKE TEST RESULTS")
    print(f"{'='*70}")

    for target in targets:
        print(f"\n  Target: {target}")
        for name, r in all_results[target].items():
            print(f"    {name:20s}  acc={r['accuracy']*100:.2f}%  "
                  f"f1={r['f1_macro']*100:.2f}%  "
                  f"params={r['params']:,}  time={r['time']:.0f}s")

    # Aggregate across targets
    print(f"\n  Mean across targets ({', '.join(targets)}):")
    model_names = ["SensorGraph", "CNNOnly"]
    model_means = {}
    for name in model_names:
        accs = [all_results[t][name]["accuracy"] for t in targets]
        f1s  = [all_results[t][name]["f1_macro"] for t in targets]
        mean_acc = np.mean(accs)
        mean_f1  = np.mean(f1s)
        model_means[name] = mean_acc
        print(f"    {name:20s}  mean_acc={mean_acc*100:.2f}%  "
              f"mean_f1={mean_f1*100:.2f}%")

    sg_mean = model_means["SensorGraph"]
    cn_mean = model_means["CNNOnly"]
    delta = (sg_mean - cn_mean) * 100

    print(f"\n  GNN contribution: {delta:+.2f}pp "
          f"({'GNN helps' if delta > 2 else 'GNN neutral/hurts'})")

    # Reference baselines
    print(f"\n  Reference baselines (best from P3-P5 for same targets):")
    ref = {
        "WISDM": {"P3 GCN-time": 75.00, "P4 GAT-freq": 75.73, "P5 GAT-hybrid": 76.77},
        "UCI":   {"P3 GCN-NC-time": 65.22, "P4 GIN-freq": 68.99, "P5 GAT-hybrid": 70.58},
    }
    for target in targets:
        if target in ref:
            print(f"    {target}:")
            for label, val in ref[target].items():
                print(f"      {label}: {val:.2f}%")

    # ── Verdict ─────────────────────────────────────────────────────────
    print(f"\n{'~'*70}")

    if sg_mean >= 0.63 and delta >= 2:
        verdict = "GO"
        msg = ("Sensor-graph works AND GNN adds value. "
               "Proceed to Phase 1 (full architecture optimization).")
    elif sg_mean >= 0.58 or cn_mean >= 0.63:
        verdict = "WEAK GO"
        msg = ("Some signal detected but GNN contribution unclear. "
               "Proceed to Phase 1 with caution -- focus on CNN encoder "
               "tuning first, then re-evaluate GNN contribution.")
    else:
        verdict = "NO-GO"
        msg = ("Sensor-graph representation doesn't work for cross-dataset HAR. "
               "Consider: (a) adding more nodes (sub-window segments), "
               "(b) cross-sensor attention instead of GNN, "
               "(c) multi-branch CNN with late fusion.")

    print(f"  Verdict: {verdict}")
    print(f"  {msg}")
    print(f"{'='*70}\n")

    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 0 Smoke Test")
    parser.add_argument("--targets", nargs="+",
                        default=["WISDM", "UCI"],
                        choices=["KuHar", "MotionSense", "RealWorld-Thigh",
                                 "RealWorld-Waist", "UCI", "WISDM"],
                        help="Target datasets for smoke test (default: WISDM UCI)")
    args = parser.parse_args()
    run_smoke_test(targets=args.targets)
