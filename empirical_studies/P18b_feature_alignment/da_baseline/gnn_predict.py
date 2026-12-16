"""
P18b — GNN side: source-only baseline OR CORAL/MMD feature alignment.

Recipe = project-best P9 GNN (DANN-over-sources + GraphSAGE + hybrid features,
mean-pool, per-channel norm). Two modes, selected by --align:

  --align none   (default) : source-only training = the P17 DG lower bound  → probs_dg/
  --align coral|mmd        : add lambda * align(h_source, h_target_unlabeled) on the
                             graph embedding, using the target's UNLABELED train pool
                             (no target labels). DANN-over-sources stays on.   → probs_align/

Model selection stays on source-val; alignment is the single new lever vs P17.
Runs in its OWN subprocess with only gnn/ on sys.path.
Output: <out_dir>/gnn_<target>.npz  with arrays  probs [N,6] float32, labels [N] int64.
"""
import os, sys, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P17 = os.path.dirname(HERE)
GNN_DIR = os.path.join(P17, "gnn")
sys.path.insert(0, GNN_DIR)          # only the GNN codebase is importable here

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from utils.config import get_config
from utils.seed import set_seed
from data.daghar_loader import build_lodo_sensor_graphs, DAGHAR_DATASETS
from models.sensor_graph import SensorGraphModel
from models.da_sensor_graph import DomainAdversarialWrapper
from training.dann_trainer import DANNTrainer


def p9_config(data_path, epochs, log_every, transductive_norm=False,
              align_method="none", align_lambda=0.0, seed=42):
    cfg = get_config()
    if data_path:
        cfg["data_root"] = data_path
    cfg["seed"] = seed
    cfg["dann_enabled"] = True
    cfg["gnn_type"] = "sage"
    cfg["feature_mode"] = "hybrid"
    cfg["daghar_timesteps"] = 90
    cfg["learning_rate"] = 0.001
    cfg["dann_lambda_max"] = 1.0
    cfg["dann_schedule"] = "ganin"
    # P9 defaults (P11/P12 reverted): single encoder, mean pool, per-channel norm, no augment
    cfg["encoder_mode"] = "single"
    cfg["cnn_temporal_pool"] = "avg"
    cfg["normalize_mode"] = "per_channel"
    cfg["augment"] = False
    cfg["epochs"] = epochs
    cfg["log_every"] = log_every
    # Build the target-unlabeled adaptation pool (needed for alignment / plumbing).
    cfg["load_target_unlabeled"] = True
    # P18a (default off): fit z-norm on source-train ∪ target-unlabeled.
    cfg["normalize_include_target"] = transductive_norm
    # P18b: source↔target feature alignment.
    cfg["align_method"] = align_method
    cfg["align_lambda"] = align_lambda
    return cfg


def train_and_predict(target, cfg):
    device = torch.device(cfg["device"])
    set_seed(cfg["seed"])
    fmap = cfg["dataset_folder_names"]
    log_every = max(1, int(cfg.get("log_every", 5)))
    align_method = cfg.get("align_method", "none")
    align_lambda = float(cfg.get("align_lambda", 0.0))
    use_align = align_method not in (None, "none", "") and align_lambda > 0.0

    lodo = build_lodo_sensor_graphs(cfg["data_root"], target, config=cfg, folder_map=fmap)
    cfg["daghar_timesteps"] = lodo["node_feat_dim"]
    num_domains = lodo["num_domains"]
    n_tu = lodo.get("n_target_unlabeled", 0)
    used = f"ALIGN[{align_method} λ={align_lambda:g}]" if use_align else "NOT trained on"
    print(f"  [gnn:{target}] source-train={lodo['n_train']}  source-val={lodo['n_val']}  "
          f"target-test={lodo['n_test']}  target-unlabeled={n_tu} ({used})", flush=True)

    backbone = SensorGraphModel(cfg)
    model = DomainAdversarialWrapper(backbone, num_domains, cfg).to(device)

    epochs = cfg["epochs"]
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    trainer = DANNTrainer(model, optimizer, device,
                          lambda_max=cfg["dann_lambda_max"], schedule="ganin",
                          max_grad_norm=1.0, scheduler=scheduler, patience=cfg["patience"],
                          align_method=align_method if use_align else None,
                          align_lambda=align_lambda if use_align else 0.0)
    trainer.total_epochs = epochs

    bs = cfg["batch_size"]
    train_loader = DataLoader(lodo["train_graphs"], batch_size=bs, shuffle=True, drop_last=False)
    val_loader   = DataLoader(lodo["val_graphs"],   batch_size=bs, shuffle=False)
    test_loader  = DataLoader(lodo["test_graphs"],  batch_size=bs, shuffle=False)  # ORDER preserved
    target_loader = None
    if use_align:
        target_loader = DataLoader(lodo["target_unlabeled_graphs"], batch_size=bs,
                                   shuffle=True, drop_last=True)

    for epoch in range(1, epochs + 1):
        tr = trainer.train_epoch(train_loader, target_loader=target_loader)
        vl = trainer.validate(val_loader)
        improved = trainer.update_checkpoint(vl["accuracy"], epoch)
        if epoch == 1 or improved or epoch % log_every == 0 or epoch == epochs:
            amsg = f" | align {tr['align_loss']:.4f}" if use_align else ""
            print(f"    [gnn:{target}] epoch {epoch:3d} | "
                  f"act_loss {tr['activity_loss']:.4f} | dom_loss {tr['domain_loss']:.4f} | "
                  f"lambda {tr['lambda']:.3f}{amsg} | tr_acc {tr['accuracy']*100:5.1f}% | "
                  f"val_loss {vl['loss']:.4f} | val_acc {vl['accuracy']*100:5.1f}%"
                  + ("  *" if improved else ""), flush=True)
        if trainer.stopped_early:
            print(f"    [gnn:{target}] early stop at epoch {epoch} "
                  f"(best epoch {trainer.best_epoch}, val_acc {trainer.best_val_acc*100:.1f}%)",
                  flush=True)
            break
    trainer.restore_best()

    # Per-sample probabilities on the target test set, in test.csv order.
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model.predict(batch)              # [B, 6]
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch.y.cpu().numpy())
    P = np.concatenate(probs, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(np.int64)
    acc = float((P.argmax(1) == y).mean())
    print(f"  [gnn:{target}] TARGET-TEST acc = {acc*100:.2f}%  (N={len(y)})", flush=True)
    return P, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", default=None, help="defaults to results/probs_dg or probs_align")
    ap.add_argument("--targets", default="all", help="comma-separated, or 'all'")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=5, help="training-log cadence (epochs)")
    ap.add_argument("--transductive_norm", action="store_true",
                    help="P18a (reverted): fit z-norm on source-train ∪ target-unlabeled")
    ap.add_argument("--align", choices=["none", "coral", "mmd"], default="none",
                    help="P18b: source→target feature alignment method")
    ap.add_argument("--align_lambda", type=float, default=1.0,
                    help="weight on the alignment loss (only used if --align != none)")
    ap.add_argument("--seed", type=int, default=42, help="random seed (for seed-averaging)")
    args = ap.parse_args()

    use_align = args.align != "none" and args.align_lambda > 0.0
    mode = (f"align={args.align} λ={args.align_lambda:g}" if use_align
            else "source-only baseline (DG-norm)")
    default_dir = "probs_align" if use_align else "probs_dg"
    out_dir = args.out_dir or os.path.join(P17, "results", default_dir)
    os.makedirs(out_dir, exist_ok=True)
    targets = list(DAGHAR_DATASETS) if args.targets == "all" else args.targets.split(",")

    print(f"[GNN] P18b | mode={mode} | seed={args.seed} | P9 recipe | "
          f"device-data={args.data_path} | targets={targets} | out={out_dir}", flush=True)
    if use_align:
        print(f"[GNN] NOTE: {args.align.upper()} aligns source↔target-unlabeled on the graph "
              "embedding. No target labels; selection on source-val; DANN-over-sources kept.",
              flush=True)
    else:
        print("[GNN] NOTE: source-only = P17 DG lower bound (target-unlabeled loaded, unused).",
              flush=True)

    for t in targets:
        cfg_t = p9_config(args.data_path, args.epochs, args.log_every,
                          args.transductive_norm, args.align, args.align_lambda, args.seed)
        P, y = train_and_predict(t, cfg_t)
        out = os.path.join(out_dir, f"gnn_{t}.npz")
        np.savez(out, probs=P, labels=y)
        print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
