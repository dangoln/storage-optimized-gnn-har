"""
P22 — GNN side: P21-winning graph construction (Pearson topk9 alpha0.5) with the
backbone switched between:

  --backbone sage     : GraphSAGE  (= Arm A control = the locked P21 winner)
  --backbone chebnet  : Residual ChebNet (NEW — the single P22 lever)
                        --K        Chebyshev order (receptive field)
                        --blocks   number of residual ChebConv blocks

ChebNet additionally consumes the blended |rho| scores as TRUE edge weights
(--edge_weights, on by default for chebnet); SAGE cannot use them (P21 finding).
Graph construction, DANN-over-sources, hybrid features, selection-on-source-val,
fusion and splits are all frozen at the P21 winner. DG protocol (no target data).

Output: <out_dir>/gnn_<target>.npz   probs [N,6], labels [N]
        <out_dir>/val_summary.json   {target: best source-val acc} (config selection)
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P22 = os.path.dirname(HERE)
GNN_DIR = os.path.join(P22, "gnn")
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
from models.res_chebnet import ResChebNetModel
from models.da_sensor_graph import DomainAdversarialWrapper
from training.dann_trainer import DANNTrainer


def p22_config(args):
    cfg = get_config()
    if args.data_path:
        cfg["data_root"] = args.data_path
    cfg["seed"] = args.seed
    # ── P9 recipe, frozen ─────────────────────────────────────────────────────
    cfg["dann_enabled"] = True
    cfg["feature_mode"] = "hybrid"
    cfg["daghar_timesteps"] = 90
    cfg["learning_rate"] = 0.001
    cfg["dann_lambda_max"] = 1.0
    cfg["dann_schedule"] = "ganin"
    cfg["encoder_mode"] = "single"
    cfg["cnn_temporal_pool"] = "avg"
    cfg["normalize_mode"] = "per_channel"
    cfg["augment"] = False
    cfg["epochs"] = args.epochs
    cfg["log_every"] = args.log_every
    # ── DG protocol: no target data ───────────────────────────────────────────
    cfg["load_target_unlabeled"] = False
    cfg["normalize_include_target"] = False
    cfg["align_method"] = "none"
    cfg["align_lambda"] = 0.0
    # ── P21 winner graph construction, frozen ─────────────────────────────────
    cfg["edge_mode"] = "pearson"
    cfg["pearson_select"] = "topk"
    cfg["pearson_topk"] = 9
    cfg["pearson_alpha"] = 0.5
    cfg["pearson_tau"] = 0.3          # unused with topk
    # ── P22: the ONE lever — backbone ─────────────────────────────────────────
    cfg["gnn_type"] = args.backbone   # "sage" | "chebnet"
    cfg["cheb_K"] = args.K
    cfg["cheb_blocks"] = args.blocks
    # |rho| scores as true edge weights — chebnet only (SAGE would ignore them)
    cfg["edge_weights"] = (args.backbone == "chebnet" and not args.no_edge_weights)
    return cfg


def make_backbone(cfg):
    if cfg["gnn_type"] == "chebnet":
        return ResChebNetModel(cfg)
    return SensorGraphModel(cfg)


def train_and_predict(target, cfg):
    device = torch.device(cfg["device"])
    set_seed(cfg["seed"])
    fmap = cfg["dataset_folder_names"]
    log_every = max(1, int(cfg.get("log_every", 5)))

    lodo = build_lodo_sensor_graphs(cfg["data_root"], target, config=cfg, folder_map=fmap)
    cfg["daghar_timesteps"] = lodo["node_feat_dim"]
    num_domains = lodo["num_domains"]
    bb = (f"chebnet(K={cfg['cheb_K']},blocks={cfg['cheb_blocks']},"
          f"weighted={cfg['edge_weights']})" if cfg["gnn_type"] == "chebnet" else "sage")
    print(f"  [gnn:{target}] source-train={lodo['n_train']}  source-val={lodo['n_val']}  "
          f"target-test={lodo['n_test']}  backbone={bb}", flush=True)

    backbone = make_backbone(cfg)
    model = DomainAdversarialWrapper(backbone, num_domains, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [gnn:{target}] trainable params: {n_params:,}", flush=True)

    epochs = cfg["epochs"]
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    trainer = DANNTrainer(model, optimizer, device,
                          lambda_max=cfg["dann_lambda_max"], schedule="ganin",
                          max_grad_norm=1.0, scheduler=scheduler, patience=cfg["patience"])
    trainer.total_epochs = epochs

    bs = cfg["batch_size"]
    train_loader = DataLoader(lodo["train_graphs"], batch_size=bs, shuffle=True, drop_last=False)
    val_loader   = DataLoader(lodo["val_graphs"],   batch_size=bs, shuffle=False)
    test_loader  = DataLoader(lodo["test_graphs"],  batch_size=bs, shuffle=False)  # ORDER preserved

    for epoch in range(1, epochs + 1):
        tr = trainer.train_epoch(train_loader)
        vl = trainer.validate(val_loader)
        improved = trainer.update_checkpoint(vl["accuracy"], epoch)
        if epoch == 1 or improved or epoch % log_every == 0 or epoch == epochs:
            print(f"    [gnn:{target}] epoch {epoch:3d} | "
                  f"act_loss {tr['activity_loss']:.4f} | dom_loss {tr['domain_loss']:.4f} | "
                  f"lambda {tr['lambda']:.3f} | tr_acc {tr['accuracy']*100:5.1f}% | "
                  f"val_loss {vl['loss']:.4f} | val_acc {vl['accuracy']*100:5.1f}%"
                  + ("  *" if improved else ""), flush=True)
        if trainer.stopped_early:
            print(f"    [gnn:{target}] early stop at epoch {epoch} "
                  f"(best epoch {trainer.best_epoch}, val_acc {trainer.best_val_acc*100:.1f}%)",
                  flush=True)
            break
    trainer.restore_best()
    best_val = float(trainer.best_val_acc)

    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model.predict(batch)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch.y.cpu().numpy())
    P = np.concatenate(probs, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(np.int64)
    acc = float((P.argmax(1) == y).mean())
    print(f"  [gnn:{target}] best source-val acc = {best_val*100:.2f}%  |  "
          f"TARGET-TEST acc = {acc*100:.2f}%  (N={len(y)})", flush=True)
    return P, y, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--targets", default="all", help="comma-separated, or 'all'")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone", choices=["sage", "chebnet"], default="chebnet")
    ap.add_argument("--K", type=int, default=3, help="Chebyshev order")
    ap.add_argument("--blocks", type=int, default=2, help="residual ChebConv blocks")
    ap.add_argument("--no_edge_weights", action="store_true",
                    help="ablation: chebnet on binary Pearson topology (no |rho| weights)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    targets = list(DAGHAR_DATASETS) if args.targets == "all" else args.targets.split(",")
    print(f"[GNN] P22 | backbone={args.backbone} K={args.K} blocks={args.blocks} "
          f"edge_weights={args.backbone == 'chebnet' and not args.no_edge_weights} | "
          f"graph=pearson topk9 a0.5 (P21 winner, frozen) | seed={args.seed} | "
          f"targets={targets} | out={args.out_dir}", flush=True)

    val_path = os.path.join(args.out_dir, "val_summary.json")
    val_summary = json.load(open(val_path)) if os.path.isfile(val_path) else {}
    for t in targets:
        out = os.path.join(args.out_dir, f"gnn_{t}.npz")
        if os.path.isfile(out) and t in val_summary:
            print(f"  [gnn:{t}] already done — skipping (resumable)", flush=True)
            continue
        cfg_t = p22_config(args)                       # fresh per fold
        P, y, best_val = train_and_predict(t, cfg_t)
        np.savez(out, probs=P, labels=y)
        val_summary[t] = best_val
        json.dump(val_summary, open(val_path, "w"), indent=2)
        print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
