"""
P16a — GNN side: train the P9 model per LODO fold and dump per-sample target-test
probabilities + labels (aligned to the target test.csv order) for fusion.

Recipe = P9 project-best: DANN + GraphSAGE + hybrid features, mean-pool single
CNN encoder, per-channel normalization (the gnn/ defaults). Runs in its OWN
subprocess with only gnn/ on sys.path, so it never collides with the ConvNet code.

Output: <out_dir>/gnn_<target>.npz  with arrays  probs [N,6] float32, labels [N] int64.
"""
import os, sys, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P16A = os.path.dirname(HERE)
GNN_DIR = os.path.join(P16A, "gnn")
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


def p9_config(data_path, epochs):
    cfg = get_config()
    if data_path:
        cfg["data_root"] = data_path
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
    return cfg


def train_and_predict(target, cfg):
    device = torch.device(cfg["device"])
    set_seed(cfg["seed"])
    fmap = cfg["dataset_folder_names"]

    lodo = build_lodo_sensor_graphs(cfg["data_root"], target, config=cfg, folder_map=fmap)
    cfg["daghar_timesteps"] = lodo["node_feat_dim"]
    num_domains = lodo["num_domains"]

    backbone = SensorGraphModel(cfg)
    model = DomainAdversarialWrapper(backbone, num_domains, cfg).to(device)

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
        trainer.update_checkpoint(vl["accuracy"], epoch)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"    [gnn:{target}] epoch {epoch:3d}/{epochs}  tr_acc={tr['accuracy']*100:5.1f}%  "
                  f"val_acc={vl['accuracy']*100:5.1f}%", flush=True)
        if trainer.stopped_early:
            print(f"    [gnn:{target}] early stop at epoch {epoch}", flush=True)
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
    print(f"  [gnn:{target}] test acc = {acc*100:.2f}%  (N={len(y)})", flush=True)
    return P, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", default=os.path.join(P16A, "results", "probs"))
    ap.add_argument("--targets", default="all", help="comma-separated, or 'all'")
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    targets = list(DAGHAR_DATASETS) if args.targets == "all" else args.targets.split(",")
    cfg = p9_config(args.data_path, args.epochs)
    print(f"[GNN] P9 recipe | data={cfg['data_root']} | device={cfg['device']} | targets={targets}", flush=True)

    for t in targets:
        cfg_t = p9_config(args.data_path, args.epochs)   # fresh per fold
        P, y = train_and_predict(t, cfg_t)
        out = os.path.join(args.out_dir, f"gnn_{t}.npz")
        np.savez(out, probs=P, labels=y)
        print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
