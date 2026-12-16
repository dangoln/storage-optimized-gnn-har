"""
P15 (TTA) — GNN side WITH test-time adaptation.

Trains the P9 GNN once per LODO fold, then produces target-test probabilities
under several inference regimes and dumps each:

  gnn_dg_<target>.npz    no adaptation              (pure Domain Generalization)
  gnn_tta_<target>.npz   AdaBN  (BN stats recomputed on the unlabeled target)
  gnn_tent_<target>.npz  TENT   (entropy-min on BN affine params)   [if --tent]

IMPORTANT: AdaBN / TENT use the *unlabeled* target windows at inference. That is
test-time domain ADAPTATION, not domain generalization. The DG result
(gnn_dg) is the honest baseline; the adapted results must be reported as a
separate "with test-time adaptation" number.

Runs in its own subprocess with only gnn/ on sys.path.
"""
import os, sys, argparse, copy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P16A = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(P16A, "gnn"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch_geometric.loader import DataLoader

from utils.config import get_config
from utils.seed import set_seed
from data.daghar_loader import build_lodo_sensor_graphs, DAGHAR_DATASETS
from models.sensor_graph import SensorGraphModel
from models.da_sensor_graph import DomainAdversarialWrapper
from training.dann_trainer import DANNTrainer

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d)


def p9_config(data_path, epochs):
    cfg = get_config()
    if data_path: cfg["data_root"] = data_path
    cfg.update(dict(dann_enabled=True, gnn_type="sage", feature_mode="hybrid",
                    daghar_timesteps=90, learning_rate=0.001, dann_lambda_max=1.0,
                    dann_schedule="ganin", encoder_mode="single",
                    cnn_temporal_pool="avg", normalize_mode="per_channel",
                    augment=False, epochs=epochs))
    return cfg


def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probs.append(F.softmax(model.predict(batch), dim=1).cpu().numpy())
            labels.append(batch.y.cpu().numpy())
    return np.concatenate(probs).astype(np.float32), np.concatenate(labels).astype(np.int64)


def adabn(model, loader, device, passes=1):
    """Recompute BatchNorm running stats on the unlabeled target (AdaBN)."""
    m = copy.deepcopy(model)
    bns = [mod for mod in m.modules() if isinstance(mod, BN_TYPES)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None        # cumulative moving average over the target passes
    m.eval()
    for bn in bns:
        bn.train()                # only BN layers estimate target statistics
    with torch.no_grad():
        for _ in range(passes):
            for batch in loader:
                m.predict(batch.to(device))
    m.eval()
    return m


def tent(model, loader, device, steps=2, lr=1e-3):
    """TENT: minimise prediction entropy on the target, updating only BN affine params."""
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    params = []
    for mod in m.modules():
        if isinstance(mod, BN_TYPES):
            mod.train()
            if mod.affine:
                mod.weight.requires_grad_(True); mod.bias.requires_grad_(True)
                params += [mod.weight, mod.bias]
    opt = optim.Adam(params, lr=lr)
    for _ in range(steps):
        for batch in loader:
            batch = batch.to(device)
            logits = model_predict_with_grad(m, batch)
            p = torch.softmax(logits, dim=1)
            ent = -(p * torch.log(p + 1e-9)).sum(1).mean()
            opt.zero_grad(); ent.backward(); opt.step()
    m.eval()
    return m


def model_predict_with_grad(model, batch):
    # mirror DomainAdversarialWrapper.predict but keep grad for TENT
    h = model.backbone.get_graph_embedding(batch)
    return model.activity_classifier(h)


def train_fold(target, cfg):
    device = torch.device(cfg["device"]); set_seed(cfg["seed"])
    lodo = build_lodo_sensor_graphs(cfg["data_root"], target, config=cfg,
                                    folder_map=cfg["dataset_folder_names"])
    cfg["daghar_timesteps"] = lodo["node_feat_dim"]
    backbone = SensorGraphModel(cfg)
    model = DomainAdversarialWrapper(backbone, lodo["num_domains"], cfg).to(device)
    epochs = cfg["epochs"]; bs = cfg["batch_size"]
    opt = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    sched = lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    trainer = DANNTrainer(model, opt, device, lambda_max=cfg["dann_lambda_max"],
                          schedule="ganin", max_grad_norm=1.0, scheduler=sched, patience=cfg["patience"])
    trainer.total_epochs = epochs
    tl = DataLoader(lodo["train_graphs"], batch_size=bs, shuffle=True)
    vl = DataLoader(lodo["val_graphs"], batch_size=bs, shuffle=False)
    te = DataLoader(lodo["test_graphs"], batch_size=bs, shuffle=False)
    for ep in range(1, epochs + 1):
        trainer.train_epoch(tl); v = trainer.validate(vl); trainer.update_checkpoint(v["accuracy"], ep)
        if trainer.stopped_early: break
    trainer.restore_best()
    return model, te, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", default=os.path.join(P16A, "results", "probs"))
    ap.add_argument("--targets", default="all")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--tent", action="store_true", help="also produce a TENT variant")
    ap.add_argument("--adabn_passes", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    targets = list(DAGHAR_DATASETS) if args.targets == "all" else args.targets.split(",")
    print(f"[GNN-TTA] targets={targets} | tent={args.tent}", flush=True)

    for t in targets:
        cfg = p9_config(args.data_path, args.epochs)
        model, te, device = train_fold(t, cfg)

        Pdg, ydg = predict(model, te, device)
        np.savez(os.path.join(args.out_dir, f"gnn_dg_{t}.npz"), probs=Pdg, labels=ydg)
        a_dg = (Pdg.argmax(1) == ydg).mean()

        m_ab = adabn(model, te, device, passes=args.adabn_passes)
        Pab, yab = predict(m_ab, te, device)
        np.savez(os.path.join(args.out_dir, f"gnn_tta_{t}.npz"), probs=Pab, labels=yab)
        a_ab = (Pab.argmax(1) == yab).mean()

        msg = f"  [gnn:{t}] DG={a_dg*100:.2f}%  AdaBN={a_ab*100:.2f}%"
        if args.tent:
            m_tt = tent(model, te, device)
            Ptt, ytt = predict(m_tt, te, device)
            np.savez(os.path.join(args.out_dir, f"gnn_tent_{t}.npz"), probs=Ptt, labels=ytt)
            msg += f"  TENT={(Ptt.argmax(1)==ytt).mean()*100:.2f}%"
        print(msg + f"  (N={len(ydg)})", flush=True)


if __name__ == "__main__":
    main()
