"""
P14 — GNN side with extra Domain-Generalization regularizers:

  * SWAD / SWA : dense stochastic weight averaging. After a burn-in, snapshot the
                 model weights each epoch and average them; the averaged weights
                 are flatter-minimum and generalize better across domains. BN
                 running stats are recomputed on the SOURCE-TRAIN set for the
                 averaged weights (no target leakage).
  * MixStyle   : train-only feature-statistic mixing in the CNN encoder
                 (config flag, enabled with --mixstyle).

Trains once per LODO fold and dumps target-test probabilities for fusion:
  gnn_swadmix_<target>.npz   (SWAD [+MixStyle], whatever is enabled)

Both are pure domain generalization (no target data used in training/selection),
so results are directly comparable to the ~76% pure-DG fusion. Runs in its own
subprocess with only gnn/ on sys.path.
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


def p9_config(data_path, epochs, mixstyle):
    cfg = get_config()
    if data_path: cfg["data_root"] = data_path
    cfg.update(dict(dann_enabled=True, gnn_type="sage", feature_mode="hybrid",
                    daghar_timesteps=90, learning_rate=0.001, dann_lambda_max=1.0,
                    dann_schedule="ganin", encoder_mode="single",
                    cnn_temporal_pool="avg", normalize_mode="per_channel",
                    augment=False, epochs=epochs,
                    mixstyle=mixstyle, mixstyle_p=0.5, mixstyle_alpha=0.1))
    return cfg


def avg_into(swa, sd, n):
    """Running mean of state dicts over float tensors; copy others."""
    out = {}
    for k, v in sd.items():
        if swa is None:
            out[k] = v.clone().float() if v.is_floating_point() else v.clone()
        elif v.is_floating_point():
            out[k] = (swa[k] * n + v.float()) / (n + 1)
        else:
            out[k] = v.clone()
    return out


def bn_recalibrate(model, loader, device, passes=1):
    """Recompute BN running stats for the (averaged) weights using SOURCE-TRAIN data."""
    bns = [m for m in model.modules() if isinstance(m, BN_TYPES)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None
    model.eval()
    for bn in bns:
        bn.train()
    with torch.no_grad():
        for _ in range(passes):
            for batch in loader:
                model.predict(batch.to(device))
    model.eval()


def predict(model, loader, device):
    model.eval(); probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probs.append(F.softmax(model.predict(batch), dim=1).cpu().numpy())
            labels.append(batch.y.cpu().numpy())
    return np.concatenate(probs).astype(np.float32), np.concatenate(labels).astype(np.int64)


def train_swad(target, cfg, swa_start_frac=0.5):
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
                          schedule="ganin", max_grad_norm=1.0, scheduler=sched, patience=epochs)
    trainer.total_epochs = epochs
    tl = DataLoader(lodo["train_graphs"], batch_size=bs, shuffle=True)
    vl = DataLoader(lodo["val_graphs"], batch_size=bs, shuffle=False)
    te = DataLoader(lodo["test_graphs"], batch_size=bs, shuffle=False)
    bn_loader = DataLoader(lodo["train_graphs"], batch_size=bs, shuffle=False)

    swa_start = int(swa_start_frac * epochs)
    swa, n_avg = None, 0
    for ep in range(1, epochs + 1):
        tr = trainer.train_epoch(tl); vm = trainer.validate(vl)
        in_swa = ep >= swa_start
        if in_swa:                                # dense averaging over the back half
            swa = avg_into(swa, model.state_dict(), n_avg); n_avg += 1
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    [gnn:{target}] ep {ep:3d}/{epochs}  "
                  f"tr_acc={tr['accuracy']*100:5.1f}%  val_acc={vm['accuracy']*100:5.1f}%  "
                  f"lam={tr['lambda']:.2f}{'  [SWA avg]' if in_swa else ''}", flush=True)
    if swa is None:                               # safety: at least average final epoch
        swa = avg_into(None, model.state_dict(), 0); n_avg = 1
    model.load_state_dict(swa)
    bn_recalibrate(model, bn_loader, device)      # BN stats for the averaged weights (train data)
    return model, te, device, n_avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", default=os.path.join(P16A, "results", "probs"))
    ap.add_argument("--targets", default="all")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--mixstyle", action="store_true", help="enable MixStyle in the encoder")
    ap.add_argument("--swa_start_frac", type=float, default=0.5)
    ap.add_argument("--prefix", default="gnn_swadmix", help="npz filename prefix")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    targets = list(DAGHAR_DATASETS) if args.targets == "all" else args.targets.split(",")
    print(f"[GNN-DG] SWAD + MixStyle={args.mixstyle} | targets={targets}", flush=True)
    for t in targets:
        cfg = p9_config(args.data_path, args.epochs, args.mixstyle)
        model, te, device, n_avg = train_swad(t, cfg, args.swa_start_frac)
        P, y = predict(model, te, device)
        np.savez(os.path.join(args.out_dir, f"{args.prefix}_{t}.npz"), probs=P, labels=y)
        print(f"  [gnn:{t}] SWAD(avg {n_avg} epochs)+MixStyle={args.mixstyle}  "
              f"test acc = {(P.argmax(1)==y).mean()*100:.2f}%  (N={len(y)})", flush=True)


if __name__ == "__main__":
    main()
