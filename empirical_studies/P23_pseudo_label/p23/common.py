"""
P23 — shared config + training loop for teacher and student runs.

Recipe = the locked P21 winner: DANN-over-sources + GraphSAGE + hybrid features
on per-window Pearson graphs (topk9, alpha0.5). DG-identical except that the
target-unlabeled pool is loaded (transductive LODO-DA plumbing, P17 protocol).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P23 = os.path.dirname(HERE)
GNN_DIR = os.path.join(P23, "gnn")
if GNN_DIR not in sys.path:
    sys.path.insert(0, GNN_DIR)

import numpy as np
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from utils.config import get_config
from utils.seed import set_seed
from data.daghar_loader import build_lodo_sensor_graphs, DAGHAR_DATASETS  # noqa: F401
from models.sensor_graph import SensorGraphModel
from models.da_sensor_graph import DomainAdversarialWrapper
from training.dann_trainer import DANNTrainer

TARGETS = list(DAGHAR_DATASETS)


def p23_config(data_path, epochs, log_every, seed):
    cfg = get_config()
    if data_path:
        cfg["data_root"] = data_path
    cfg["seed"] = seed
    # ── P9 recipe, frozen ────────────────────────────────────────────────────
    cfg["dann_enabled"] = True
    cfg["gnn_type"] = "sage"
    cfg["feature_mode"] = "hybrid"
    cfg["daghar_timesteps"] = 90
    cfg["learning_rate"] = 0.001
    cfg["dann_lambda_max"] = 1.0
    cfg["dann_schedule"] = "ganin"
    cfg["encoder_mode"] = "single"
    cfg["cnn_temporal_pool"] = "avg"
    cfg["normalize_mode"] = "per_channel"
    cfg["augment"] = False
    cfg["epochs"] = epochs
    cfg["log_every"] = log_every
    # ── P21 winner graph construction, frozen ────────────────────────────────
    cfg["edge_mode"] = "pearson"
    cfg["pearson_select"] = "topk"
    cfg["pearson_topk"] = 9
    cfg["pearson_alpha"] = 0.5
    cfg["pearson_tau"] = 0.3
    # ── P23: transductive LODO-DA — target-unlabeled pool IS loaded ──────────
    cfg["load_target_unlabeled"] = True
    cfg["normalize_include_target"] = False     # P18a stays reverted
    cfg["align_method"] = "none"
    cfg["align_lambda"] = 0.0
    return cfg


def train_model(tag, cfg, train_graphs, val_graphs, num_domains, device):
    """Train the P21-winner model on the given graphs; return the trained
    wrapper (best-val checkpoint restored) and its best source-val accuracy."""
    log_every = max(1, int(cfg.get("log_every", 10)))
    backbone = SensorGraphModel(cfg)
    model = DomainAdversarialWrapper(backbone, num_domains, cfg).to(device)

    epochs = cfg["epochs"]
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    trainer = DANNTrainer(model, optimizer, device,
                          lambda_max=cfg["dann_lambda_max"], schedule="ganin",
                          max_grad_norm=1.0, scheduler=scheduler,
                          patience=cfg["patience"])
    trainer.total_epochs = epochs

    bs = cfg["batch_size"]
    train_loader = DataLoader(train_graphs, batch_size=bs, shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_graphs,   batch_size=bs, shuffle=False)

    for epoch in range(1, epochs + 1):
        tr = trainer.train_epoch(train_loader)
        vl = trainer.validate(val_loader)
        improved = trainer.update_checkpoint(vl["accuracy"], epoch)
        if epoch == 1 or improved or epoch % log_every == 0 or epoch == epochs:
            print(f"    [{tag}] epoch {epoch:3d} | "
                  f"act_loss {tr['activity_loss']:.4f} | dom_loss {tr['domain_loss']:.4f} | "
                  f"lambda {tr['lambda']:.3f} | tr_acc {tr['accuracy']*100:5.1f}% | "
                  f"val_loss {vl['loss']:.4f} | val_acc {vl['accuracy']*100:5.1f}%"
                  + ("  *" if improved else ""), flush=True)
        if trainer.stopped_early:
            print(f"    [{tag}] early stop at epoch {epoch} "
                  f"(best epoch {trainer.best_epoch}, val_acc {trainer.best_val_acc*100:.1f}%)",
                  flush=True)
            break
    trainer.restore_best()
    return model, float(trainer.best_val_acc)


def predict(model, graphs, device, batch_size):
    """Softmax probs + labels for a list of graphs, ORDER PRESERVED."""
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model.predict(batch)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch.y.cpu().numpy())
    P = np.concatenate(probs, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(np.int64)
    return P, y
