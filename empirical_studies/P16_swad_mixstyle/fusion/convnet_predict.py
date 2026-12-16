"""
P16a — ConvNet side: train DeepConvLSTM per LODO fold (the run2_nohann frequency
recipe = the ~74% best replication) and dump per-sample target-test probabilities
+ labels (aligned to the target test.csv order) for fusion.

Recipe: frequency view, log magnitude, NO Hann window, val-accuracy model
selection (matches the ConvNet report's best run). Runs in its OWN subprocess
with only convnet/ on sys.path.

Output: <out_dir>/convnet_<target>.npz  with arrays  probs [N,6] float32, labels [N] int64.
"""
import os, sys, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P16A = os.path.dirname(HERE)
CN_DIR = os.path.join(P16A, "convnet")
sys.path.insert(0, CN_DIR)           # only the ConvNet codebase is importable here

import torch
from configs.config import get_config
from src.data.data_loader import build_lodo_fold
from src.models.deepconvlstm import build_model
from src.training.trainer import train_model
from src.utils.common import set_seed, get_device

# ConvNet internal dataset key  ->  canonical (GNN-style) name used for npz filenames
CANON = {
    "KuHar": "KuHar", "MotionSense": "MotionSense",
    "RealWorld_thigh": "RealWorld-Thigh", "RealWorld_waist": "RealWorld-Waist",
    "UCI": "UCI", "WISDM": "WISDM",
}


def best_config(data_path, epochs):
    cfg = get_config()
    if data_path:
        cfg.paths.data_path = data_path
    # run2_nohann (best, ~74%): frequency + log magnitude + no taper + val-acc selection
    cfg.data.input_view = "frequency"
    cfg.data.fft_magnitude = "log"
    cfg.data.fft_window = "none"
    cfg.data.fft_drop_dc = False
    cfg.data.normalize = "auto"          # -> zscore_feature for the frequency view
    cfg.train.model_selection_metric = "val_acc"
    cfg.train.max_epochs = epochs
    cfg.train.early_stopping_patience = 20
    cfg.train.seed = 42
    return cfg.sync()


def train_and_predict(target_key, cfg, device):
    set_seed(cfg.train.seed)
    train_loader, val_loader, test_loader, meta = build_lodo_fold(cfg, target_key)
    model = build_model(cfg.model).to(device)
    train_model(model, train_loader, val_loader, device, cfg.train,
                cfg.data.num_classes, log_prefix=f"    [cnn:{target_key}] ",
                verbose=True, log_every=5)

    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in test_loader:                       # shuffle=False -> test.csv order
            x = x.to(device)
            p = model.predict_proba(x).cpu().numpy()    # softmax [B, 6]
            probs.append(p)
            labels.append(y.numpy())
    P = np.concatenate(probs, axis=0).astype(np.float32)
    yv = np.concatenate(labels, axis=0).astype(np.int64)
    acc = float((P.argmax(1) == yv).mean())
    print(f"  [cnn:{target_key}] test acc = {acc*100:.2f}%  (N={len(yv)})", flush=True)
    return P, yv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", default=os.path.join(P16A, "results", "probs"))
    ap.add_argument("--targets", default="all", help="comma-separated canonical names, or 'all'")
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    cfg0 = best_config(args.data_path, args.epochs)
    keys = list(CANON.keys())
    if args.targets != "all":
        want = set(args.targets.split(","))
        keys = [k for k in keys if CANON[k] in want or k in want]
    print(f"[ConvNet] run2_nohann freq recipe | data={cfg0.paths.data_path} | "
          f"device={device} | seq_len={cfg0.model.window_size} | targets={[CANON[k] for k in keys]}", flush=True)

    for k in keys:
        cfg = best_config(args.data_path, args.epochs)   # fresh per fold
        P, y = train_and_predict(k, cfg, device)
        out = os.path.join(args.out_dir, f"convnet_{CANON[k]}.npz")
        np.savez(out, probs=P, labels=y)
        print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
