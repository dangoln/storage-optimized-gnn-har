"""
P23 — TEACHER: source-only run that dumps probabilities on the TARGET-UNLABELED
pool (the target's own train split, labels withheld). One teacher per seed,
shared by every student config — so the PL-config sweep retrains only students.

Output per fold (results/teacher/s<seed>/):
    tu_<target>.npz    probs [M,6] on target-unlabeled (ORDER preserved) +
                       true labels [M] (loaded for DIAGNOSTICS ONLY — never used
                       for training or selection; see PROTOCOL_DA_LODO.md)
    gnn_<target>.npz   teacher's target-TEST probs (sanity: ≈ P21 winner)
    teacher_val.json   {target: best source-val acc}

Transductive LODO-DA protocol: target-unlabeled is available; target labels are not.
"""
import os, json, argparse
import numpy as np
import torch

from p23.common import (P23, TARGETS, p23_config, train_model, predict,
                        build_lodo_sensor_graphs)
from utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--targets", default="all")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = os.path.join(P23, "results", "teacher", f"s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    targets = TARGETS if args.targets == "all" else args.targets.split(",")
    print(f"[TEACHER] P23 | P21-winner recipe, source-only | seed={args.seed} | "
          f"targets={targets} | out={out_dir}", flush=True)

    val_path = os.path.join(out_dir, "teacher_val.json")
    val_summary = json.load(open(val_path)) if os.path.isfile(val_path) else {}
    for t in targets:
        tu_out = os.path.join(out_dir, f"tu_{t}.npz")
        te_out = os.path.join(out_dir, f"gnn_{t}.npz")
        if os.path.isfile(tu_out) and os.path.isfile(te_out) and t in val_summary:
            print(f"  [teacher:{t}] already done — skipping (resumable)", flush=True)
            continue

        cfg = p23_config(args.data_path, args.epochs, args.log_every, args.seed)
        device = torch.device(cfg["device"])
        set_seed(cfg["seed"])
        lodo = build_lodo_sensor_graphs(cfg["data_root"], t, config=cfg,
                                        folder_map=cfg["dataset_folder_names"])
        cfg["daghar_timesteps"] = lodo["node_feat_dim"]
        print(f"  [teacher:{t}] source-train={lodo['n_train']}  source-val={lodo['n_val']}  "
              f"target-unlabeled={lodo['n_target_unlabeled']}  target-test={lodo['n_test']}",
              flush=True)

        model, best_val = train_model(f"teacher:{t}", cfg, lodo["train_graphs"],
                                      lodo["val_graphs"], lodo["num_domains"], device)

        # Target-unlabeled probs (for pseudo-labeling). True labels stored for
        # DIAGNOSTICS ONLY (PL precision logging) — never consumed in training.
        P_tu, y_tu = predict(model, lodo["target_unlabeled_graphs"], device, cfg["batch_size"])
        np.savez(tu_out, probs=P_tu, labels=y_tu)

        # Target-test probs (sanity reference ≈ P21 winner numbers).
        P_te, y_te = predict(model, lodo["test_graphs"], device, cfg["batch_size"])
        np.savez(te_out, probs=P_te, labels=y_te)
        acc = float((P_te.argmax(1) == y_te).mean())

        val_summary[t] = best_val
        json.dump(val_summary, open(val_path, "w"), indent=2)
        print(f"  [teacher:{t}] src-val {best_val*100:.2f}%  |  target-test {acc*100:.2f}%  "
              f"|  saved tu+test npz", flush=True)


if __name__ == "__main__":
    main()
