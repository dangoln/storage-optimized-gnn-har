"""
P23 — STUDENT: retrain from scratch on source ∪ pseudo-labeled target.

Pseudo-label selection from the teacher's target-unlabeled probs:
  --tau        confidence threshold (max softmax prob >= tau)
  --balance    none   : take everything above tau
               median : per PREDICTED class, cap the count at the median of the
                        per-class above-tau counts (top-confidence first).
                        Guards against confident-but-wrong floods into classes
                        the target doesn't have (the WISDM 4-of-6-class trap).

Selected target windows enter the student's training set with:
  y      := pseudo-label  (teacher argmax — true labels NEVER read for training)
  domain := -100          (masked out of the DANN-over-sources domain loss)

Student is a FRESH model (reduces confirmation bias vs continued training).
Selection on source-val, as always.

Output per fold (<out_dir>/):
    gnn_<target>.npz       student target-TEST probs (for fusion/report)
    gnn_val_<target>.npz   student SOURCE-VAL probs (NEW — unlocks P24 learned fusion)
    val_summary.json       {target: best source-val acc} (config selection)
    pl_stats.json          coverage / per-class counts / DIAGNOSTIC precision
"""
import os, json, argparse
import numpy as np
import torch

from p23.common import (P23, TARGETS, p23_config, train_model, predict,
                        build_lodo_sensor_graphs)
from utils.seed import set_seed


def select_pseudo_labels(P_tu, tau, balance):
    """Return (indices, pseudo_labels) of the selected target-unlabeled windows."""
    conf = P_tu.max(axis=1)
    pred = P_tu.argmax(axis=1)
    above = np.where(conf >= tau)[0]
    if balance == "none" or len(above) == 0:
        return above, pred[above]
    # median balance: cap per predicted class at the median of per-class counts
    counts = {c: int((pred[above] == c).sum()) for c in np.unique(pred[above])}
    cap = int(np.median(list(counts.values())))
    cap = max(cap, 1)
    keep = []
    for c in counts:
        idx_c = above[pred[above] == c]
        idx_c = idx_c[np.argsort(-conf[idx_c])][:cap]     # top-confidence first
        keep.extend(idx_c.tolist())
    keep = np.array(sorted(keep), dtype=np.int64)
    return keep, pred[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--teacher_dir", default=None,
                    help="defaults to results/teacher/s<seed>")
    ap.add_argument("--targets", default="all")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--balance", choices=["none", "median"], default="median")
    args = ap.parse_args()

    teacher_dir = args.teacher_dir or os.path.join(P23, "results", "teacher", f"s{args.seed}")
    os.makedirs(args.out_dir, exist_ok=True)
    targets = TARGETS if args.targets == "all" else args.targets.split(",")
    print(f"[STUDENT] P23 | tau={args.tau} balance={args.balance} | seed={args.seed} | "
          f"teacher={teacher_dir} | out={args.out_dir}", flush=True)

    val_path = os.path.join(args.out_dir, "val_summary.json")
    pl_path = os.path.join(args.out_dir, "pl_stats.json")
    val_summary = json.load(open(val_path)) if os.path.isfile(val_path) else {}
    pl_stats = json.load(open(pl_path)) if os.path.isfile(pl_path) else {}

    for t in targets:
        out = os.path.join(args.out_dir, f"gnn_{t}.npz")
        if os.path.isfile(out) and t in val_summary:
            print(f"  [student:{t}] already done — skipping (resumable)", flush=True)
            continue
        tu_file = os.path.join(teacher_dir, f"tu_{t}.npz")
        if not os.path.isfile(tu_file):
            raise SystemExit(f"[student:{t}] missing teacher dump {tu_file} — "
                             f"run p23.teacher_predict --seed {args.seed} first.")

        cfg = p23_config(args.data_path, args.epochs, args.log_every, args.seed)
        device = torch.device(cfg["device"])
        set_seed(cfg["seed"])
        lodo = build_lodo_sensor_graphs(cfg["data_root"], t, config=cfg,
                                        folder_map=cfg["dataset_folder_names"])
        cfg["daghar_timesteps"] = lodo["node_feat_dim"]
        tu_graphs = lodo["target_unlabeled_graphs"]

        # ── pseudo-label selection ────────────────────────────────────────────
        Z = np.load(tu_file)
        P_tu, y_true = Z["probs"], Z["labels"]
        assert len(P_tu) == len(tu_graphs), \
            f"teacher dump ({len(P_tu)}) != target-unlabeled pool ({len(tu_graphs)})"
        # alignment check via the diagnostic labels stored in the graphs
        y_graphs = np.array([int(g.y.item()) for g in tu_graphs])
        assert np.array_equal(y_true, y_graphs), \
            f"[student:{t}] teacher dump is not aligned with the loaded pool"

        idx, pl = select_pseudo_labels(P_tu, args.tau, args.balance)
        coverage = len(idx) / len(P_tu)
        # DIAGNOSTIC ONLY: PL precision against withheld labels (logged, unused)
        precision = float((pl == y_true[idx]).mean()) if len(idx) else 0.0
        cls_counts = {int(c): int((pl == c).sum()) for c in np.unique(pl)} if len(idx) else {}
        print(f"  [student:{t}] pseudo-labels: {len(idx)}/{len(P_tu)} "
              f"({coverage*100:.1f}% coverage) | per-class {cls_counts} | "
              f"DIAGNOSTIC precision {precision*100:.1f}%", flush=True)
        pl_stats[t] = {"n_selected": int(len(idx)), "n_pool": int(len(P_tu)),
                       "coverage": coverage, "precision_diagnostic": precision,
                       "class_counts": cls_counts}
        json.dump(pl_stats, open(pl_path, "w"), indent=2)

        # ── build student training set: source ∪ PL-target ────────────────────
        pl_graphs = []
        for j, c in zip(idx, pl):
            g = tu_graphs[int(j)].clone()
            g.y = torch.tensor([int(c)], dtype=torch.long)            # pseudo-label
            g.domain = torch.tensor([-100], dtype=torch.long)         # masked in DANN
            pl_graphs.append(g)
        train_graphs = list(lodo["train_graphs"]) + pl_graphs
        print(f"  [student:{t}] train set: {lodo['n_train']} source + "
              f"{len(pl_graphs)} pseudo-labeled target = {len(train_graphs)}", flush=True)

        # ── train fresh student, predict ──────────────────────────────────────
        model, best_val = train_model(f"student:{t}", cfg, train_graphs,
                                      lodo["val_graphs"], lodo["num_domains"], device)

        P_te, y_te = predict(model, lodo["test_graphs"], device, cfg["batch_size"])
        np.savez(out, probs=P_te, labels=y_te)
        P_val, y_val = predict(model, lodo["val_graphs"], device, cfg["batch_size"])
        np.savez(os.path.join(args.out_dir, f"gnn_val_{t}.npz"), probs=P_val, labels=y_val)

        acc = float((P_te.argmax(1) == y_te).mean())
        val_summary[t] = best_val
        json.dump(val_summary, open(val_path, "w"), indent=2)
        print(f"  [student:{t}] src-val {best_val*100:.2f}%  |  "
              f"TARGET-TEST acc = {acc*100:.2f}%  (N={len(y_te)})", flush=True)


if __name__ == "__main__":
    main()
