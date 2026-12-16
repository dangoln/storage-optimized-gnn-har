"""
P21b — STEP 0: offline swap check (CPU only, no training, ~5-10 min).

For every (alpha, k) config, measures how much the Pearson term actually changes
the graph relative to the fixed physical 9-edge prior, on every DAGHAR dataset and
split (train / validation / test), using exactly the raw windows and edge-selection
code the GNN training uses.

Reported per config (all datasets and splits pooled):
  % windows prior edge dropped : share of windows where at least one physical edge
                                 was replaced by a non-physical pair (Pearson overrode
                                 the prior)
  mean dropped                 : average number of physical edges dropped per window
  mean non-prior               : average number of non-physical edges per window
  % windows differ from sibling: share of windows whose edge set differs from a
                                 sibling config (decides whether topk9_a0.6 /
                                 topk12_a0.6 are worth training at all)

Output: results/p21b_swap_check.json  (+ a printed table)
Usage : python -m p21b.swap_check --data_path "$DATA_PATH"
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P21B = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(P21B, "gnn"))

from utils.config import get_config
from data.daghar_loader import load_daghar_dataset, DAGHAR_DATASETS
from data.pearson import pearson_abs_matrix, select_edges, PHYSICAL_PRIOR

sys.path.insert(0, P21B)
from p21b.configs import ALL, LOCKED

SPLITS = ["train", "validation", "test"]
SIBLINGS = {                      # config -> sibling it might duplicate
    "topk9_a0.6":  "topk9_a0.5",
    "topk12_a0.6": "topk12_a0.5",
    "topk9_a0.8":  "topk9_a0.5",
    "topk12_a0.8": "topk12_a0.5",
}


def stats_for(es_list):
    prior = PHYSICAL_PRIOR
    sets = [frozenset(es) for es in es_list]
    dropped = np.array([len(prior - s) for s in sets])
    nonprior = np.array([len(s - prior) for s in sets])
    # Pearson changes the topology vs the prior whenever a prior edge is dropped
    # (k<=9) or, for k>9, always chooses the extras -> we report both parts.
    return sets, {
        "windows": len(sets),
        "pct_windows_prior_edge_dropped": float((dropped > 0).mean() * 100),
        "mean_prior_edges_dropped": float(dropped.mean()),
        "mean_nonprior_edges": float(nonprior.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--out", default=os.path.join(P21B, "results", "p21b_swap_check.json"))
    args = ap.parse_args()
    cfg = get_config()
    root = args.data_path or cfg["data_root"]
    fmap = cfg["dataset_folder_names"]

    # Pool raw windows per dataset (all splits) -> |rho| once, reuse for all configs.
    R_by = {}
    for ds in DAGHAR_DATASETS:
        Rs = []
        for sp in SPLITS:
            X, _, _ = load_daghar_dataset(root, ds, split=sp, folder_map=fmap)
            Rs.append(pearson_abs_matrix(X))
        R_by[ds] = np.concatenate(Rs, axis=0)
        print(f"  loaded {ds:16s} {len(R_by[ds]):6d} windows (train+val+test)", flush=True)

    sets_by = {}          # (cfg, ds) -> list of frozensets
    out = {"definition": "per dataset, all splits pooled; prior = physical 9-edge graph",
           "configs": {}}
    for label, (k, a) in ALL.items():
        out["configs"][label] = {"topk": k, "alpha": a, "per_dataset": {}}
        for ds, R in R_by.items():
            es = select_edges(R, mode="topk", topk=k, alpha=a)
            sets, st = stats_for(es)
            sets_by[(label, ds)] = sets
            out["configs"][label]["per_dataset"][ds] = st
        pd_ = out["configs"][label]["per_dataset"]
        n = sum(v["windows"] for v in pd_.values())
        out["configs"][label]["overall"] = {
            key: float(sum(v[key] * v["windows"] for v in pd_.values()) / n)
            for key in ["pct_windows_prior_edge_dropped", "mean_prior_edges_dropped",
                        "mean_nonprior_edges"]}
        out["configs"][label]["overall"]["windows"] = n

    # Sibling difference: % windows whose edge SET differs from the sibling config.
    for label, sib in SIBLINGS.items():
        diff, n = 0, 0
        for ds in DAGHAR_DATASETS:
            a_, b_ = sets_by[(label, ds)], sets_by[(sib, ds)]
            diff += sum(x != y for x, y in zip(a_, b_)); n += len(a_)
        out["configs"][label]["pct_windows_differ_from"] = {sib: diff / n * 100}

    # Print
    print("\n" + "=" * 92)
    print("  P21b STEP 0 — how much does Pearson change the graph? (all datasets, all splits)")
    print("=" * 92)
    print(f"  {'config':13s} {'k':>3s} {'alpha':>6s} {'%win prior-edge dropped':>24s} "
          f"{'mean dropped':>13s} {'mean non-prior':>15s}  {'%win differ from sibling':>26s}")
    print("  " + "-" * 104)
    for label, c in out["configs"].items():
        o = c["overall"]
        sib = c.get("pct_windows_differ_from", {})
        sib_s = ", ".join(f"{s}: {v:5.2f}%" for s, v in sib.items()) if sib else ""
        tag = "  <- P21 locked" if label == LOCKED else ""
        print(f"  {label:13s} {c['topk']:3d} {c['alpha']:6.2f} "
              f"{o['pct_windows_prior_edge_dropped']:23.2f}% {o['mean_prior_edges_dropped']:13.2f} "
              f"{o['mean_nonprior_edges']:15.2f}  {sib_s:>26s}{tag}")
    print("\n  Reading it: a NEW config whose '%win differ from sibling' is below ~2% is")
    print("  effectively the same graph as its sibling -> the notebook skips training it.")
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
