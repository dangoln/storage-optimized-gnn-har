#!/usr/bin/env python3
"""
Smoke Test — Phase B3
========================
Quick validation that frequency features + all 4 models work end-to-end
on a single LODO fold (target=UCI).

Run this BEFORE committing to the full 120-run experiment matrix.

Usage:
    python smoke_test_freq.py

Expected runtime: ~30-60 min on Colab T4 (4 models × 1 fold each)

Success criteria:
  - All 4 runs complete without errors
  - All 4 achieve > 40% accuracy (better than random = 20%)
  - At least one freq-domain run beats its time-domain counterpart
  - Training curves show convergence
"""

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.run_lodo import run_lodo


def main():
    target = "UCI"  # good default: 5 classes, moderate size
    models = ["gcn", "gat", "graphsage", "gin"]
    so = "baseline"

    print("=" * 70)
    print("  SMOKE TEST — Frequency-Domain Features")
    print("=" * 70)
    print(f"  Target:   {target}")
    print(f"  Models:   {models}")
    print(f"  SO:       {so}")
    print(f"  Features: freq (window=15)")
    print("=" * 70)
    print()

    results = {}
    total_start = time.time()

    for model in models:
        print(f"\n>>> Running {model.upper()} with freq features on {target}...")
        start = time.time()
        try:
            summary = run_lodo(
                model_type=model,
                so_type=so,
                targets=[target],
                feature_type="freq",
            )
            elapsed = time.time() - start
            if summary:
                acc = summary.get("accuracy_per_target", {}).get(target, "N/A")
                results[model] = {"status": "OK", "accuracy": acc, "time": elapsed}
                print(f"  ✓ {model.upper()} done: acc={acc}, time={elapsed:.0f}s")
            else:
                results[model] = {"status": "SKIPPED", "time": elapsed}
                print(f"  ⏭ {model.upper()} skipped (already exists)")
        except Exception as e:
            elapsed = time.time() - start
            results[model] = {"status": "FAILED", "error": str(e), "time": elapsed}
            print(f"  ✗ {model.upper()} FAILED: {e}")

    total_time = time.time() - total_start

    # Summary
    print()
    print("=" * 70)
    print("  SMOKE TEST RESULTS")
    print("=" * 70)
    for model, res in results.items():
        status = res["status"]
        if status == "OK":
            print(f"  {model:12s}  {status}  acc={res['accuracy']:.4f}  "
                  f"time={res['time']:.0f}s")
        elif status == "SKIPPED":
            print(f"  {model:12s}  {status}")
        else:
            print(f"  {model:12s}  {status}  error={res.get('error', '?')}")

    print(f"\n  Total time: {total_time/60:.1f} min")

    # Check success criteria
    ok_results = {k: v for k, v in results.items() if v["status"] == "OK"}
    if ok_results:
        all_above_40 = all(v["accuracy"] > 0.40 for v in ok_results.values())
        best_acc = max(v["accuracy"] for v in ok_results.values())
        print(f"\n  All > 40%: {'YES' if all_above_40 else 'NO'}")
        print(f"  Best accuracy: {best_acc:.4f}")
        if not all_above_40:
            print("  ⚠ WARNING: Some models below 40% — investigate before full run")
    else:
        print("\n  No new results (all skipped or failed)")

    print("=" * 70)


if __name__ == "__main__":
    main()
