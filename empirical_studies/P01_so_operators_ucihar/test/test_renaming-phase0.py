"""
Phase 0 verification: confirm SP → RED rename is complete.
Run from project root:  python test/test_renaming-phase0.py
"""
import sys, os, glob, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = []
FAIL = []

def check(condition, msg):
    if condition:
        PASS.append(msg)
        print(f"  ✓  {msg}")
    else:
        FAIL.append(msg)
        print(f"  ✗  {msg}")

print("=" * 62)
print("Phase 0 — SP → RED rename verification")
print("=" * 62)

# 1. graph_red.py exists, graph_sp.py does not
check(os.path.exists("graphs/graph_red.py"),   "graphs/graph_red.py exists")
check(not os.path.exists("graphs/graph_sp.py"), "graphs/graph_sp.py removed")

# 2. GraphRED importable, GraphSP gone
from graphs.graph_red import GraphRED
check(True, "GraphRED importable from graphs.graph_red")
try:
    from graphs.graph_sp import GraphSP  # noqa: F401
    check(False, "graphs.graph_sp should NOT be importable")
except ImportError:
    check(True, "graphs.graph_sp correctly absent")

# 3. Config key
from utils.config import get_config
cfg = get_config()
check("red_drop_ratio" in cfg,    "config has 'red_drop_ratio' key")
check("sp_drop_ratio"  not in cfg, "config does NOT have old 'sp_drop_ratio' key")

# 4. graph_base_builder maps "red"
from graphs.graph_base_builder import GraphBaseBuilder
cfg2 = dict(cfg)
cfg2["graph_type"] = "red"
builder = GraphBaseBuilder(cfg2)
cls = builder._select_graph_class()
check(cls is GraphRED, "graph_base_builder maps 'red' → GraphRED")

# 5. run_experiment argparse accepts "red", rejects "sp"
result = subprocess.run(
    [sys.executable, "experiments/run_experiment.py", "--help"],
    capture_output=True, text=True
)
help_text = result.stdout + result.stderr
check("red" in help_text, "'red' appears in run_experiment --help choices")
sanitised = help_text.replace("drop", "").replace("gsp", "").replace("graph_type", "").replace("deploy", "")
check("'sp'" not in sanitised and '"sp"' not in sanitised,
      "'sp' (as technique) absent from run_experiment --help")

# 6. No residual SP tokens in any source file
py_files = glob.glob("**/*.py", recursive=True) + glob.glob("**/*.sh", recursive=True)
bad_files = []
for fpath in py_files:
    # Skip this test file itself, pycache, and results/
    if "test_renaming" in fpath or "test_phase0" in fpath:
        continue
    if "__pycache__" in fpath or fpath.startswith("results/"):
        continue
    if "gnn_har_env/" in fpath or "site-packages" in fpath:
        continue
    try:
        txt = open(fpath, encoding="utf-8").read()
    except (UnicodeDecodeError, IOError):
        continue
    hits = []
    for token in ["GraphSP", "graph_sp", "sp_drop_ratio", "Sensor Pruning"]:
        if token in txt:
            hits.append(token)
    # Check for "sp" as a standalone technique string value
    if '"sp"' in txt or "'sp'" in txt:
        hits.append('"sp"/"\'sp\'" value')
    if hits:
        bad_files.append(f"{fpath}: {hits}")

if bad_files:
    check(False, f"Residual SP references found in {len(bad_files)} file(s):")
    for entry in bad_files:
        print(f"       {entry}")
else:
    check(True, "No residual SP references in any source/script file")

# 7. JSON result files renamed correctly
check(os.path.exists("results/experiments/gcn_red.json"),
      "results/experiments/gcn_red.json exists")
check(not os.path.exists("results/experiments/gcn_sp.json"),
      "results/experiments/gcn_sp.json removed")
check(os.path.exists("results/training_curves/gcn_red_curves.json"),
      "results/training_curves/gcn_red_curves.json exists")
check(not os.path.exists("results/training_curves/gcn_sp_curves.json"),
      "results/training_curves/gcn_sp_curves.json removed")

import json
summary = json.load(open("results/summary/all_results.json"))
check("GCN-RED" in summary,    "all_results.json has 'GCN-RED' key")
check("GCN-SP"  not in summary, "all_results.json has no 'GCN-SP' key")

# Summary
print()
print("=" * 62)
print(f"  PASSED : {len(PASS)}")
print(f"  FAILED : {len(FAIL)}")
print("=" * 62)
if FAIL:
    print()
    print("  Failed checks:")
    for m in FAIL:
        print(f"    ✗  {m}")
    sys.exit(1)
else:
    print()
    print("  All checks passed — Phase 0 complete!")
    print("  Ready to proceed to Phase 1.")
