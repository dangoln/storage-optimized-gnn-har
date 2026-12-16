"""
Colab Setup Script — Sensor-Graph DAGHAR Project
==================================================
Run this cell first in your Colab notebook.

Usage:
    %cd /content/drive/MyDrive/Thesis/SO_Experiments/Project_DAGHAR_SensorGraph
    !python setup_colab.py
"""

import subprocess
import sys
import os


def install_deps():
    """Install PyG and dependencies."""
    print("Installing PyTorch Geometric dependencies...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "torch-geometric",
    ])
    print("Done.")


def verify_data():
    """Check that DAGHAR data is accessible."""
    from utils.config import get_config

    cfg = get_config()
    data_root = cfg["data_root"]
    fmap = cfg["dataset_folder_names"]

    print(f"\nChecking data at: {data_root}")
    if not os.path.isdir(data_root):
        print(f"  ❌ Data root not found: {data_root}")
        print("  Update DATA_ROOT in utils/config.py")
        return False

    from data.daghar_loader import _resolve_folder  # case-insensitive match

    all_ok = True
    for dataset, folder in fmap.items():
        real = _resolve_folder(data_root, folder)
        path = os.path.join(data_root, real)
        if os.path.isdir(path):
            splits = [f for f in os.listdir(path) if f.endswith('.csv')]
            note = "" if real == folder else f"  (matched '{real}')"
            print(f"  ✓ {dataset:18s} → {len(splits)} CSVs{note}")
        else:
            print(f"  ✗ {dataset:18s} → MISSING ({path})")
            all_ok = False

    return all_ok


def verify_imports():
    """Check that all required packages are importable."""
    print("\nVerifying imports...")
    try:
        import torch
        print(f"  ✓ torch {torch.__version__}")
        print(f"    CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"    GPU:  {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  ✗ torch not found")
        return False

    try:
        import torch_geometric
        print(f"  ✓ torch_geometric {torch_geometric.__version__}")
    except ImportError:
        print("  ✗ torch_geometric not found — run install_deps()")
        return False

    try:
        from models.sensor_graph import SensorGraphModel
        print("  ✓ SensorGraphModel importable")
    except ImportError as e:
        print(f"  ✗ SensorGraphModel import failed: {e}")
        return False

    return True


if __name__ == "__main__":
    install_deps()
    ok_imports = verify_imports()
    ok_data = verify_data()

    if ok_imports and ok_data:
        print("\n✅ Setup complete. Ready to run the smoke test:")
        print("   !python -m experiments.smoke_test --target WISDM --epochs 2")
    else:
        print("\n⚠️  Some checks failed. Fix issues above before proceeding.")
