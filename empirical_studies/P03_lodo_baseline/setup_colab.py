"""
Colab Setup & Phase 1 Smoke Test Runner
=========================================
Paste the cells below into a Colab notebook in order.
This handles: Drive mount, dependency install, project setup, smoke test.
"""

# ═══════════════════════════════════════════════════════════════════════════
# CELL 1: Mount Google Drive
# ═══════════════════════════════════════════════════════════════════════════
# from google.colab import drive
# drive.mount('/content/drive')

# ═══════════════════════════════════════════════════════════════════════════
# CELL 2: Install dependencies
# ═══════════════════════════════════════════════════════════════════════════
# !pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# !pip install torch-geometric
# !pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
# !pip install scikit-learn pandas numpy scipy

# ═══════════════════════════════════════════════════════════════════════════
# CELL 3: Upload and unzip the project (adjust path if you placed it elsewhere)
# ═══════════════════════════════════════════════════════════════════════════
# import os
# PROJECT_ZIP = "/content/drive/My Drive/HAR-Datasets/DAGHAR/SO-in-GNN-HAR-DAGHAR.zip"
# !unzip -o "{PROJECT_ZIP}" -d /content/
# %cd /content/project

# ═══════════════════════════════════════════════════════════════════════════
# CELL 4: Verify DAGHAR data is accessible
# ═══════════════════════════════════════════════════════════════════════════
# !ls "/content/drive/My Drive/HAR-Datasets/DAGHAR/standardized_view/"
# Expected output: KuHar  MotionSense  Realworld-thigh  Realworld-upperarm
#                  Realworld-waist  UCI  WISDM

# ═══════════════════════════════════════════════════════════════════════════
# CELL 5: Run the Phase 1 smoke test (quick version, ~30 seconds)
# ═══════════════════════════════════════════════════════════════════════════
# !python tests/test_phase1_smoke.py --skip_slow

# ═══════════════════════════════════════════════════════════════════════════
# CELL 6: Run the full smoke test including graph construction (~3-5 min)
# ═══════════════════════════════════════════════════════════════════════════
# !python tests/test_phase1_smoke.py
