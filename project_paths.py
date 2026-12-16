"""The one place where file paths for this repository are defined.

Every notebook and script in this repository resolves its paths through this
module. The repository root is detected from the location of this file, so the
folder can be renamed or moved anywhere without editing anything here.

The only path you may need to set is the location of the DAGHAR
``standardized_view`` folder. Three ways, in order of precedence:

1. set the ``DATA_PATH`` environment variable before importing this module;
2. run ``python scripts/get_daghar.py``, which downloads the benchmark into the
   default location below;
3. edit ``DEFAULT_DATA_PATH``.

Typical use in a notebook::

    import sys; sys.path.insert(0, REPO_ROOT)
    import project_paths as PP
    PP.activate("p21")        # "p21" | "p24" | "convnet_a" | "convnet_b"
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Folder that contains KuHar/, MotionSense/, RealWorld-Thigh/, RealWorld-Waist/,
# UCI/, WISDM/ — each with train.csv / validation.csv / test.csv.
DEFAULT_DATA_PATH = os.path.join(REPO_ROOT, "data", "DAGHAR", "standardized_view")
DATA_PATH = os.environ.get("DATA_PATH", DEFAULT_DATA_PATH)

C1_DIR = os.path.join(REPO_ROOT, "01_generalization_model")
C2_DIR = os.path.join(REPO_ROOT, "02_so_framework")
EMPIRICAL_DIR = os.path.join(REPO_ROOT, "empirical_studies")

# Contribution 1 — the final generalization model
P21_DIR       = os.path.join(C1_DIR, "P21_PearsonGraph")
P21_SWEEP     = os.path.join(P21_DIR, "results", "sweep")      # per-seed GNN + ConvNet probabilities
P21_SWEEP_CFG = os.path.join(P21_DIR, "results", "sweep_cfg")  # graph-configuration screening
P21_REPORT    = os.path.join(P21_DIR, "results", "p21_seed_report.json")

CONVNET_DIR   = os.path.join(C1_DIR, "ConvNet_Branch_Frozen")
CONVNET_A_DIR = os.path.join(CONVNET_DIR, "A_DeepConvLSTM_Reimplementation")
CONVNET_B_DIR = os.path.join(CONVNET_DIR, "B_Frozen_Predictions_P18b_SourceOnly")
CONVNET_FROZEN_SWEEP = os.path.join(CONVNET_B_DIR, "results", "sweep")
CONVNET_RERUN_SWEEP  = os.path.join(CONVNET_B_DIR, "results", "sweep_rerun")

# Contribution 2 — the storage optimization framework
P24_DIR         = os.path.join(C2_DIR, "P24_SO_Compression")
P24_RESULTS     = os.path.join(P24_DIR, "results")
P24_SEED_REPORT = os.path.join(P24_RESULTS, "p24_seed_report_5.json")
P24_PARETO_CSV  = os.path.join(P24_RESULTS, "p24_pareto_points.csv")

COMPONENTS = {
    "p21":       P21_DIR,
    "p24":       P24_DIR,
    "convnet_a": CONVNET_A_DIR,
    "convnet_b": CONVNET_B_DIR,
}

DATASETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]


def _key(name):
    """Normalised folder key: the published benchmark varies in case and
    separator ('RealWorld-Thigh', 'Realworld-thigh', 'RealWorld_thigh')."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _check_data(path):
    """True if all six DAGHAR dataset folders exist, however they are spelled."""
    if not os.path.isdir(path):
        return False, [f"folder not found: {path}"]
    present = {_key(n) for n in os.listdir(path)}
    missing = [d for d in DATASETS if _key(d) not in present]
    return (not missing), missing


def data_available():
    """True when the DAGHAR benchmark is present. Verification does not need it."""
    return _check_data(DATA_PATH)[0]


def activate(component, check_data=True, chdir=True):
    """Prepare the session for one component: environment, working directory, sys.path.

    Pass ``check_data=False`` for anything that only reads recorded results —
    verification never touches the benchmark.
    """
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {list(COMPONENTS)}")
    workdir = COMPONENTS[component]
    assert os.path.isdir(workdir), f"component folder missing: {workdir}"

    os.environ["DATA_PATH"] = DATA_PATH
    os.environ["PROJECT_PATH"] = workdir
    os.environ["REPO_ROOT"] = REPO_ROOT

    if check_data:
        ok, missing = _check_data(DATA_PATH)
        assert ok, (f"DAGHAR data not found or incomplete at DATA_PATH={DATA_PATH} "
                    f"(missing: {missing}). Run `python scripts/get_daghar.py`, or set "
                    f"os.environ['DATA_PATH'] before importing project_paths.")

    if chdir:
        os.chdir(workdir)
    if workdir not in sys.path:
        sys.path.insert(0, workdir)
    summary(component)
    return workdir


def summary(component=None):
    print("repository paths")
    print(f"  REPO_ROOT : {REPO_ROOT}")
    print(f"  DATA_PATH : {DATA_PATH}  ({'present' if data_available() else 'not present'})")
    if component:
        print(f"  component : {component} -> {COMPONENTS[component]}")
        print(f"  cwd       : {os.getcwd()}")


if __name__ == "__main__":
    summary()
    for k, v in COMPONENTS.items():
        print(f"  {k:10s}: {'OK      ' if os.path.isdir(v) else 'MISSING '}{v}")
