# metrics/metrics_primary.py

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


# -------------------------------------------------
# Performance Metrics
# -------------------------------------------------

def compute_performance_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    return {
        "accuracy": acc,
        "f1_macro": f1
    }


# -------------------------------------------------
# Storage Metrics
# -------------------------------------------------

def compute_storage_metrics(storage_stats, baseline_storage_stats):
    """
    storage_stats: dict from SO graph
    baseline_storage_stats: dict from baseline graph
    """

    gsp_so = storage_stats["gsp"]
    gsp_base = baseline_storage_stats["gsp"]

    srr = 1 - (gsp_so / gsp_base)

    return {
        "gsp": gsp_so,
        "srr": srr
    }


# -------------------------------------------------
# Tradeoff Metrics
# -------------------------------------------------

def compute_tradeoff_metrics(accuracy, srr):
    """
    TSC = Accuracy × SRR
    """

    tsc = accuracy * srr

    return {
        "tsc": tsc
    }


# -------------------------------------------------
# AUTSC (for multi-level compression experiments)
# -------------------------------------------------

def compute_autsc(srr_list, acc_list):
    """
    Computes area under Accuracy vs SRR curve.
    Uses trapezoidal rule.
    """

    # sort by SRR
    pairs = sorted(zip(srr_list, acc_list), key=lambda x: x[0])
    srr_sorted, acc_sorted = zip(*pairs)

    autsc = np.trapz(acc_sorted, srr_sorted)

    return autsc
