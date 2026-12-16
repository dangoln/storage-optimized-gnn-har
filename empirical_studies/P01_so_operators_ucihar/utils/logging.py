import json
import os


def log_results(results, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)

    path = os.path.join(save_dir, filename)
    with open(path, "w") as f:
        json.dump(results, f, indent=4)
