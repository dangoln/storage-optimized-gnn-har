"""Download the DAGHAR benchmark and lay it out where this repository expects it.

DAGHAR is published by its original authors and is not redistributed here.

    Napoli, O. et al. A benchmark for domain adaptation and generalization in
    smartphone-based human activity recognition. Scientific Data 11, 1192 (2024).
    Zenodo record: https://zenodo.org/records/11992126
    Source code:   https://github.com/H-IAAC/DAGHAR  (MIT)

The record is pinned to version 1, which is the version every result in this
repository was produced from. Later versions of the benchmark may differ.

Usage
-----
    python scripts/get_daghar.py                      # into <repo>/data/DAGHAR
    python scripts/get_daghar.py --dest /path         # somewhere else
    python scripts/get_daghar.py --check              # verify what is present
    python scripts/get_daghar.py --from-zip FILE.zip  # lay out a manual download
"""
import argparse
import os
import sys
import zipfile

RECORD = "11992126"                       # DAGHAR v1
ARCHIVE = "standardized_view.zip"         # 240.6 MB
RECORD_URL = f"https://zenodo.org/records/{RECORD}"
FILE_URL = f"{RECORD_URL}/files/{ARCHIVE}?download=1"
API_URL = f"https://zenodo.org/api/records/{RECORD}"

# Zenodo rejects the default client user agent with 403, so identify as a browser.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; DAGHAR-setup/1.0)"}

VIEW = "standardized_view"
DATASETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
SPLITS = ["train.csv", "validation.csv", "test.csv"]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MANUAL = f"""
Download it by hand instead — it is one file:

  1. open {RECORD_URL}
  2. download {ARCHIVE}
  3. run:  python scripts/get_daghar.py --from-zip /path/to/{ARCHIVE}

Or, if you already have the benchmark somewhere:

     export DATA_PATH=/path/to/DAGHAR/{VIEW}
"""


def key(name):
    """Normalised folder key: the published archive varies in case and separator
    ('RealWorld-Thigh', 'Realworld-thigh', 'RealWorld_thigh' all occur)."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def normalise(view_dir):
    """Rename the six dataset folders to the names the training code expects."""
    if not os.path.isdir(view_dir):
        return
    found = {key(n): n for n in os.listdir(view_dir)
             if os.path.isdir(os.path.join(view_dir, n))}
    for d in DATASETS:
        real = found.get(key(d))
        if real and real != d:
            src, dst = os.path.join(view_dir, real), os.path.join(view_dir, d)
            if not os.path.exists(dst):
                os.rename(src, dst)
                print(f"  renamed  {real}  ->  {d}")


def check(view_dir):
    """Report which of the six datasets are present and complete."""
    if not os.path.isdir(view_dir):
        print(f"not found: {view_dir}")
        return False
    actual = {key(n): n for n in os.listdir(view_dir)}      # case and separator vary
    ok = True
    for d in DATASETS:
        real = actual.get(key(d))
        if real is None:
            print(f"  MISSING  {d}"); ok = False; continue
        missing = [s for s in SPLITS if not os.path.isfile(os.path.join(view_dir, real, s))]
        if missing:
            print(f"  PARTIAL  {d}  (missing {', '.join(missing)})"); ok = False
        else:
            print(f"  OK       {d}" + ("" if real == d else f"  (on disk as '{real}')"))
    if ok:
        print(f"\nDAGHAR is ready at {view_dir}")
        print(f"If that is not the default location, set:  export DATA_PATH={view_dir}")
    else:
        print("\nDAGHAR is incomplete.")
        present = sorted(n for n in os.listdir(view_dir)
                         if os.path.isdir(os.path.join(view_dir, n)))
        print(f"folders actually present in {view_dir}:")
        for n in present:
            inner = sorted(os.listdir(os.path.join(view_dir, n)))[:6]
            print(f"  {n}/   contains: {', '.join(inner) if inner else '(empty)'}")
    return ok


def _holds_datasets(d):
    """True if this folder holds at least four of the six dataset folders."""
    if not os.path.isdir(d):
        return False
    present = {key(n) for n in os.listdir(d)}
    return sum(key(x) in present for x in DATASETS) >= 4


def extract(zip_path, dest):
    """Unpack the archive and return <dest>/standardized_view holding the six
    dataset folders. The published archive unpacks them directly into dest, so
    they are moved into the wrapper folder to give one stable DATA_PATH."""
    print(f"extracting {os.path.basename(zip_path)} ...")
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)

    view = os.path.join(dest, VIEW)
    if _holds_datasets(view):
        return view

    src = None
    if _holds_datasets(dest):
        src = dest
    else:
        for root, dirs, _ in os.walk(dest):
            for d in dirs:
                cand = os.path.join(root, d)
                if _holds_datasets(cand):
                    src = cand
                    break
            if src:
                break
    if src is None:
        return dest                       # nothing recognisable; check() reports it

    os.makedirs(view, exist_ok=True)
    moved = 0
    for n in list(os.listdir(src)):
        if key(n) in {key(x) for x in DATASETS}:
            target = os.path.join(view, n)
            if not os.path.exists(target):
                os.rename(os.path.join(src, n), target)
                moved += 1
    if moved:
        print(f"  arranged {moved} dataset folders under {VIEW}/")
    return view


def download(dest):
    """Fetch the archive straight from the record's file endpoint."""
    os.makedirs(dest, exist_ok=True)
    target = os.path.join(dest, ARCHIVE)
    if os.path.isfile(target):
        print(f"already downloaded: {target}")
        return target

    try:
        import requests
    except ImportError:
        print("the requests package is needed:  pip install requests")
        return None

    print(f"downloading {ARCHIVE} from {RECORD_URL} ...")
    try:
        with requests.get(FILE_URL, headers=HEADERS, stream=True, timeout=600,
                          allow_redirects=True) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with open(target, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = 100 * done / total
                        print(f"\r  {done/1e6:7.1f} / {total/1e6:.1f} MB  ({pct:5.1f}%)",
                              end="", flush=True)
            print()
    except Exception as e:
        print(f"\ndownload failed: {type(e).__name__}: {e}")
        if os.path.isfile(target):
            os.remove(target)
        return None
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.path.join(REPO_ROOT, "data", "DAGHAR"),
                    help="where to put the benchmark (default: <repo>/data/DAGHAR)")
    ap.add_argument("--check", action="store_true",
                    help="only verify what is already present, download nothing")
    ap.add_argument("--from-zip", dest="from_zip",
                    help=f"lay out a {ARCHIVE} that was downloaded by hand")
    args = ap.parse_args()

    view_dir = os.path.join(args.dest, VIEW)

    if args.check:
        return 0 if check(view_dir) else 1

    if args.from_zip:
        if not os.path.isfile(args.from_zip):
            print(f"no such file: {args.from_zip}")
            return 1
        view = extract(args.from_zip, args.dest)
        normalise(view)
        return 0 if check(view) else 1

    if os.path.isdir(view_dir):
        print(f"{VIEW} already present at {view_dir}\n")
        return 0 if check(view_dir) else 1

    archive = download(args.dest)
    if archive is None:
        print(MANUAL)
        return 1
    print()
    view = extract(archive, args.dest)
    normalise(view)
    return 0 if check(view) else 1


if __name__ == "__main__":
    sys.exit(main())
