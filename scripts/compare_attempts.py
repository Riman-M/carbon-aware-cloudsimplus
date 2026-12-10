"""Checks that every result file of an earlier, interrupted attempt is byte-identical to the
file of the same name written by the complete run.

The held-out runs are deterministic, so a rerun of the same frozen code on the same inputs
must reproduce the files the interrupted attempt wrote. Fails if a file is missing from the
complete run or differs from it.

Usage:
    python scripts\\compare_attempts.py --first results\\paper-c\\enet2021-eval-first-attempt\\offline-main
        --second results\\paper-c\\enet2021-eval-offline-main
"""

import argparse
import glob
import hashlib
import os

from payback_offline import fail


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Compare an interrupted attempt with the complete run.")
    ap.add_argument("--first", required=True, help="folder of the interrupted attempt")
    ap.add_argument("--second", required=True, help="folder of the complete run")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.first, "*.csv")))
    if not files:
        fail(f"no files in {args.first}")
    for f in files:
        g = os.path.join(args.second, os.path.basename(f))
        if not os.path.isfile(g):
            fail(f"{os.path.basename(f)} is missing from {args.second}")
        if digest(f) != digest(g):
            fail(f"{os.path.basename(f)} differs between the two attempts")
        print(f"  identical: {os.path.basename(f)}")
    print(f"All {len(files)} files of the first attempt are identical in the complete run.")


if __name__ == "__main__":
    main()
