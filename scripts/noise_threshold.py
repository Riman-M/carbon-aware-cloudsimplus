"""Seed-noise threshold for the amended order criterion of Paper C (design note, 9 Dec 2026).

Decided after seeing the training results, before the eval split is opened.

In each training capacity run, for each power basis, class, network energy
and headroom 0.5 and unlimited, and for each of the four policy pairs, the
difference in net saving (% of baseline) between the two policies is taken on
each seed, and its sample standard deviation across the seeds. The threshold T
is twice the median of these standard deviations.

Writes noise-threshold.csv (T and how it was obtained) and
noise-threshold-cells.csv (every standard deviation) to --out.

Usage:
    python scripts\\noise_threshold.py --capacity results\\paper-c\\capacity-train-main
        results\\paper-c\\capacity-train-nobpat --out results\\paper-c\\noise-threshold-train
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from payback_offline import fail

PAIRS = [("p3", "p2"), ("p2", "all"), ("p3", "all"), ("oracle", "all")]
HEADROOMS = (0.5, float("inf"))
CELL = ["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]
EXPECTED_FILES = 24
EXPECTED_SEEDS = 5


def main():
    ap = argparse.ArgumentParser(description="Seed-noise threshold for the amended order criterion.")
    ap.add_argument("--capacity", required=True, nargs="+", help="folders with the training capacity runs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(f for d in args.capacity for f in glob.glob(os.path.join(d, "rq3-capacity-*-train.csv")))
    if len(files) != EXPECTED_FILES:
        fail(f"found {len(files)} training capacity files, expected {EXPECTED_FILES}")
    if os.path.exists(args.out):
        fail(f"{args.out} already exists; remove it first")

    rows = []
    for f in files:
        d = pd.read_csv(f)
        d = d[d["headroom"].isin(HEADROOMS)]
        w = d.pivot_table(index=CELL + ["seed"], columns="policy", values="net_pct_of_baseline", aggfunc="first")
        missing = {p for pair in PAIRS for p in pair} - set(w.columns)
        if missing:
            fail(f"{os.path.basename(f)} lacks policies {sorted(missing)}")
        for key, g in w.groupby(level=CELL):
            if len(g) != EXPECTED_SEEDS:
                fail(f"{os.path.basename(f)} {key}: {len(g)} seeds, expected {EXPECTED_SEEDS}")
            for a, b in PAIRS:
                diff = (g[a] - g[b]).to_numpy()
                if np.isnan(diff).any():
                    fail(f"{os.path.basename(f)} {key}: missing net saving for {a} or {b}")
                rows.append({"file": os.path.basename(f), **dict(zip(CELL, key)), "pair": f"{a} vs {b}",
                             "mean_diff_points": diff.mean(), "sd_diff_points": diff.std(ddof=1)})
    cells = pd.DataFrame(rows)
    med = cells["sd_diff_points"].median()
    T = 2 * med
    os.makedirs(args.out)
    cells.to_csv(os.path.join(args.out, "noise-threshold-cells.csv"), index=False, float_format="%.10g")
    pd.DataFrame([{"threshold_points": T, "median_sd_points": med, "n_sd": len(cells), "files": len(files),
                   "seeds": EXPECTED_SEEDS, "rule": "twice the median across-seed sd of the pair difference"}]
                 ).to_csv(os.path.join(args.out, "noise-threshold.csv"), index=False, float_format="%.10g")
    print(f"{len(cells)} standard deviations from {len(files)} files: median {med:.4f}, "
          f"quartiles {cells['sd_diff_points'].quantile(0.25):.4f} and {cells['sd_diff_points'].quantile(0.75):.4f} points")
    print(f"Noise threshold T = {T:.4f} points of baseline")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
