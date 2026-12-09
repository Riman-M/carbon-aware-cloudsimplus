"""List the RQ4 consolidation runs of Paper C (fixed in the design note, 9 Dec 2026).

Writes rq4-runs.csv into the replay input folder (from make_segments.py):

  main, threshold 0.5   the no-migration replay for idle and specweb, and all
                        64 policy replays, each with its own class
  sensitivity, 0.3 and 0.7
                        the no-migration replay for idle and specweb, and P2
                        and P3 at headroom 0.5 on the attributed basis, both
                        classes, both network energies

Every run uses 1 Gbps, the RQ1 headline bandwidth. The traffic factor k of
each class comes from payback_offline.CLASSES (Liu et al.).

Usage:
    python scripts\\make_rq4_runs.py --segments data\\replay-train
"""

import argparse
import os

import pandas as pd

from payback_offline import CLASSES, fail

MAIN_THRESHOLD = 0.5
SENSITIVITY_THRESHOLDS = (0.3, 0.7)
BANDWIDTH_GBPS = 1.0
NONE_CLASSES = ("idle", "specweb")


def main():
    ap = argparse.ArgumentParser(description="List the RQ4 consolidation runs.")
    ap.add_argument("--segments", required=True)
    args = ap.parse_args()

    out = os.path.join(args.segments, "rq4-runs.csv")
    if os.path.exists(out):
        fail(f"{out} already exists; remove it first")
    arms = pd.read_csv(os.path.join(args.segments, "arms.csv"))
    if len(arms) != 64:
        fail(f"arms.csv lists {len(arms)} replays, expected 64")

    rows = []

    def add(base, cls, thr):
        if cls not in CLASSES:
            fail(f"unknown class {cls}")
        k = CLASSES[cls]["k"]
        if k < 1:
            fail(f"class {cls} has traffic factor {k} below 1")
        name = f"{'none-' + cls if base == 'none' else base}-c{thr:g}"
        rows.append({"run": name, "base_arm": base, "workload_class": cls, "k": k, "threshold": thr,
                     "bandwidth_gbps": BANDWIDTH_GBPS, "set": "main" if thr == MAIN_THRESHOLD else "sensitivity"})

    for cls in NONE_CLASSES:
        add("none", cls, MAIN_THRESHOLD)
    for _, a in arms.iterrows():
        add(a["arm"], a["workload_class"], MAIN_THRESHOLD)
    sens = arms[(arms["power_basis"] == "attributed") & (arms["headroom"] == 0.5) & arms["policy"].isin(["p2", "p3"])]
    if len(sens) != 8:
        fail(f"expected 8 sensitivity replays, found {len(sens)}")
    for thr in SENSITIVITY_THRESHOLDS:
        for cls in NONE_CLASSES:
            add("none", cls, thr)
        for _, a in sens.iterrows():
            add(a["arm"], a["workload_class"], thr)

    runs = pd.DataFrame(rows)
    if runs["run"].duplicated().any():
        fail("duplicate run names")
    runs.to_csv(out, index=False, float_format="%.10g")
    print(f"Wrote {out}: {len(runs)} runs ({(runs['set'] == 'main').sum()} main, "
          f"{(runs['set'] == 'sensitivity').sum()} sensitivity)")


if __name__ == "__main__":
    main()
