#!/usr/bin/env python3
"""
Descriptive statistics of the sampled workloads, written to a results file so
that every workload figure quoted in the manuscript has a file behind it.

For each workload file: number of VMs, mean concurrent load (VM-hours / 720),
mean and median lifetime, share of VMs lasting at most 6 h, and the hourly
load profile's peak, peak-to-mean ratio and weekly means, with every VM
started at its arrival hour.

Usage:
    python scripts/describe_workloads.py OUT.csv LABEL=FILE [LABEL=FILE ...]
    e.g. azure-seed1=data/wl_seed1/vm_requests.csv
"""
import sys

import numpy as np
import pandas as pd


def describe(label, path):
    w = pd.read_csv(path)
    c = np.zeros(720)
    for a, d in zip(w.arrival_h, w.duration_h):
        c[a:a + d] += 1
    weeks = [c[i * 168:(i + 1) * 168].mean() for i in range(4)]
    return {"workload": label, "vms": len(w), "mean_load": c.mean(),
            "mean_life_h": w.duration_h.mean(), "median_life_h": w.duration_h.median(),
            "share_le_6h": (w.duration_h <= 6).mean(), "peak_load": c.max(),
            "peak_to_mean": c.max() / c.mean(),
            **{f"week{i + 1}_mean_load": v for i, v in enumerate(weeks)}}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    rows = [describe(*arg.split("=", 1)) for arg in sys.argv[2:]]
    out = pd.DataFrame(rows)
    out.to_csv(sys.argv[1], index=False, float_format="%.3f")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
