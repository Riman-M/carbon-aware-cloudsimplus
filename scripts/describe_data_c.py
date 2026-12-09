"""Descriptive statistics of the Paper C inputs, for the data section of the paper.

Reads the two VM traces and the CarbonCast files with the same loaders and
split rule as payback_offline.py, so every count matches what the analysis
used. Writes:

  data-summary-traces.csv   per trace and split: VMs, VMs with unknown age
                            (already running at the trace start), VMs and
                            VM-hours cut by the end of the split, median
                            lifetime of the VMs that end inside it, memory
                            size quartiles and, for Azure, the share of each
                            VM category
  data-summary-ci.csv       per window and region: mean, minimum and maximum
                            lifecycle carbon intensity over the trace window
  data-summary-cleanest.csv per window and region set: share of hours in
                            which each region is the cleanest of its set, and
                            the median gap between the mean of the other
                            regions and the cleanest

Usage:
    python scripts\\describe_data_c.py --vmtable data\\AzureVMTraces\\vmtable_with_header.csv --has-header
        --huawei data\\huawei\\Huawei-East-1.csv --carboncast-dir data\\carboncast
        --out results\\paper-c\\data-summary
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import payback_offline as po  # noqa: E402

WINDOWS = ("2021-01-04T00:00", "2021-07-05T00:00")
REGION_SETS = {
    "four sites": ["PJM", "CISO", "ERCO", "BPAT"],
    "seven regions": ["BPAT", "CISO", "ERCO", "FPL", "ISNE", "NYISO", "PJM"],
    "six regions without BPAT": ["CISO", "ERCO", "FPL", "ISNE", "NYISO", "PJM"],
}
ALL_REGIONS = ["BPAT", "CISO", "ERCO", "FPL", "ISNE", "NYISO", "PJM"]


def trace_rows(name, vms, split, has_category):
    life_h = vms["end_h"] - vms["start_h"]
    vm_h = life_h.sum()
    done = ~vms["censored"]
    row = {
        "trace": name, "split": split, "vms": len(vms),
        "unknown_age_vms": int((vms["created"] == 0).sum()),
        "unknown_age_vm_hours_pct": 100.0 * life_h[vms["created"] == 0].sum() / vm_h,
        "censored_vms_pct": 100.0 * vms["censored"].mean(),
        "censored_vm_hours_pct": 100.0 * life_h[vms["censored"]].sum() / vm_h,
        "vm_hours": vm_h,
        "median_life_h_ended": float(life_h[done].median()),
        "ended_under_1h_pct": 100.0 * (life_h[done] < 1.0).mean(),
        "mem_gb_p25": float(vms["mem_gb"].quantile(0.25)),
        "mem_gb_median": float(vms["mem_gb"].median()),
        "mem_gb_p75": float(vms["mem_gb"].quantile(0.75)),
        "mem_gb_max": float(vms["mem_gb"].max()),
        "mem_le_2gb_pct": 100.0 * (vms["mem_gb"] <= 2).mean(),
        "vcpu_median": float(vms["vcpu"].median()),
    }
    if has_category:
        for c in po.CATEGORIES:
            sel = vms["category"] == c
            row[f"{c.lower()}_vms_pct"] = 100.0 * sel.mean()
            row[f"{c.lower()}_vm_hours_pct"] = 100.0 * life_h[sel].sum() / vm_h
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vmtable", required=True)
    ap.add_argument("--has-header", action="store_true")
    ap.add_argument("--huawei", required=True)
    ap.add_argument("--carboncast-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    hours = {}
    for split in ("train", "eval"):
        vms, end_s = po.load_vms(args.vmtable, args.has_header, split)
        rows.append(trace_rows("Azure", vms, split, True))
        hours["Azure"] = int(np.ceil(end_s / 3600.0))
        vms, end_s = po.load_huawei(args.huawei, split, 50.0)
        rows.append(trace_rows("Huawei-East-1", vms, split, False))
        hours["Huawei-East-1"] = int(np.ceil(end_s / 3600.0))
    traces = pd.DataFrame(rows)
    traces.insert(2, "trace_hours", traces["trace"].map(hours))
    traces.to_csv(os.path.join(args.out, "data-summary-traces.csv"), index=False, float_format="%.4f")

    ci_rows, clean_rows = [], []
    n_hours = max(hours.values())
    for w in WINDOWS:
        start = pd.Timestamp(w)
        ci = po.load_ci(args.carboncast_dir, ALL_REGIONS, "lifecycle", start, n_hours)
        for i, r in enumerate(ALL_REGIONS):
            ci_rows.append({"window_start": w, "hours": n_hours, "region": r, "mean_ci": ci[i].mean(),
                            "min_ci": ci[i].min(), "max_ci": ci[i].max()})
        for set_name, regs in REGION_SETS.items():
            sub = ci[[ALL_REGIONS.index(r) for r in regs]]
            best = sub.argmin(axis=0)
            other_mean = (sub.sum(axis=0) - sub.min(axis=0)) / (len(regs) - 1)
            gap = other_mean - sub.min(axis=0)
            for j, r in enumerate(regs):
                clean_rows.append({"window_start": w, "region_set": set_name, "region": r,
                                   "cleanest_hours_pct": 100.0 * (best == j).mean(),
                                   "median_gap_other_mean_minus_cleanest": float(np.median(gap))})
    pd.DataFrame(ci_rows).to_csv(os.path.join(args.out, "data-summary-ci.csv"), index=False, float_format="%.4f")
    pd.DataFrame(clean_rows).to_csv(os.path.join(args.out, "data-summary-cleanest.csv"), index=False,
                                    float_format="%.4f")
    print(traces.T.to_string())
    print(f"Wrote data-summary-traces.csv, data-summary-ci.csv and data-summary-cleanest.csv to {args.out}")


if __name__ == "__main__":
    main()
