"""RQ3 on the dynamic basis and across region sets and windows.

The main RQ3 tables of analyze_c.py pool the 360 cells on the attributed basis, and their
95% intervals cover only the five seeds. This script reads the same committed policy
files and writes two tables to results/paper-c/paper-<split>:
  table-rq3-bases-<split>.csv   each headline policy over the 360 cells on both bases
                                (mean, worst cell, share of cells losing, share of the
                                oracle's mean)
  table-rq3-spread-<split>.csv  P3 and the oracle for each of the six combinations of
                                region set and window, on both bases
Cells are seed means of (run, workload class, network energy), as in analyze_c.py.

Usage:
    python scripts\\rq3_spread.py --results results\\paper-c --split eval
"""

import argparse
import os

import pandas as pd

import analyze_c as A

POLICIES = {"Migrate all": ("all", "", "once", "not used"), "P2 (H = 24 h)": A.FROZEN_P2,
            "P3 (EV and q = 0.5)": A.FROZEN_P3, "Oracle": ("oracle", "", "recheck", "not used")}
SETS = {"pjm-ciso-erco-bpat": "four sites", "bpat-ciso-erco-fpl-isne-nyiso-pjm": "seven regions",
        "ciso-erco-fpl-isne-nyiso-pjm": "six regions"}
CELL = ["run", "workload_class", "e_net_kwh_per_gb"]


def main():
    ap = argparse.ArgumentParser(description="RQ3 on both bases and by region set and window.")
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    ap.add_argument("--split", choices=["train", "eval"], default="eval")
    args = ap.parse_args()
    out = os.path.join(args.results, f"paper-{args.split}")
    os.makedirs(out, exist_ok=True)
    manifest = []
    r = A.load(args.results, args.split, "policy", "rq3-policies", manifest)
    r = r[(r["group"] == "all") & (r["bandwidth_gbps"] == 1.0)].copy()
    r["variant"] = list(zip(r["policy"], r["parameter"], r["checks"], r["ci_knowledge"]))
    if set(r["regions"]) != set(SETS):
        A.fail(f"unexpected region sets {sorted(set(r['regions']))}")
    r["region_set"] = r["regions"].map(SETS)
    n_cells = A.EXPECTED_RUNS * len(A.CLASSES) * len(A.E_NET)
    bases, spread = [], []
    for basis in ("attributed", "dynamic"):
        b = r[r["power_basis"] == basis]
        cells = {}
        for name, key in POLICIES.items():
            c = b[b["variant"] == key].groupby(CELL + ["region_set", "window"])["net_pct_of_baseline"].mean()
            if len(c) != n_cells:
                A.fail(f"{basis}, {name}: {len(c)} cells, expected {n_cells}")
            cells[name] = c
        oracle = cells["Oracle"].mean()
        for name, c in cells.items():
            bases.append({"power_basis": basis, "policy": name, "cells": len(c), "mean_pct": c.mean(),
                          "worst_cell_pct": c.min(), "share_cells_losing": (c < 0).mean(),
                          "share_of_oracle_mean": c.mean() / oracle})
        p3 = cells["P3 (EV and q = 0.5)"].groupby(["region_set", "window"]).mean()
        orc = cells["Oracle"].groupby(["region_set", "window"]).mean()
        for (rs, w), v in p3.items():
            spread.append({"power_basis": basis, "region_set": rs, "window": w, "p3_mean_pct": v,
                           "oracle_mean_pct": orc[(rs, w)], "p3_share_of_oracle": v / orc[(rs, w)]})
    pd.DataFrame(bases).to_csv(os.path.join(out, f"table-rq3-bases-{args.split}.csv"), index=False)
    pd.DataFrame(spread).to_csv(os.path.join(out, f"table-rq3-spread-{args.split}.csv"), index=False)
    pd.DataFrame(manifest).drop_duplicates().to_csv(os.path.join(out, f"manifest-rq3-spread-{args.split}.csv"),
                                                    index=False)
    print(f"Read {len(pd.DataFrame(manifest).drop_duplicates())} policy files; wrote table-rq3-bases and "
          f"table-rq3-spread to {out}")


if __name__ == "__main__":
    main()
