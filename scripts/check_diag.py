#!/usr/bin/env python3
"""
Confirm that the diagnostic rerun (run_diag_unfinished.ps1) reproduces the
Huawei arm's WaitAwhile rows for seed 4 at 350 slots and a 48 h margin. A
diagnosis of a cell is only meaningful if the rerun is the same run.

Usage:
    python scripts/check_diag.py results/huawei/us_home_seed4.csv results/diag/huawei-seed4-home-350-48.csv
"""
import sys

import pandas as pd


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    old = pd.read_csv(sys.argv[1])
    old = old[(old.total_capacity == 350) & (old.deadline_margin_h == 48)
              & old.policy.str.startswith("time@")]
    new = pd.read_csv(sys.argv[2])
    cols = ["policy", "dynamic_gco2", "attributed_gco2", "cloudlets_finished",
            "unfinished_planned_end_h"]
    m = old[cols].merge(new[cols], on="policy", suffixes=("_old", "_new"))
    print(m.to_string(index=False))
    if len(m) != 7:
        raise SystemExit(f"expected 7 origins in both files, matched {len(m)}")
    same = ((m.dynamic_gco2_old - m.dynamic_gco2_new).abs() < 1e-6) & \
           (m.cloudlets_finished_old == m.cloudlets_finished_new)
    if not same.all():
        raise SystemExit("the rerun does not reproduce the Huawei arm; stop and investigate")
    print("rerun reproduces the Huawei arm")


if __name__ == "__main__":
    main()
