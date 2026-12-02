#!/usr/bin/env python3
"""
Count, across every result file reported in the paper, the rows that fail the
placement or timing check and the reason each one fails.

A row fails when a VM ran outside its planned region, was never created, ran
late (finished more than 1 h after its planned finish), or left work
unfinished. Unfinished work planned to end after the 768 h window is a
fallback for a request that could not meet its deadline, which happens when
capacity is saturated. Unfinished work planned to end inside the window means
execution did not keep to the plan, and each such row is listed by name.

Writes results/exclusions-summary.csv (one row per results folder) and
results/exclusions-inside-window.csv (the rows of the second kind).

Usage (from the project root):
    python scripts/check_exclusions.py [DIR ...]
Default folders: results/subsets results/holdout-b results/holdout-c
results/r1 results/huawei results/fidelity results/bucket
"""
import glob
import sys
from pathlib import Path

import pandas as pd

WINDOW_H = 768
DEFAULT = ["results/subsets", "results/holdout-b", "results/holdout-c", "results/r1",
           "results/huawei", "results/fidelity", "results/bucket"]
NEEDED = {"placement_valid", "late_vms", "unfinished_planned_end_h", "misplaced_vms",
          "uncreated_vms", "policy", "total_capacity", "deadline_margin_h"}


def main():
    dirs = [Path(d) for d in (sys.argv[1:] or DEFAULT)]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        raise SystemExit(f"results folders not found: {missing}")

    summary, inside_rows = [], []
    for d in dirs:
        # Raw result files only. Tables, scores and the per-set summaries
        # written by the analysis scripts repeat rows of the raw files and
        # would be counted twice.
        files = sorted(p for p in glob.glob(str(d / "**" / "*seed*.csv"), recursive=True)
                       if not any(part in ("tables", "score") or part.startswith("summary")
                                  for part in Path(p).parts))
        rows = excluded = past = inside = late = misplaced = uncreated = 0
        used = 0
        for p in files:
            df = pd.read_csv(p)
            if "placement_valid" not in df.columns:
                continue  # workload copies, summaries and other non-result files
            lacking = NEEDED - set(df.columns)
            if lacking:
                raise SystemExit(f"{p}: missing columns {sorted(lacking)}")
            used += 1
            bad = df[~df.placement_valid.astype(bool) | (df.late_vms > 0)]
            rows += len(df)
            excluded += len(bad)
            late += int((df.late_vms > 0).sum())
            misplaced += int((df.misplaced_vms > 0).sum())
            uncreated += int((df.uncreated_vms > 0).sum())
            past += int((bad.unfinished_planned_end_h >= WINDOW_H).sum())
            ins = bad[(bad.unfinished_planned_end_h >= 0) & (bad.unfinished_planned_end_h < WINDOW_H)]
            inside += len(ins)
            for _, r in ins.iterrows():
                inside_rows.append({"file": p, "policy": r.policy,
                                    "total_capacity": r.total_capacity,
                                    "deadline_margin_h": r.deadline_margin_h,
                                    "unfinished_planned_end_h": r.unfinished_planned_end_h})
        if used == 0:
            raise SystemExit(f"{d}: no result files with a placement_valid column")
        other = excluded - past - inside
        summary.append({"folder": str(d), "files": used, "rows": rows, "excluded": excluded,
                        "planned_past_window": past, "unfinished_inside_window": inside,
                        "other_reason": other, "rows_with_late_vms": late,
                        "rows_with_misplaced_vms": misplaced, "rows_with_uncreated_vms": uncreated})

    s = pd.DataFrame(summary)
    total = s.drop(columns="folder").sum()
    s = pd.concat([s, pd.DataFrame([{"folder": "all", **total.to_dict()}])], ignore_index=True)
    print(s.to_string(index=False))
    s.to_csv("results/exclusions-summary.csv", index=False)
    pd.DataFrame(inside_rows, columns=["file", "policy", "total_capacity", "deadline_margin_h",
                                       "unfinished_planned_end_h"]) \
        .to_csv("results/exclusions-inside-window.csv", index=False)
    print("\nwrote results/exclusions-summary.csv and results/exclusions-inside-window.csv")
    if inside_rows:
        print("rows with work unfinished inside the window:")
        for r in inside_rows:
            print(f"  {r['file']}: {r['policy']} cap {r['total_capacity']} "
                  f"margin {r['deadline_margin_h']} planned end {r['unfinished_planned_end_h']:.0f} h")


if __name__ == "__main__":
    main()
