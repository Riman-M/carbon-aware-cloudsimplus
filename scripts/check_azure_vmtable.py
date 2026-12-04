"""Inspect the Azure 2019 VM table for Paper C.

Reports the memory and core bucket values, the trace window, and how VMs
alive at the start and at the end of the window appear. Prints plain text.

Usage:
    python check_azure_vmtable.py path/to/vmtable.csv.gz
    python check_azure_vmtable.py path/to/vmtable_with_header.csv --has-header

The released file has no header row. Pass --has-header for a copy that has
one; its first line is then skipped and the fixed column order below is used.
"""

import argparse

import numpy as np
import pandas as pd

COLUMNS = [
    "vm_id", "subscription_id", "deployment_id",
    "created", "deleted",
    "max_cpu", "avg_cpu", "p95_max_cpu",
    "category", "core_bucket", "memory_bucket",
]
TRACE_DAYS = 30
SECONDS_PER_DAY = 86400


def main(path, has_header):
    df = pd.read_csv(
        path, header=None, names=COLUMNS, skiprows=1 if has_header else 0,
        usecols=["created", "deleted", "category", "core_bucket", "memory_bucket"],
        dtype={"created": np.int64, "deleted": np.int64,
               "category": str, "core_bucket": str, "memory_bucket": str},
    )
    n = len(df)
    if n == 0:
        raise SystemExit("vmtable is empty")
    if df[["created", "deleted"]].isna().any().any():
        raise SystemExit("missing timestamps found")
    if (df["deleted"] < df["created"]).any():
        raise SystemExit("rows with deleted earlier than created found")

    print(f"VMs: {n:,}")

    print("\nMemory bucket (GB) values, raw strings, with share of VMs:")
    print(df["memory_bucket"].value_counts(normalize=True).mul(100).round(2).sort_index().to_string())
    print("\nCore bucket values, raw strings, with share of VMs:")
    print(df["core_bucket"].value_counts(normalize=True).mul(100).round(2).sort_index().to_string())
    print("\nCategory, share of VMs:")
    print(df["category"].value_counts(normalize=True).mul(100).round(2).to_string())

    t_min = int(df["created"].min())
    t_max = int(df["deleted"].max())
    print(f"\nEarliest created: {t_min} s; latest deleted: {t_max} s "
          f"({t_max / SECONDS_PER_DAY:.3f} days)")
    print(f"Expected window: {TRACE_DAYS * SECONDS_PER_DAY} s")
    off_grid = ((df["created"] % 300) != 0).sum() + ((df["deleted"] % 300) != 0).sum()
    print(f"Timestamps not on a 300 s grid: {off_grid:,}")

    left = df["created"] == t_min
    right = df["deleted"] == t_max
    print("\nVMs alive at the trace start (created at the earliest timestamp):")
    print(f"  {left.sum():,} ({100 * left.mean():.2f}%)")
    print("VMs alive at the trace end (deleted at the latest timestamp):")
    print(f"  {right.sum():,} ({100 * right.mean():.2f}%)")
    print("VMs alive across the whole window (both):")
    print(f"  {(left & right).sum():,} ({100 * (left & right).mean():.2f}%)")
    for label, mask in (("start", left), ("end", right)):
        near = df.loc[~mask, "created" if label == "start" else "deleted"]
        ref = t_min if label == "start" else t_max
        gap = (near - ref).abs().min()
        print(f"  Closest other timestamp to the {label} boundary: {gap} s away")

    life_h = (df["deleted"] - df["created"]) / 3600.0
    observed = ~left & ~right
    print("\nObserved lifetimes (neither boundary touched):")
    print(f"  VMs: {observed.sum():,}")
    for h in (1, 6, 24, 24 * 7):
        print(f"  share under {h} h: {100 * (life_h[observed] < h).mean():.2f}%")

    vm_hours = life_h.sum()
    print("\nShare of total VM-hours inside the window:")
    print(f"  fully observed VMs: {100 * life_h[observed].sum() / vm_hours:.2f}%")
    print(f"  alive at start only: {100 * life_h[left & ~right].sum() / vm_hours:.2f}%")
    print(f"  alive at end only: {100 * life_h[right & ~left].sum() / vm_hours:.2f}%")
    print(f"  alive throughout: {100 * life_h[left & right].sum() / vm_hours:.2f}%")

    print("\nShare alive at the end, by memory bucket:")
    print(df.groupby("memory_bucket")["deleted"].apply(lambda s: round(100 * (s == t_max).mean(), 2)).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the Azure 2019 VM table.")
    parser.add_argument("path", help="vmtable.csv.gz or an uncompressed copy")
    parser.add_argument("--has-header", action="store_true",
                        help="skip the first line, for copies with a header row")
    args = parser.parse_args()
    main(args.path, args.has_header)
