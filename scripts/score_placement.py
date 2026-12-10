"""Tables and hypothesis scores for the placement baseline (design note of 10 Dec 2026).

Reads the 24 placement files of one split (results/paper-c/placement-<split>-*)
and writes into results/paper-c/paper-<split>:
  table-placement-<basis>-<split>   saving against random placement with no
                                    migration, per region-set group, headroom,
                                    placement and migration rule
  table-placement-added-<split>     what each migration rule adds on top of
                                    carbon-aware placement, in points
  placement-hypotheses-<split>.csv  H5 to H7, one row per tested quantity
  manifest-placement-<split>.csv    each input file with its SHA-256

Conventions, as in analyze_c.py: a cell is one run, workload class and network
energy value, averaged over the 5 seeds; group means are means over cells, which
equal the mean over seeds of the per-seed means; intervals are 95% t intervals
over seeds. "With BPAT" pools the four-site and seven-region sets, "no BPAT" is
the six-region set. All savings are in percent of the emissions of random
placement with no migration (saving_pct_of_ref).

Hypotheses, recorded in the design note before any placement result, and scored
here as fixed on 10 Dec 2026, before the held-out run:
  H5  With BPAT, at each finite headroom (0.25, 0.5, 1) and on each power basis,
      over all cells: mean saving of carbon-aware placement alone >= 0.8 times
      the mean saving of P3 under random placement (which must be positive),
      and the mean that P3 adds on top of carbon-aware placement < 5 points.
      H5 holds if all six (basis, headroom) rows hold.
  H6  No BPAT, on each power basis and at 0 and at 0.004 kWh/GB, over all cells
      of the four headrooms: the mean that P3 adds on top of carbon-aware
      placement > 0, and its lowest cell >= -1 point. H6 holds if all four
      (basis, network energy) rows hold.
  H7  All three region sets, at 0.06 kWh/GB, on each power basis and at each
      headroom, over all cells: mean saving of migrate-all on top of
      carbon-aware placement < mean saving of carbon-aware placement alone.
      H7 holds if all eight (basis, headroom) rows hold.

Usage:
    python scripts\\score_placement.py --results results\\paper-c --split train
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from analyze_c import CLASSES, E_NET, SEEDS, fail, fmt, hashed_csv, pm, seed_ci, write_table

EXPECTED_RUNS = 24
HEADROOMS = (0.25, 0.5, 1.0, float("inf"))
FINITE = (0.25, 0.5, 1.0)
PLACEMENTS = ("random", "carbon")
POLICIES = ("none", "all", "p2", "p3", "oracle")
MIGRATING = ("all", "p2", "p3", "oracle")
BASES = ("attributed", "dynamic")
NAMES = {"none": "No migration", "all": "Migrate all", "p2": "P2 (H = 24 h)", "p3": "P3 (EV and q = 0.5)",
         "oracle": "Hindsight-greedy"}
PLACE_NAMES = {"random": "Random", "carbon": "Carbon-aware"}
CELL = ["run", "workload_class", "e_net_kwh_per_gb"]
KEY = ["run", "seed", "power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]
H5_SHARE = 0.8
H5_ADDED_MAX = 5.0
H6_WORST_MIN = -1.0
H6_E_NET = (0.0, 0.004)
H7_E_NET = 0.06
FILE = re.compile(r"^rq3-placement-(?P<workload>azure|huawei-cpu\d+)-(?P<regions>[a-z-]+?)-(?P<basis>lifecycle|direct)"
                  r"-(?P<date>\d{8})-n(?P<n>\d+)-(?P<split>train|eval)\.csv$")


def load(results, split, manifest):
    files = sorted(glob.glob(os.path.join(results, f"placement-{split}-*", f"rq3-placement-*-{split}.csv")))
    if len(files) != EXPECTED_RUNS:
        fail(f"placement: expected {EXPECTED_RUNS} files for split {split}, found {len(files)}")
    parts = []
    for f in files:
        m = FILE.match(os.path.basename(f))
        if not m:
            fail(f"unexpected file name {f}")
        d = hashed_csv(results, f, manifest)
        d["run"] = os.path.basename(f)
        d["set"] = "with BPAT" if "bpat" in m.group("regions").split("-") else "no BPAT"
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    if (set(d["placement"]) != set(PLACEMENTS) or set(d["policy"]) != set(POLICIES)
            or set(d["headroom"]) != set(HEADROOMS) or set(d["seed"]) != set(SEEDS)
            or set(d["workload_class"]) != set(CLASSES) or set(d["e_net_kwh_per_gb"]) != set(E_NET)
            or set(d["power_basis"]) != set(BASES)):
        fail("placement files do not hold the expected arms, headroom levels, seeds, classes and network levels")
    if d.duplicated(KEY + ["placement", "policy"]).any():
        fail("placement files hold duplicate rows")
    n_expected = EXPECTED_RUNS * len(SEEDS) * len(BASES) * len(CLASSES) * len(E_NET) * len(HEADROOMS) * 10
    if len(d) != n_expected:
        fail(f"placement files hold {len(d)} rows, expected {n_expected}")
    if d["saving_pct_of_ref"].isna().any():
        fail("missing savings in the placement files")
    return d


def wide_frame(d):
    """One row per seed and cell, one column per arm, plus what each rule adds on top of carbon placement."""
    w = d.pivot_table(index=KEY + ["set"], columns=["placement", "policy"], values="saving_pct_of_ref",
                      aggfunc="first")
    w.columns = [f"{p}_{q}" for p, q in w.columns]
    w = w.reset_index()
    if w.isna().any().any():
        fail("an arm is missing for some cell")
    for pol in MIGRATING:
        w[f"added_{pol}"] = w[f"carbon_{pol}"] - w["carbon_none"]
    return w


def saving_tables(d, out, split):
    d = d.assign(off_share=d["arrivals_off_first"] / d["vms"])
    group = ["set", "headroom", "placement", "policy"]
    rows = []
    for basis in BASES:
        b = d[d["power_basis"] == basis]
        ci = seed_ci(b, group, "saving_pct_of_ref").merge(seed_ci(b, group, "share_migrated"), on=group) \
            .merge(seed_ci(b, group, "off_share"), on=group)
        cells = b.groupby(group + CELL)["saving_pct_of_ref"].mean().reset_index()
        st = cells.groupby(group)["saving_pct_of_ref"].agg(
            worst_cell_pct="min", share_cells_losing=lambda x: (x < 0).mean(), cells="size").reset_index()
        t = ci.merge(st, on=group).assign(power_basis=basis)
        rows.append(t)
        t = t.assign(ks=t["set"].map({"with BPAT": 0, "no BPAT": 1}), kp=t["placement"].map(PLACEMENTS.index),
                     kq=t["policy"].map(POLICIES.index)).sort_values(["ks", "headroom", "kp", "kq"])
        show = pd.DataFrame({
            "Regions": t["set"],
            "Headroom": t["headroom"].map(lambda h: "unlimited" if np.isinf(h) else f"{h:g}"),
            "Placement": t["placement"].map(PLACE_NAMES),
            "Migration": t["policy"].map(NAMES),
            "Mean saving (%)": [pm(a, c, 2) for a, c in zip(t["saving_pct_of_ref_mean"], t["saving_pct_of_ref_ci95"])],
            "Worst cell (%)": t["worst_cell_pct"].map(lambda x: fmt(x, 2)),
            "Cells losing (%)": (100 * t["share_cells_losing"]).map(fmt),
            "VMs migrated (%)": (100 * t["share_migrated_mean"]).map(fmt),
            "Arrivals off first choice (%)": (100 * t["off_share_mean"]).map(fmt)})
        write_table(out, f"table-placement-{basis}-{split}", show, list(show.columns),
                    f"Placement and migration under finite capacity, {basis} power, 1 Gbps, {split} split. Saving in "
                    f"percent of the emissions of random placement with no migration over the life of every sampled "
                    f"VM; each region holds (1 + headroom) times its peak demand with every VM at its random home, and "
                    f"every VM present counts. Mean with 95\\% interval over 5 seeds; cell statistics use the seed "
                    f"mean of each cell (run, workload class, network energy). Added after the held-out results.",
                    f"tab:placement-{basis}-{split}")
    return pd.concat(rows, ignore_index=True)


def added_table(w, out, split):
    group = ["set", "power_basis", "headroom"]
    rows = []
    for pol in MIGRATING:
        col = f"added_{pol}"
        ci = seed_ci(w, group, col).rename(columns={f"{col}_mean": "added_mean", f"{col}_ci95": "added_ci95"})
        cells = w.groupby(group + CELL)[col].mean().reset_index()
        st = cells.groupby(group)[col].agg(worst_cell_pts="min", share_cells_below_zero=lambda x: (x < 0).mean()) \
            .reset_index()
        rows.append(ci.merge(st, on=group).assign(policy=pol))
    t = pd.concat(rows, ignore_index=True)
    t = t.assign(ks=t["set"].map({"with BPAT": 0, "no BPAT": 1}), kb=t["power_basis"].map(BASES.index),
                 kq=t["policy"].map(MIGRATING.index)).sort_values(["ks", "kb", "headroom", "kq"])
    show = pd.DataFrame({
        "Regions": t["set"], "Power": t["power_basis"],
        "Headroom": t["headroom"].map(lambda h: "unlimited" if np.isinf(h) else f"{h:g}"),
        "Migration": t["policy"].map(NAMES),
        "Added (points)": [pm(a, c, 2) for a, c in zip(t["added_mean"], t["added_ci95"])],
        "Worst cell (points)": t["worst_cell_pts"].map(lambda x: fmt(x, 2)),
        "Cells below zero (%)": (100 * t["share_cells_below_zero"]).map(fmt)})
    write_table(out, f"table-placement-added-{split}", show, list(show.columns),
                f"What each migration rule adds on top of carbon-aware placement, in points of the emissions of "
                f"random placement with no migration, 1 Gbps, {split} split. Mean with 95\\% interval over 5 seeds. "
                f"Added after the held-out results.", f"tab:placement-added-{split}")
    return t


def hypotheses(w):
    cells = w.groupby(["set", "power_basis", "headroom"] + CELL).mean(numeric_only=True).reset_index()
    rows = []
    with_bpat = cells[cells["set"] == "with BPAT"]
    for basis in BASES:
        for h in FINITE:
            c = with_bpat[(with_bpat["power_basis"] == basis) & (with_bpat["headroom"] == h)]
            a, b, added = c["carbon_none"].mean(), c["random_p3"].mean(), c["added_p3"].mean()
            share = a / b if b > 0 else np.nan
            rows.append({"hypothesis": "H5", "power_basis": basis, "headroom": h, "e_net_kwh_per_gb": "all",
                         "cells": len(c), "placement_alone_pct": a, "random_p3_pct": b, "share_of_random_p3": share,
                         "p3_added_pts": added,
                         "holds": bool(b > 0 and a >= H5_SHARE * b and added < H5_ADDED_MAX)})
    no_bpat = cells[cells["set"] == "no BPAT"]
    for basis in BASES:
        for e in H6_E_NET:
            c = no_bpat[(no_bpat["power_basis"] == basis) & (no_bpat["e_net_kwh_per_gb"] == e)]
            mean, worst = c["added_p3"].mean(), c["added_p3"].min()
            rows.append({"hypothesis": "H6", "power_basis": basis, "headroom": "all", "e_net_kwh_per_gb": e,
                         "cells": len(c), "p3_added_pts": mean, "p3_added_worst_cell_pts": worst,
                         "holds": bool(mean > 0 and worst >= H6_WORST_MIN)})
    for basis in BASES:
        for h in HEADROOMS:
            c = cells[(cells["power_basis"] == basis) & (cells["headroom"] == h) & (cells["e_net_kwh_per_gb"] == H7_E_NET)]
            a, m = c["carbon_none"].mean(), c["carbon_all"].mean()
            rows.append({"hypothesis": "H7", "power_basis": basis, "headroom": h, "e_net_kwh_per_gb": H7_E_NET,
                         "cells": len(c), "placement_alone_pct": a, "carbon_all_pct": m, "holds": bool(m < a)})
    t = pd.DataFrame(rows)
    expected = {"H5": (len(BASES) * len(FINITE), 16 * len(CLASSES) * len(E_NET)),
                "H6": (len(BASES) * len(H6_E_NET), 8 * len(CLASSES) * len(HEADROOMS)),
                "H7": (len(BASES) * len(HEADROOMS), EXPECTED_RUNS * len(CLASSES))}
    for hyp, (n_rows, n_cells) in expected.items():
        s = t[t["hypothesis"] == hyp]
        if len(s) != n_rows or (s["cells"] != n_cells).any():
            fail(f"{hyp}: expected {n_rows} rows of {n_cells} cells each")
    return t


def main():
    ap = argparse.ArgumentParser(description="Placement baseline tables and H5 to H7.")
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    ap.add_argument("--split", choices=["train", "eval"], default="eval")
    args = ap.parse_args()

    out = os.path.join(args.results, f"paper-{args.split}")
    os.makedirs(out, exist_ok=True)
    manifest = []
    d = load(args.results, args.split, manifest)
    w = wide_frame(d)
    saving_tables(d, out, args.split)
    added_table(w, out, args.split)
    hyp = hypotheses(w)
    hyp.to_csv(os.path.join(out, f"placement-hypotheses-{args.split}.csv"), index=False)
    pd.DataFrame(manifest).drop_duplicates().to_csv(os.path.join(out, f"manifest-placement-{args.split}.csv"),
                                                    index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(hyp.round(3).to_string(index=False))
    for h, g in hyp.groupby("hypothesis"):
        print(f"{h}: {'holds' if g['holds'].all() else 'does not hold'} ({int(g['holds'].sum())} of {len(g)} rows)")
    print(f"Wrote placement tables and hypotheses to {out}")


if __name__ == "__main__":
    main()
