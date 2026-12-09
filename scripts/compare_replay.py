"""Compare the CloudSim replay with the capacity planner (Paper C, host-level cross-check).

For every replay, the host-level net saving is the carbon of the replay with
no migration, minus the carbon of the policy's replay, minus the migration
carbon from the policy's migration file. It is set against the planner's net
saving for the same cell, both as % of the planner's baseline.

The check passes if the policy order is the same at host level as in the
planner in every cell: the sign of P3 minus P2, and of each gated policy
(P2, P3, hindsight-greedy) minus migrate-all. The size of the gap between the
two accountings is reported as found (design note, 8 Dec 2026).

With --noise-threshold (noise-threshold.csv from noise_threshold.py) the
amended criterion of 9 Dec 2026 is applied as well: only comparisons where the
planner's two policies differ by more than T points of baseline count, and
each counted comparison must keep the planner's sign.

Usage:
    python scripts\\compare_replay.py --segments results\\paper-c\\replay-train
        --replay results\\paper-c\\replay-train\\replay.csv [more part files]
"""

import argparse
import os

import numpy as np
import pandas as pd

from payback_offline import fail

CELL = ["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]
ORDER_PAIRS = [("p3", "p2"), ("p2", "all"), ("p3", "all"), ("oracle", "all")]


def main():
    ap = argparse.ArgumentParser(description="Compare the CloudSim replay with the capacity planner.")
    ap.add_argument("--segments", required=True, help="folder written by make_segments.py")
    ap.add_argument("--replay", required=True, nargs="+",
                    help="one or more CSV files written by ReplayRunner (parallel parts are read together)")
    ap.add_argument("--out", help="output CSV (default: replay-compare.csv beside the replay file)")
    ap.add_argument("--noise-threshold", help="noise-threshold.csv for the amended criterion")
    args = ap.parse_args()

    arms = pd.read_csv(os.path.join(args.segments, "arms.csv"))
    rep = pd.concat([pd.read_csv(f) for f in args.replay], ignore_index=True)
    if rep["arm"].duplicated().any():
        fail("a replay appears twice in the replay file")
    missing = set(arms["arm"]) - set(rep["arm"])
    if "none" not in set(rep["arm"]) or missing:
        fail(f"replays missing from the replay files: {sorted(missing | ({'none'} - set(rep['arm'])))}")
    none = rep.set_index("arm").loc["none"]
    if none["migrations"] != 0:
        fail("the replay with no migration has migrations")

    d = arms.merge(rep, on="arm", suffixes=("", "_replay"))
    if (d["migrated"] != d["migrations"]).any():
        fail("migration counts differ between arms.csv and the replay file")
    if (d["migration_kg"] - d["migration_kg_replay"]).abs().max() > 1e-6:
        fail("migration carbon differs between arms.csv and the replay file")
    use =np.where(d["power_basis"] == "attributed", "attributed_kg", "dynamic_kg")
    tick = np.where(d["power_basis"] == "attributed", "tick_attributed_kg", "tick_dynamic_kg")
    d["host_net_kg"] = [none[u] - r[u] - r["migration_kg"] for u, (_, r) in zip(use, d.iterrows())]
    d["tick_net_kg"] = [none[t] - r[t] - r["migration_kg"] for t, (_, r) in zip(tick, d.iterrows())]
    d["planner_net_pct"] = 100 * d["planner_net_kg"] / d["planner_baseline_kg"]
    d["host_net_pct"] = 100 * d["host_net_kg"] / d["planner_baseline_kg"]
    d["tick_net_pct"] = 100 * d["tick_net_kg"] / d["planner_baseline_kg"]
    d["gap_points"] = d["host_net_pct"] - d["planner_net_pct"]
    d["host_over_planner"] = d["host_net_kg"] / d["planner_net_kg"].where(d["planner_net_kg"] != 0)

    keep = ["arm"] + CELL + ["policy", "migrated", "migration_kg", "planner_baseline_kg", "planner_net_kg",
                             "host_net_kg", "tick_net_kg", "planner_net_pct", "host_net_pct", "tick_net_pct",
                             "gap_points", "host_over_planner", "pieces_created", "pieces_skipped",
                             "hosts_per_region", "peak_active_hosts", "max_start_lag_s", "max_end_lag_s"]
    out = d[keep].sort_values(CELL + ["policy"]).reset_index(drop=True)
    f = args.out or os.path.join(os.path.dirname(os.path.abspath(args.replay[0])), "replay-compare.csv")
    out.to_csv(f, index=False, float_format="%.10g")

    rows = []
    for key, g in out.groupby(CELL):
        g = g.set_index("policy")
        for a, b in ORDER_PAIRS:
            pd_ = g.loc[a, "planner_net_kg"] - g.loc[b, "planner_net_kg"]
            hd = g.loc[a, "host_net_kg"] - g.loc[b, "host_net_kg"]
            rows.append({**dict(zip(CELL, key)), "pair": f"{a} vs {b}", "planner_diff_kg": pd_, "host_diff_kg": hd,
                         "planner_diff_points": g.loc[a, "planner_net_pct"] - g.loc[b, "planner_net_pct"],
                         "host_diff_points": g.loc[a, "host_net_pct"] - g.loc[b, "host_net_pct"],
                         "same_sign": np.sign(pd_) == np.sign(hd)})
    order = pd.DataFrame(rows)
    T = None
    if args.noise_threshold:
        T = float(pd.read_csv(args.noise_threshold)["threshold_points"].iloc[0])
        order["counted_amended"] = order["planner_diff_points"].abs() > T
    fo = f.replace(".csv", "-order.csv")
    order.to_csv(fo, index=False, float_format="%.10g")

    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out[CELL + ["policy", "migrated", "planner_net_pct", "host_net_pct", "tick_net_pct",
                          "gap_points"]].round(3).to_string(index=False))
    n_bad = int((~order["same_sign"]).sum())
    print(f"\nPolicy order: {len(order) - n_bad} of {len(order)} comparisons have the same sign at host level.")
    if n_bad:
        print(order[~order["same_sign"]].round(4).to_string(index=False))
    if T is not None:
        c = order[order["counted_amended"]]
        nb = int((~c["same_sign"]).sum())
        print(f"Amended criterion (T = {T:.4f} points): {len(c)} of {len(order)} comparisons counted, "
              f"{len(c) - nb} keep the sign: {'MET' if nb == 0 else 'NOT MET'}"
              f" (dynamic {int(c[c['power_basis'] == 'dynamic']['same_sign'].sum())} of "
              f"{int((c['power_basis'] == 'dynamic').sum())}, attributed "
              f"{int(c[c['power_basis'] == 'attributed']['same_sign'].sum())} of "
              f"{int((c['power_basis'] == 'attributed').sum())})")
    print(f"Gap host minus planner, % points of baseline: min {out['gap_points'].min():.3f}, "
          f"median {out['gap_points'].median():.3f}, max {out['gap_points'].max():.3f}")
    print(f"Wrote {f} and {fo}")


if __name__ == "__main__":
    main()
