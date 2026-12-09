"""Exploratory check of the CloudSim replay (Paper C): host-level net saving with ideal packing.

Written after the replay results were seen (9 Dec 2026), so it is exploratory.

The replay places pieces with CloudSim's best-fit policy and never moves them
again, so a VM that leaves a host leaves a hole that stays until a new VM
fills it. This script recomputes host-level carbon for the same pieces with
the opposite assumption: at every moment each region packs its load onto the
fewest hosts that hold its cores and memory (64 threads, 256 GB), and those
hosts share the load evenly. Power is the SPECpower curve at that load, as in
ReplayMeter. Nothing here uses CloudSim.

If host-level net saving with ideal packing is close to the planner's, the
gap between the planner and the best-fit replay comes from capacity left idle
at the source, not from the accounting.

Usage:
    python scripts\\ideal_packing_check.py --segments data\\replay-train
        --compare results\\paper-c\\replay-train\\replay-compare.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

from payback_offline import fail

WATTS = np.array([230, 244, 260, 273, 301, 340, 372, 385, 400, 416, 420.0])
HOST_PES, HOST_GB = 64, 256
ORDER_PAIRS = [("p3", "p2"), ("p2", "all"), ("p3", "all"), ("oracle", "all")]
CELL = ["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]


def watts(u):
    u = np.clip(u, 0, 1)
    pos = u * 10
    lo = np.minimum(np.floor(pos).astype(int), 9)
    return WATTS[lo] + (pos - lo) * (WATTS[lo + 1] - WATTS[lo])


def pieces(vms, seg, mfile):
    st, en = vms["start_h"].to_numpy() * 3600, vms["end_h"].to_numpy() * 3600
    load = (vms["vcpu"] * vms["avg_cpu"] / 100).to_numpy()
    home = pd.DataFrame({"reg": vms["home"], "s": st, "e": en.copy(), "c": vms["vcpu"], "m": vms["mem_gb"], "l": load})
    parts = [home]
    if mfile is not None:
        mg = pd.read_csv(os.path.join(seg, mfile))
        i = mg["vm"].to_numpy().astype(int)
        sw = np.minimum(mg["switch_h"].to_numpy() * 3600, en[i])
        home.loc[i, "e"] = sw
        k = sw < en[i]
        if k.any():   # a replay with no migration adds no destination pieces
            parts.append(pd.DataFrame({"reg": mg["dst"].to_numpy()[k], "s": sw[k], "e": en[i][k],
                                       "c": vms["vcpu"].to_numpy()[i][k], "m": vms["mem_gb"].to_numpy()[i][k],
                                       "l": load[i][k]}))
    p = pd.concat(parts, ignore_index=True)
    return p[p["e"] - p["s"] >= 1.0]   # as Replay.MIN_PIECE_S


def ideal(p, ci, regions, window_s):
    attr = dyn = 0.0
    hb = np.arange(0, int(np.ceil(window_s / 3600)) + 1) * 3600.0
    for r in regions:
        q = p[p["reg"] == r]
        t = np.r_[q["s"], q["e"], hb]
        z = np.zeros(len(hb))
        o = np.argsort(t, kind="stable")
        t = t[o]
        C = np.cumsum(np.r_[q["c"], -q["c"], z][o])[:-1]
        M = np.cumsum(np.r_[q["m"], -q["m"], z][o])[:-1]
        L = np.cumsum(np.r_[q["l"], -q["l"], z][o])[:-1]
        dt, t0 = np.diff(t), t[:-1]
        ok = (dt > 0) & (t0 < window_s) & (C > 1e-9)
        n = np.ceil(np.maximum(C[ok] / HOST_PES, M[ok] / HOST_GB) - 1e-9)
        w = n * watts(L[ok] / (HOST_PES * n))
        g = ci[r][(t0[ok] // 3600).astype(int)]
        attr += (w * dt[ok] * g).sum() / 3.6e9
        dyn += ((w - WATTS[0] * n) * dt[ok] * g).sum() / 3.6e9
    return {"attributed": attr, "dynamic": dyn}


def main():
    ap = argparse.ArgumentParser(description="Ideal-packing check of the CloudSim replay (exploratory).")
    ap.add_argument("--segments", required=True)
    ap.add_argument("--compare", required=True, help="replay-compare.csv from compare_replay.py")
    args = ap.parse_args()

    meta = pd.read_csv(os.path.join(args.segments, "meta.csv")).set_index("key")["value"]
    regions = meta["regions"].split(";")
    window_s = float(meta["window_h"]) * 3600
    vms = pd.read_csv(os.path.join(args.segments, "vms.csv"))
    cit = pd.read_csv(os.path.join(args.segments, "ci.csv"))
    ci = {r: cit[cit["region"] == r].sort_values("hour")["ci_gco2_per_kwh"].to_numpy() for r in regions}
    arms = pd.read_csv(os.path.join(args.segments, "arms.csv"))
    cmp_ = pd.read_csv(args.compare)
    if set(cmp_["arm"]) != set(arms["arm"]):
        fail("replay-compare.csv and arms.csv list different replays")

    base = ideal(pieces(vms, args.segments, None), ci, regions, window_s)
    rows = []
    for _, a in arms.iterrows():
        x = ideal(pieces(vms, args.segments, a["file"]), ci, regions, window_s)
        b = a["power_basis"]
        rows.append({"arm": a["arm"], "ideal_net_kg": base[b] - x[b] - a["migration_kg"]})
    d = cmp_.merge(pd.DataFrame(rows), on="arm")
    d["ideal_net_pct"] = 100 * d["ideal_net_kg"] / d["planner_baseline_kg"]
    d["ideal_gap_points"] = d["ideal_net_pct"] - d["planner_net_pct"]
    keep = ["arm"] + CELL + ["policy", "migrated", "planner_net_pct", "host_net_pct", "ideal_net_pct",
                             "gap_points", "ideal_gap_points"]
    out = os.path.join(os.path.dirname(os.path.abspath(args.compare)), "ideal-packing-check.csv")
    d[keep].sort_values(CELL + ["policy"]).to_csv(out, index=False, float_format="%.10g")

    order = []
    for key, g in d.groupby(CELL):
        g = g.set_index("policy")
        for a, b in ORDER_PAIRS:
            pdf = g.loc[a, "planner_net_pct"] - g.loc[b, "planner_net_pct"]
            idf = g.loc[a, "ideal_net_pct"] - g.loc[b, "ideal_net_pct"]
            order.append({**dict(zip(CELL, key)), "pair": f"{a} vs {b}", "planner_diff_points": pdf,
                          "ideal_diff_points": idf, "same_sign": np.sign(pdf) == np.sign(idf)})
    order = pd.DataFrame(order)
    order.to_csv(out.replace(".csv", "-order.csv"), index=False, float_format="%.10g")

    print(f"No migration: ideal packing {base['attributed']:.1f} kg attributed, {base['dynamic']:.1f} kg dynamic")
    for b in ("attributed", "dynamic"):
        g = d[d["power_basis"] == b]
        print(f"{b}: gap to planner, points. best fit: min {g['gap_points'].min():.2f}, median "
              f"{g['gap_points'].median():.2f}; ideal packing: min {g['ideal_gap_points'].min():.2f}, median "
              f"{g['ideal_gap_points'].median():.2f}, max {g['ideal_gap_points'].max():.2f}")
    print(f"Policy order with ideal packing: {int(order['same_sign'].sum())} of {len(order)} same sign")
    bad = order[~order["same_sign"]]
    if len(bad):
        print(bad.round(3).to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
