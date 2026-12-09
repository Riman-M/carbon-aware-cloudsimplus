"""Check the host simulator against the CloudSim replay (Paper C, RQ4).

Pass mark, set in the design note on 9 Dec 2026 before the simulator was run:
with consolidation off, for every one of the 65 replays, attributed and dynamic
carbon within 0.5% of CloudSim, and every one of the 64 policy-order
comparisons with the same sign as CloudSim's host level.

Writes hostsim-validate-check.csv beside the simulator's file and exits with
status 1 if the pass mark is not met.

Usage:
    python scripts\\check_hostsim.py --segments data\\replay-train
        --hostsim results\\paper-c\\rq4-train\\hostsim-validate.csv
        --replay results\\paper-c\\replay-train\\replay.csv results\\paper-c\\replay-train\\parts\\part-1.csv ...
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

from payback_offline import fail

TOLERANCE = 0.005
CELL = ["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]
ORDER_PAIRS = [("p3", "p2"), ("p2", "all"), ("p3", "all"), ("oracle", "all")]


def host_net(arms, carbon):
    none = carbon.loc["none"]
    col = np.where(arms["power_basis"] == "attributed", "attributed_kg", "dynamic_kg")
    return pd.Series([none[c] - carbon.loc[a, c] - m for a, c, m in zip(arms["arm"], col, arms["migration_kg"])],
                     index=arms["arm"])


def main():
    ap = argparse.ArgumentParser(description="Check the host simulator against the CloudSim replay.")
    ap.add_argument("--segments", required=True)
    ap.add_argument("--hostsim", required=True, help="CSV from HostSimRunner validate")
    ap.add_argument("--replay", required=True, nargs="+", help="CloudSim replay CSV files (replay.csv and parts)")
    args = ap.parse_args()

    arms = pd.read_csv(os.path.join(args.segments, "arms.csv"))
    hs = pd.read_csv(args.hostsim).set_index("arm")
    cs = pd.concat([pd.read_csv(f) for f in args.replay], ignore_index=True)
    if cs["arm"].duplicated().any():
        fail("a replay appears twice in the CloudSim files")
    cs = cs.set_index("arm")
    want = set(arms["arm"]) | {"none"}
    if set(hs.index) != want or set(cs.index) != want:
        fail("the simulator and CloudSim files must both hold the 65 replays of arms.csv and 'none'")

    d = pd.DataFrame(index=sorted(want))
    for c in ("attributed_kg", "dynamic_kg", "active_host_hours", "peak_active_hosts", "pieces_created"):
        d[f"{c}_hostsim"] = hs[c]
        d[f"{c}_cloudsim"] = cs[c]
    for c in ("attributed_kg", "dynamic_kg"):
        d[f"{c}_rel_diff"] = (d[f"{c}_hostsim"] - d[f"{c}_cloudsim"]) / d[f"{c}_cloudsim"]
    d["within_tolerance"] = (d["attributed_kg_rel_diff"].abs() <= TOLERANCE) & (d["dynamic_kg_rel_diff"].abs() <= TOLERANCE)

    nh, nc = host_net(arms, hs), host_net(arms, cs)
    a = arms.set_index("arm").assign(net_hostsim=nh, net_cloudsim=nc)
    same = total = 0
    for _, g in a.groupby(CELL):
        g = g.set_index("policy")
        for x, y in ORDER_PAIRS:
            total += 1
            same += int(np.sign(g.loc[x, "net_hostsim"] - g.loc[y, "net_hostsim"])
                        == np.sign(g.loc[x, "net_cloudsim"] - g.loc[y, "net_cloudsim"]))

    out = os.path.join(os.path.dirname(os.path.abspath(args.hostsim)), "hostsim-validate-check.csv")
    d.rename_axis("arm").to_csv(out, float_format="%.10g")
    ok = bool(d["within_tolerance"].all()) and same == total
    print(f"Carbon within {TOLERANCE:.1%} of CloudSim: {int(d['within_tolerance'].sum())} of {len(d)} replays "
          f"(largest difference: attributed {d['attributed_kg_rel_diff'].abs().max():.2e}, "
          f"dynamic {d['dynamic_kg_rel_diff'].abs().max():.2e})")
    print(f"Peak active hosts equal to CloudSim: {int((d['peak_active_hosts_hostsim'] == d['peak_active_hosts_cloudsim']).sum())} of {len(d)}")
    print(f"Policy order with the same sign as CloudSim: {same} of {total}")
    print(f"Wrote {out}")
    print("PASS" if ok else "FAIL: the host simulator does not meet the pass mark; do not run RQ4")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
