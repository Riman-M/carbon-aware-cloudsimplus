"""Apply the Paper C selection rule for the headline P2 and P3 (training split only).

Rule, fixed in the design note on 6 Dec 2026 before the final training runs:
among the variants of a policy (one check or re-checks; every parameter) that
use a past-data gap estimate (persistence or trailing24, never perfect), pick
the one with the highest mean net saving over all training cells (each run x
workload class x network energy value; attributed power, 1 Gbps, all VMs,
mean over seeds), among variants whose worst cell loses no more than 1% of
baseline. If none qualifies, pick the one with the smallest worst-cell loss.

Usage:
    python scripts\\select_policy.py --results results\\paper-c
Writes rq3-selection-train.csv next to the policy folders and prints the picks.
"""

import argparse
import glob
import os

import pandas as pd

GAP_ESTIMATES = ("persistence", "trailing24")
WORST_ALLOWED_PCT = -1.0
EXPECTED_CELLS = 360


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def main():
    ap = argparse.ArgumentParser(description="Pick the headline P2 and P3 from the training-split policy runs.")
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    ap.add_argument("--expected-cells", type=int, default=EXPECTED_CELLS,
                    help="number of run x class x network energy cells the rule must see")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.results, "policy-train-*", "rq3-policies-*-train.csv")))
    if not files:
        fail(f"no rq3-policies files under {args.results}")
    parts = []
    for f in files:
        d = pd.read_csv(f, keep_default_na=False, na_values=[""])
        d["parameter"] = d["parameter"].fillna("")
        if not (d["parameter"].str.startswith("EV")).any():
            fail(f"{f} has no P3 EV rows; rerun it with the current policy_offline.py")
        d["run"] = os.path.basename(f)[len("rq3-policies-"):-len(".csv")]
        parts.append(d[(d["group"] == "all") & (d["power_basis"] == "attributed") & (d["bandwidth_gbps"] == 1.0)
                       & (d["policy"].isin(["p2", "p3"])) & (d["ci_knowledge"].isin(GAP_ESTIMATES))])
    res = pd.concat(parts, ignore_index=True)

    variant = ["policy", "parameter", "ci_knowledge", "checks"]
    cell = ["run", "workload_class", "e_net_kwh_per_gb"]
    seeds = res.groupby(variant + cell)["seed"].nunique()
    if (seeds != 5).any():
        fail("some cells do not have five seeds")
    per_cell = res.groupby(variant + cell, as_index=False)["net_pct_of_baseline"].mean()
    summary = per_cell.groupby(variant).agg(
        cells=("net_pct_of_baseline", "size"),
        mean_net_pct=("net_pct_of_baseline", "mean"),
        worst_cell_pct=("net_pct_of_baseline", "min"),
        share_cells_losing=("net_pct_of_baseline", lambda x: (x < 0).mean())).reset_index()
    if (summary["cells"] != args.expected_cells).any():
        fail(f"expected {args.expected_cells} cells per variant, found {sorted(summary['cells'].unique())}")

    summary["qualifies"] = summary["worst_cell_pct"] >= WORST_ALLOWED_PCT
    summary["selected"] = False
    for pol in ("p2", "p3"):
        s = summary[summary["policy"] == pol]
        ok = s[s["qualifies"]]
        pick = ok["mean_net_pct"].idxmax() if len(ok) else s["worst_cell_pct"].idxmax()
        summary.loc[pick, "selected"] = True

    summary = summary.sort_values(["policy", "mean_net_pct"], ascending=[True, False])
    out = os.path.join(args.results, "rq3-selection-train.csv")
    summary.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary.round(3).to_string(index=False))
    for _, r in summary[summary["selected"]].iterrows():
        print(f"\nHeadline {r['policy'].upper()}: {r['parameter']}, {r['checks']}, {r['ci_knowledge']} "
              f"(mean {r['mean_net_pct']:.2f}%, worst cell {r['worst_cell_pct']:.2f}%, "
              f"qualifies: {bool(r['qualifies'])})")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
