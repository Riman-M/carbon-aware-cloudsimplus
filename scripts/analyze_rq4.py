"""RQ4 of Paper C: consolidation as the condition for migration payback.

Inputs: the replay input folder (make_segments.py), the host simulator's runs
with consolidation off (HostSimRunner validate, which reproduces the CloudSim
replay) and on (HostSimRunner rq4, with its emptied-hosts file).

Carbon of a run is host carbon plus the carbon of its consolidation moves.

RQ4a  Host-level net saving of each policy with consolidation: the
      no-migration run with consolidation (same class and threshold) minus
      the policy's run, minus the inter-region migration carbon; as % of the
      planner's baseline, against the planner's own net saving. Criterion set
      before any RQ4 result (design note, 9 Dec 2026): at threshold 0.5 the
      policy order is the same as the planner's in every cell, on both bases.
RQ4b  Consolidation alone: the no-migration run without consolidation minus
      the one with it, minus its move carbon; the payback of every host it
      emptied (230 W idle against the carbon of the moves that emptied it).
Sensitivity: thresholds 0.3 and 0.7 for consolidation alone and for P2 and P3
      at headroom 0.5, attributed basis.
With --noise-threshold the amended criterion of 9 Dec 2026 is applied as well:
      only comparisons where the planner's two policies differ by more than T
      points of baseline count, and each must keep the planner's sign.

Writes CSV files to the folder of the rq4 file.

Usage:
    python scripts\\analyze_rq4.py --segments data\\replay-train
        --off results\\paper-c\\rq4-train\\hostsim-validate.csv --rq4 results\\paper-c\\rq4-train\\rq4.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

from payback_offline import fail

CELL = ["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]
ORDER_PAIRS = [("p3", "p2"), ("p2", "all"), ("p3", "all"), ("oracle", "all")]
MAIN = 0.5


def basis_col(b):
    return "attributed_kg" if b == "attributed" else "dynamic_kg"


def main():
    ap = argparse.ArgumentParser(description="RQ4 analysis for Paper C.")
    ap.add_argument("--segments", required=True)
    ap.add_argument("--off", required=True, help="HostSimRunner validate output (consolidation off)")
    ap.add_argument("--rq4", required=True, help="HostSimRunner rq4 output (consolidation on)")
    ap.add_argument("--noise-threshold", help="noise-threshold.csv for the amended criterion")
    args = ap.parse_args()

    outdir = os.path.dirname(os.path.abspath(args.rq4))
    arms = pd.read_csv(os.path.join(args.segments, "arms.csv")).set_index("arm")
    plan = pd.read_csv(os.path.join(args.segments, "rq4-runs.csv")).set_index("run")
    off = pd.read_csv(args.off).set_index("arm")
    on = pd.read_csv(args.rq4).set_index("run")
    emp = pd.read_csv(args.rq4.replace(".csv", "-emptied-hosts.csv"), keep_default_na=False,
                      na_values=[""])
    if set(on.index) != set(plan.index):
        fail(f"{args.rq4} does not hold exactly the runs of rq4-runs.csv")
    if set(off.index) != set(arms.index) | {"none"}:
        fail(f"{args.off} does not hold the 65 replays")
    for c in ("base_arm", "workload_class", "threshold"):
        if (on[c].astype(str) != plan.loc[on.index, c].astype(str)).any():
            fail(f"column {c} of {args.rq4} differs from rq4-runs.csv")
    on["total_attributed_kg"] = on["attributed_kg"] + on["cons_move_kg"]
    on["total_dynamic_kg"] = on["dynamic_kg"] + on["cons_move_kg"]

    # RQ4a
    rows = []
    for run, r in on[on["base_arm"] != "none"].iterrows():
        a = arms.loc[r["base_arm"]]
        b = a["power_basis"]
        base_run = f"none-{r['workload_class']}-c{r['threshold']:g}"
        if base_run not in on.index:
            fail(f"no no-migration run {base_run} for {run}")
        col = basis_col(b)
        net_on = on.loc[base_run, "total_" + col] - on.loc[run, "total_" + col] - a["migration_kg"]
        net_off = off.loc["none", col] - off.loc[r["base_arm"], col] - a["migration_kg"]
        rows.append({"run": run, "arm": r["base_arm"], "threshold": r["threshold"], **{c: a[c] for c in CELL},
                     "policy": a["policy"], "migrated": a["migrated"],
                     "planner_net_pct": 100 * a["planner_net_kg"] / a["planner_baseline_kg"],
                     "host_net_off_pct": 100 * net_off / a["planner_baseline_kg"],
                     "host_net_on_pct": 100 * net_on / a["planner_baseline_kg"],
                     "cons_moves": r["cons_moves"], "cons_move_kg": r["cons_move_kg"]})
    pol = pd.DataFrame(rows)
    pol["gap_on_points"] = pol["host_net_on_pct"] - pol["planner_net_pct"]
    pol["gap_off_points"] = pol["host_net_off_pct"] - pol["planner_net_pct"]
    pol.sort_values(["threshold"] + CELL + ["policy"]).to_csv(os.path.join(outdir, "rq4a-policies.csv"),
                                                               index=False, float_format="%.10g")

    order = []
    for (thr, *key), g in pol.groupby(["threshold"] + CELL):
        g = g.set_index("policy")
        for x, y in ORDER_PAIRS:
            if x not in g.index or y not in g.index:
                continue
            pd_ = g.loc[x, "planner_net_pct"] - g.loc[y, "planner_net_pct"]
            od = g.loc[x, "host_net_on_pct"] - g.loc[y, "host_net_on_pct"]
            order.append({"threshold": thr, **dict(zip(CELL, key)), "pair": f"{x} vs {y}",
                          "planner_diff_points": pd_, "host_on_diff_points": od,
                          "same_sign": np.sign(pd_) == np.sign(od)})
    order = pd.DataFrame(order)
    T = None
    if args.noise_threshold:
        T = float(pd.read_csv(args.noise_threshold)["threshold_points"].iloc[0])
        order["counted_amended"] = order["planner_diff_points"].abs() > T
    order.to_csv(os.path.join(outdir, "rq4a-order.csv"), index=False, float_format="%.10g")

    # RQ4b: consolidation alone, and payback per emptied host
    alone, pay = [], []
    for run, r in on[on["base_arm"] == "none"].iterrows():
        e = emp[emp["run"] == run]
        emptied = e[e["emptied"]]
        pb = emptied.loc[emptied["paid_back"], "payback_s"]
        row = {"run": run, "workload_class": r["workload_class"], "threshold": r["threshold"],
               "cons_moves": r["cons_moves"], "cons_move_kg": r["cons_move_kg"],
               "sources": r["cons_sources"], "hosts_emptied": r["cons_hosts_emptied"],
               "hosts_paid_back": r["cons_hosts_paid_back"],
               "share_emptied_paid_back": r["cons_hosts_paid_back"] / r["cons_hosts_emptied"]
               if r["cons_hosts_emptied"] else np.nan,
               "payback_s_median": pb.median() if len(pb) else np.nan,
               "payback_s_p90": pb.quantile(0.9) if len(pb) else np.nan,
               "payback_s_max": pb.max() if len(pb) else np.nan,
               "empty_h_median": ((emptied["reused_s"].replace(np.inf, np.nan).fillna(emptied["emptied_s"].max())
                                   - emptied["emptied_s"]) / 3600).median() if len(emptied) else np.nan}
        for b in ("attributed", "dynamic"):
            col = basis_col(b)
            saving = off.loc["none", col] - on.loc[run, "total_" + col]
            row[f"{b}_saving_kg"] = saving
            row[f"{b}_saving_pct_of_no_consolidation"] = 100 * saving / off.loc["none", col]
        alone.append(row)
        if len(emptied):
            pay.append(emptied.assign(threshold=r["threshold"], workload_class=r["workload_class"]))
    alone = pd.DataFrame(alone).sort_values(["threshold", "workload_class"])
    alone.to_csv(os.path.join(outdir, "rq4b-consolidation-alone.csv"), index=False, float_format="%.10g")
    if pay:
        pd.concat(pay).to_csv(os.path.join(outdir, "rq4b-emptied-hosts-no-migration.csv"), index=False,
                              float_format="%.10g")

    with pd.option_context("display.width", 220, "display.max_rows", 200):
        main_pol = pol[pol["threshold"] == MAIN]
        print("RQ4a, threshold 0.5: net saving, % of planner baseline")
        print(main_pol[CELL + ["policy", "planner_net_pct", "host_net_off_pct", "host_net_on_pct",
                               "gap_on_points"]].round(2).to_string(index=False))
        mo = order[order["threshold"] == MAIN]
        n_bad = int((~mo["same_sign"]).sum())
        print(f"\nCriterion (threshold 0.5, both bases): order same as the planner in {len(mo) - n_bad} of {len(mo)}"
              f" comparisons: {'MET' if n_bad == 0 else 'NOT MET'}")
        for b in ("attributed", "dynamic"):
            m = mo[mo["power_basis"] == b]
            g = main_pol[main_pol["power_basis"] == b]
            print(f"  {b}: order {int(m['same_sign'].sum())} of {len(m)}; gap to planner with consolidation "
                  f"median {g['gap_on_points'].median():.2f}, min {g['gap_on_points'].min():.2f}, max "
                  f"{g['gap_on_points'].max():.2f} points (without: median {g['gap_off_points'].median():.2f})")
        if n_bad:
            print(mo[~mo["same_sign"]].round(3).to_string(index=False))
        if T is not None:
            c = mo[mo["counted_amended"]]
            nb = int((~c["same_sign"]).sum())
            print(f"Amended criterion (T = {T:.4f} points): {len(c)} of {len(mo)} counted, {len(c) - nb} keep the "
                  f"sign: {'MET' if nb == 0 else 'NOT MET'} (dynamic "
                  f"{int(c[c['power_basis'] == 'dynamic']['same_sign'].sum())} of "
                  f"{int((c['power_basis'] == 'dynamic').sum())}, attributed "
                  f"{int(c[c['power_basis'] == 'attributed']['same_sign'].sum())} of "
                  f"{int((c['power_basis'] == 'attributed').sum())})")
        print("\nRQ4b, consolidation alone (no migration between regions)")
        print(alone.round(3).to_string(index=False))
        so = order[order["threshold"] != MAIN]
        if len(so):
            print("\nSensitivity, P3 against P2 at headroom 0.5, attributed:")
            print(so.round(3).to_string(index=False))
            sp = pol[pol["threshold"] != MAIN]
            print(sp[["threshold"] + CELL + ["policy", "planner_net_pct", "host_net_on_pct"]].round(2)
                  .to_string(index=False))
    print(f"\nWrote rq4a-policies.csv, rq4a-order.csv, rq4b-consolidation-alone.csv and "
          f"rq4b-emptied-hosts-no-migration.csv to {outdir}")


if __name__ == "__main__":
    main()
