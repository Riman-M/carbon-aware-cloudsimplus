"""Inputs for the CloudSim replay of Paper C (host-level cross-check of the capacity planner).

Runs capacity_planner.py on one sample and seed and writes, for a fixed subset
of cells, what the Java replay (org.carbonaware.replay.ReplayRunner) needs:

  vms.csv         every sampled VM: home region, start and end (h), cores,
                  memory (GB), average CPU (%)
  ci.csv          the hourly carbon intensity the planner used, in the format
                  of org.carbonaware.trace.CarbonTrace
  migrations/     one file per replay: each migrated VM with its check hour,
                  switchover hour t + D, source, destination, transferred GB,
                  server energy, migration carbon and planner net saving
  arms.csv        one row per replay with the planner's own totals
  meta.csv        window, regions, seed and sample size

The cells were fixed in the design note on 8 Dec 2026, before any replay
result. Unlimited headroom is checked against policy_offline.py on the same
sample, as in capacity_planner.py --validate.

--split eval samples from the evaluation split (VMs created on or after day
14, scored to the trace end), with the survival curve fitted on the training
split, as in policy_offline.py and capacity_planner.py.

Usage:
    python scripts\\make_segments.py --vmtable data\\AzureVMTraces\\vmtable_with_header.csv --has-header
        --carboncast-dir data\\carboncast --ci-start 2021-01-04T00:00 --out results\\paper-c\\replay-train
"""

import argparse
import os

import numpy as np
import pandas as pd

from capacity_planner import run_seed, sample_vms, validate
from payback_offline import SPLIT_S, build_pairs, fail, load_ci, load_vms
from policy_offline import fit_survival

CELL_BASES = ("attributed", "dynamic")
CELL_CLASSES = ("idle", "specweb")
CELL_E_NET = (0.004, 0.06)
CELL_HEADROOM = (0.5, float("inf"))
CELL_POLICIES = ("all", "p2", "p3", "oracle")


def arm_name(cell):
    s = "inf" if np.isinf(cell["headroom"]) else f"{cell['headroom']:g}"
    return (f"{cell['power_basis']}-{cell['workload_class']}-enet{cell['e_net_kwh_per_gb']:g}"
            f"-s{s}-{cell['policy']}")


def main():
    ap = argparse.ArgumentParser(description="Write the CloudSim replay inputs for Paper C.")
    ap.add_argument("--vmtable", required=True)
    ap.add_argument("--has-header", action="store_true")
    ap.add_argument("--carboncast-dir", required=True)
    ap.add_argument("--regions", default="PJM,CISO,ERCO,BPAT")
    ap.add_argument("--ci-basis", choices=["lifecycle", "direct"], default="lifecycle")
    ap.add_argument("--ci-start", required=True)
    ap.add_argument("--sample-size", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if os.path.exists(args.out):
        fail(f"{args.out} already exists; remove it or choose another folder")
    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    start = pd.Timestamp(args.ci_start)
    if start != start.floor("h"):
        fail("--ci-start must be on the hour")
    pue = 1.0   # the replay meters host power with no facility overhead

    train_vms, trace_end_s = load_vms(args.vmtable, args.has_header, "train")
    km = fit_survival(train_vms)
    if args.split == "train":
        vms = train_vms
    else:
        vms, eval_end_s = load_vms(args.vmtable, args.has_header, "eval")
        if eval_end_s != trace_end_s:
            fail("the two splits report different trace ends")
    del train_vms
    trace_hours = int(np.ceil(trace_end_s / 3600.0))
    ci = load_ci(args.carboncast_dir, regions, args.ci_basis, start, trace_hours)
    pairs = build_pairs(ci)
    acct_end_h = min(trace_hours, SPLIT_S / 3600.0) if args.split == "train" else float(trace_hours)
    sample = sample_vms(vms, args.sample_size, args.seed)
    del vms

    wanted = {(b, c, e, h, p) for b in CELL_BASES for c in CELL_CLASSES for e in CELL_E_NET
              for h in CELL_HEADROOM for p in CELL_POLICIES}
    got = {}
    homes = []

    def keep(cell, info):
        key = (cell["power_basis"], cell["workload_class"], cell["e_net_kwh_per_gb"], cell["headroom"],
               cell["policy"])
        homes.append(info["home_all"])
        if key in wanted:
            if key in got:
                fail(f"cell {key} reported twice")
            got[key] = (cell, info)

    res = run_seed(sample, ci, pairs, args.seed, pue, km, acct_end_h, list(CELL_HEADROOM), on_alloc=keep)
    validate(sample, ci, pairs, args.seed, pue, km, acct_end_h, res)
    if set(got) != wanted:
        fail(f"{len(wanted - set(got))} cells were not produced")
    home = homes[0]
    if any(not np.array_equal(h, home) for h in homes):
        fail("home regions differ between cells")

    os.makedirs(os.path.join(args.out, "migrations"))
    vm = pd.DataFrame({
        "vm": np.arange(len(sample)),
        "home": [regions[i] for i in home],
        "start_h": sample["start_h"].to_numpy(),
        "end_h": sample["end_h"].to_numpy(),
        "vcpu": sample["vcpu"].to_numpy(),
        "mem_gb": sample["mem_gb"].to_numpy(),
        "avg_cpu": sample["avg_cpu"].to_numpy(),
    })
    if (vm["end_h"] < vm["start_h"]).any() or (vm["end_h"] > acct_end_h + 1e-9).any():
        fail("a sampled VM ends before it starts or after the accounting window")
    vm.to_csv(os.path.join(args.out, "vms.csv"), index=False, float_format="%.10g")

    hh, rr = np.meshgrid(np.arange(trace_hours), np.arange(len(regions)), indexing="ij")
    pd.DataFrame({"hour": hh.ravel(), "region": [regions[i] for i in rr.ravel()],
                  "ci_gco2_per_kwh": ci[rr.ravel(), hh.ravel()]}).to_csv(
        os.path.join(args.out, "ci.csv"), index=False, float_format="%.10g")

    arms = []
    for key in sorted(got, key=lambda k: arm_name(got[k][0])):
        cell, info = got[key]
        name = arm_name(cell)
        mig = pd.DataFrame({
            "vm": info["sample_row"], "check_h": info["check_h"], "switch_h": info["switch_h"],
            "src": [regions[i] for i in info["home"]], "dst": [regions[i] for i in info["dest"]],
            "v_gb": info["v_gb"], "e_srv_kwh": info["e_srv_kwh"], "c_mig_g": info["c_mig_g"],
            "planner_net_g": info["net_g"],
        })
        if mig["vm"].duplicated().any():
            fail(f"{name}: a VM migrates twice")
        if (mig["src"] == mig["dst"]).any():
            fail(f"{name}: a migration with the same source and destination")
        if not np.array_equal(np.array([regions[i] for i in home[mig["vm"]]]), mig["src"].to_numpy()):
            fail(f"{name}: a migration does not start from the VM's home region")
        f = os.path.join("migrations", f"{name}.csv")
        mig.to_csv(os.path.join(args.out, f), index=False, float_format="%.10g")
        arms.append({"arm": name, **{k: cell[k] for k in ("power_basis", "workload_class", "e_net_kwh_per_gb",
                                                           "headroom", "policy")},
                     "migrated": len(mig), "migration_kg": mig["c_mig_g"].sum() / 1000,
                     "planner_net_kg": mig["planner_net_g"].sum() / 1000,
                     "planner_baseline_kg": info["baseline_g"] / 1000, "file": f.replace(os.sep, "/")})
    arms = pd.DataFrame(arms)
    res_c = res[res["power_basis"].isin(CELL_BASES)].copy()
    chk = arms.merge(res_c, on=["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom", "policy"],
                     suffixes=("", "_res"))
    if len(chk) != len(arms) or (chk["migrated"] != chk["migrated_res"]).any() \
            or (chk["planner_net_kg"] - chk["net_kg"]).abs().max() > 1e-9:
        fail("the migration files do not add up to the planner's own totals")
    arms.to_csv(os.path.join(args.out, "arms.csv"), index=False, float_format="%.10g")

    pd.DataFrame({"key": ["window_h", "regions", "seed", "sample_size", "ci_start", "ci_basis", "split"],
                  "value": [f"{acct_end_h:g}", ";".join(regions), args.seed, args.sample_size,
                            args.ci_start, args.ci_basis, args.split]}).to_csv(
        os.path.join(args.out, "meta.csv"), index=False)
    print(f"Wrote {len(arms)} migration files, {len(vm):,} VMs and {len(regions)} carbon series to {args.out}")


if __name__ == "__main__":
    main()
