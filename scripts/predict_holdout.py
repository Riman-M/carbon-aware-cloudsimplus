#!/usr/bin/env python3
"""
Pre-registered predictions for the hold-out region sets.

Status of the predictor. Capacity-filled headroom was identified as a
predictor of space-shifting savings AFTER the 30-subset results were seen,
so on those results it is exploratory. This script turns it into a test: it
computes predictions for 20 region sets that have never been simulated (ten
of four regions, ten of six) and writes them, with the criteria for success,
before any of those sets is run. The predictions file and this script are
committed and pushed before run_holdout.ps1 is started, so the repository
history records that the predictions came first.

The predictor. For a region set J with per-region slot limit s = C / |J| and
mean concurrent load L, fill the regions in order of increasing mean carbon
intensity, each up to s, until L is placed. Capacity-filled headroom is

    H_c = 1 - (sum_i f_i * CI_i) / (L * mean_j CI_j)

where f_i is the load placed in region i. It is the reduction a policy would
obtain by holding the mean load in the cleanest regions that can carry it,
against a baseline that spreads load evenly. It needs only the regional
means, the slot limit and the mean load; no simulation.

Two predictions are written for every set and capacity:

  raw         100 * H_c, with no fitted parameters
  calibrated  a + b * 100 * H_c, with a and b fitted per capacity level on
              the 30 five-region subsets, separately for each accounting basis

Criteria, fixed here before the hold-out sets are run (dynamic basis primary):

  C1  mean absolute error of the calibrated prediction, over the 80 hold-out
      set and capacity cells (seed means), is at most 5.0 percentage points
  C2  Pearson correlation between calibrated prediction and observation over
      the same 80 cells is at least 0.90
  C3  regressing observation on raw 100 * H_c over the 80 cells, the 95 %
      confidence interval of the slope contains 1.0

All three are reported whatever the outcome, on both bases.

Usage:
    python scripts/predict_holdout.py
"""
import argparse
import glob
import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Total slot levels per set size, chosen so that the slots divide evenly over
# the regions and the utilisations stay close to 77, 50, 30 and 12 %. Levels
# are matched across sizes by rank.
CAPS = {4: [56, 84, 140, 352], 5: [55, 85, 140, 350], 6: [54, 84, 138, 348]}

CRITERIA = {"C1_mae_max_pp": 5.0, "C2_r_min": 0.90, "C3_slope_ci_contains": 1.0}


def content_hash(path):
    """SHA-256 of the file with line endings normalised, so that a checkout
    which converts LF and CRLF does not register as an edit."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def region_means(set_dirs):
    mean = {}
    for d in set_dirs:
        ci = pd.read_csv(d / "carbon_intensity.csv")
        for region, g in ci.groupby("region"):
            mean.setdefault(region, g.ci_gco2_per_kwh.mean())
    return mean


def filled_headroom(cis, total_slots, load):
    """H_c for one set: fill the cleanest regions up to their slot limit."""
    cis = sorted(cis)
    per_region = total_slots / len(cis)
    remaining, weighted = load, 0.0
    for ci in cis:
        f = min(per_region, remaining)
        weighted += f * ci
        remaining -= f
        if remaining <= 0:
            break
    if remaining > 1e-9:
        raise SystemExit(f"load {load:.1f} exceeds total slots {total_slots}; "
                         "H_c is undefined for an infeasible cell")
    return 1.0 - weighted / (load * float(np.mean(cis)))


def load_profile(vm_requests):
    """Hourly concurrent load over the 720 h horizon if every VM starts at its
    arrival hour, from a sampled workload file."""
    w = pd.read_csv(vm_requests)
    c = np.zeros(720)
    for a, d in zip(w.arrival_h, w.duration_h):
        c[a:a + d] += 1
    return c


def profile_headroom(cis, total_slots, profile):
    """Capacity-filled headroom computed hour by hour from the load profile.

    In each hour, the load of that hour fills the regions in order of
    increasing mean intensity, each up to its slot limit; load above the total
    slots is charged at the dirtiest region. The reduction is the carbon saved
    against an even spread at the set mean, summed over hours and divided by
    the even-spread total. It has no fitted parameters. This is the form
    identified, after the second hold-out round, as removing the offset that
    the mean-load form leaves when load varies over the month; it is fixed
    here, before the third round, and not adjusted afterwards.
    """
    cis = sorted(cis)
    per_region = total_slots / len(cis)
    set_mean = float(np.mean(cis))
    saved = total = 0.0
    for load in profile:
        if load <= 0:
            continue
        remaining, weighted = load, 0.0
        for ci in cis:
            f = min(per_region, remaining)
            weighted += f * ci
            remaining -= f
            if remaining <= 0:
                break
        weighted += max(remaining, 0.0) * cis[-1]
        saved += load * set_mean - weighted
        total += load * set_mean
    return 100.0 * saved / total


def seed_loads(results_dir):
    """Mean concurrent load per workload seed, from the subset results. Every
    subset shares the same workload per seed, so any file gives the value."""
    loads = {}
    for p in glob.glob(str(results_dir / "sub*_core_seed*.csv")):
        seed = int(re.search(r"seed(\d+)", os.path.basename(p)).group(1))
        if seed not in loads:
            loads[seed] = pd.read_csv(p).vm_hours.iloc[0] / 720.0
    if not loads:
        raise SystemExit(f"no subset results under {results_dir}")
    return loads


def workload_loads(dirs):
    """Mean concurrent load per seed from sampled workloads, for a trace whose
    sets have not been simulated. The seed is read from the folder name."""
    loads = {}
    for d in dirs:
        m = re.search(r"seed(\d+)", d.name)
        if not m:
            raise SystemExit(f"cannot read a seed number from {d}")
        w = pd.read_csv(d / "vm_requests.csv")
        loads[int(m.group(1))] = w.duration_h.sum() / 720.0
    return loads


def seed_profiles(dirs):
    """Hourly load profile per seed, the seed read from each folder name."""
    out = {}
    for d in dirs:
        m = re.search(r"seed(\d+)", d.name)
        if not m:
            raise SystemExit(f"cannot read a seed number from {d}")
        out[int(m.group(1))] = load_profile(d / "vm_requests.csv")
    return out


def calibration(results_dir, subset_dir, loads, mean, hc_fn=None):
    """Fit prediction = a + b * H_c per capacity level on the 30 subsets.

    hc_fn(cis, cap, seed) returns H_c in percent; by default it is the
    mean-load form with each seed's mean load, as in the first two rounds.
    """
    if hc_fn is None:
        def hc_fn(cis, cap, seed):
            return 100 * filled_headroom(cis, cap, loads[seed])
    desc = pd.read_csv(subset_dir / "subsets.csv")
    regs = dict(zip(desc.set, desc.regions.str.split("|")))
    frames = []
    for p in glob.glob(str(results_dir / "sub*_core_seed*.csv")):
        m = re.match(r"(sub\d+)_core_seed(\d+)", os.path.basename(p))
        df = pd.read_csv(p)
        df["set"], df["seed"] = m.group(1), int(m.group(2))
        frames.append(df)
    c = pd.concat(frames, ignore_index=True)
    # Only round-robin and space enter the calibration. Rows of other
    # policies may fail the placement check (space+time fallbacks planned past
    # the window in the saturated row) without affecting it, but a failing row
    # of either calibration policy stops the run.
    c = c[c.policy.isin(["round-robin", "space"])]
    if (~c.placement_valid).any():
        bad = c[~c.placement_valid]
        raise SystemExit("calibration rows fail the placement check:\n"
                         + bad[["set", "seed", "policy", "total_capacity"]].to_string(index=False))
    k = ["set", "seed", "total_capacity"]
    rr = c[c.policy == "round-robin"].set_index(k)
    sp = c[c.policy == "space"].set_index(k)
    r = pd.DataFrame({
        "dyn": 100 * (1 - sp.dynamic_gco2 / rr.dynamic_gco2),
        "attr": 100 * (1 - sp.attributed_gco2 / rr.attributed_gco2),
    }).reset_index()
    r["hc"] = [hc_fn([mean[x] for x in regs[s]], cap, seed)
               for s, seed, cap in zip(r.set, r.seed, r.total_capacity)]
    g = r.groupby(["set", "total_capacity"]).mean(numeric_only=True).reset_index()
    fits = {}
    for rank, cap in enumerate(CAPS[5]):
        gg = g[g.total_capacity == cap]
        for basis in ("dyn", "attr"):
            b, a = np.polyfit(gg.hc, gg[basis], 1)
            fits[(rank, basis)] = (a, b)
    return fits


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/subsets"))
    ap.add_argument("--subsets", type=Path, default=Path("data/subsets"))
    ap.add_argument("--holdout", type=Path, nargs="+",
                    default=[Path("data/holdout-4"), Path("data/holdout-6")])
    ap.add_argument("--out", type=Path, default=Path("predictions/holdout-predictions.csv"))
    ap.add_argument("--workload-dirs", type=Path, nargs="*", default=[],
                    help="per-seed workload folders (seed number in the folder name) "
                         "whose vm_requests.csv supplies the mean load; when omitted, "
                         "loads are read from the subset results, as for Azure")
    ap.add_argument("--predictor", choices=["mean", "profile"], default="mean",
                    help="mean: capacity-filled headroom from each seed's mean load "
                         "(rounds 1 and 2); profile: computed hour by hour from each "
                         "seed's load profile (round 3)")
    ap.add_argument("--calib-workload-dirs", type=Path, nargs="*", default=[],
                    help="per-seed workload folders of the calibration subsets, "
                         "required for --predictor profile")
    ap.add_argument("--criteria", type=Path,
                    help="criteria file to write (default: beside --out, "
                         "named after it)")
    args = ap.parse_args()

    set_dirs = [d for root in [args.subsets, *args.holdout]
                for d in sorted(root.iterdir()) if d.is_dir()]
    mean = region_means(set_dirs)
    # The calibration is always fitted on the subset results with their own
    # loads; the predictions use the loads of the workload being predicted.
    calib_loads = seed_loads(args.results)
    loads = workload_loads(args.workload_dirs) if args.workload_dirs else calib_loads
    if args.predictor == "profile":
        if not args.calib_workload_dirs or not args.workload_dirs:
            raise SystemExit("--predictor profile needs --calib-workload-dirs and --workload-dirs")
        calib_prof = seed_profiles(args.calib_workload_dirs)
        prof = seed_profiles(args.workload_dirs)
        # The calibration workloads must be the ones the subset results ran on.
        for seed, c in calib_prof.items():
            if abs(c.sum() / 720 - calib_loads[seed]) > 0.006:
                raise SystemExit(f"calibration workload for seed {seed} does not match "
                                 f"the subset results (load {c.sum() / 720:.3f} against "
                                 f"{calib_loads[seed]:.3f})")
        fits = calibration(args.results, args.subsets, calib_loads, mean,
                           hc_fn=lambda cis, cap, seed: profile_headroom(cis, cap, calib_prof[seed]))

        def predict_hc(cis, cap):
            return float(np.mean([profile_headroom(cis, cap, prof[seed]) for seed in sorted(prof)]))
    else:
        fits = calibration(args.results, args.subsets, calib_loads, mean)

        def predict_hc(cis, cap):
            return float(np.mean([100 * filled_headroom(cis, cap, L) for L in loads.values()]))

    rows = []
    for root in args.holdout:
        desc = pd.read_csv(root / "subsets.csv")
        for _, s in desc.iterrows():
            regions = s.regions.split("|")
            size = len(regions)
            for rank, cap in enumerate(CAPS[size]):
                hc = predict_hc([mean[x] for x in regions], cap)
                row = {"set": s.set, "size": size, "regions": s.regions,
                       "total_capacity": cap, "util_rank": rank,
                       "dominance": s.dominance, "headroom": s.headroom,
                       "hc_pct": round(hc, 3), "pred_raw": round(hc, 3)}
                for basis in ("dyn", "attr"):
                    a, b = fits[(rank, basis)]
                    row[f"pred_{basis}"] = round(a + b * hc, 3)
                    row[f"cal_a_{basis}"] = round(a, 4)
                    row[f"cal_b_{basis}"] = round(b, 4)
                rows.append(row)

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    digest = content_hash(args.out)

    crit = args.criteria or args.out.with_name(
        args.out.name.replace("predictions", "criteria").replace(".csv", ".txt"))
    crit.write_text(
        "Pre-registered criteria for the hold-out region sets\n"
        "Written by scripts/predict_holdout.py before any hold-out set was simulated.\n\n"
        f"hold-out sets: {', '.join(d.as_posix() for d in args.holdout)}\n"
        f"workload: {'sampled workloads in ' + ', '.join(d.as_posix() for d in args.workload_dirs) if args.workload_dirs else 'loads of the subset results'}\n"
        + (("predictor: capacity-filled headroom computed hour by hour from each seed's "
            "load profile (profile_headroom), calibrated per capacity level on the 30 "
            "subsets with their own workload profiles\n"
            "workload files sha256: " + ", ".join(
                f"{d.as_posix()}/vm_requests.csv={content_hash(d / 'vm_requests.csv')}"
                for d in [*args.calib_workload_dirs, *args.workload_dirs]) + "\n")
           if args.predictor == "profile" else "")
        + f"capacity-level breakdown of absolute error is reported for every round\n"
        f"calibration: {args.results.as_posix()} (seed loads "
        + ", ".join(f"{k}={v:.2f}" for k, v in sorted(calib_loads.items())) + ")\n"
        f"predictions file: {args.out.as_posix()}\n"
        f"sha256: {digest}\n"
        f"workload seeds and mean loads: "
        + ", ".join(f"{k}={v:.2f}" for k, v in sorted(loads.items())) + "\n"
        f"cells: {len(out)} ({out.set.nunique()} sets x 4 capacity levels)\n\n"
        "Primary basis: dynamic. Policy: space against round-robin.\n"
        f"C1  MAE of calibrated prediction <= {CRITERIA['C1_mae_max_pp']} percentage points\n"
        f"C2  Pearson r(calibrated prediction, observed) >= {CRITERIA['C2_r_min']}\n"
        f"C3  95 % CI of slope (observed on raw H_c) contains {CRITERIA['C3_slope_ci_contains']}\n"
        "All criteria are reported on both bases whatever the outcome.\n")

    print(f"wrote {len(out)} predictions -> {args.out}")
    print(f"sha256 {digest}")
    print(f"wrote criteria -> {crit}")
    print("\ncalibration fitted on the 30 five-region subsets (prediction = a + b * H_c):")
    for (rank, basis), (a, b) in sorted(fits.items()):
        print(f"  level {rank} (cap {CAPS[5][rank]:>3})  {basis:<4}  a = {a:7.2f}  b = {b:.3f}")


if __name__ == "__main__":
    main()
