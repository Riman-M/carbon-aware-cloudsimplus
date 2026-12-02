#!/usr/bin/env python3
"""
Exploratory check, prepared during revision in response to the request for a
forecast-error analysis: how much does capacity-filled headroom change if each
region's mean carbon intensity for a month is replaced by the mean of the
month before?

Capacity-filled headroom needs only each region's mean intensity over the
window, the capacity and the mean load. A planner that does not know the coming
month can use last month's means instead. This script measures the cost of
that substitution on the CarbonCast traces for every calendar month from
February 2020 to December 2021, for the US and EU sets and the 30 calibration
subsets, at the four capacity levels used for each, with the mean Azure load
of the subset runs.

For each set, capacity and month it records headroom from the month's own
means and from the previous month's means, the difference, the same
difference after the per-capacity calibration fitted on the January subsets
(predict_holdout.py, mean-load form, dynamic basis), and whether the cleanest
region is the same in both months.

This is not a forecast-error experiment: no schedule is simulated under the
previous month's means. It bounds one input of the predictor. It was decided
on after the results of the paper were known and is labelled exploratory.

Writes results/monthly-means-check.csv (one row per set, capacity, month) and
results/monthly-means-summary.csv (per capacity level).

Usage (from the project root):
    python scripts/monthly_means_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict_holdout as ph  # noqa: E402
import prep_traces as pt  # noqa: E402

CC = Path("data/carboncast")
HOURS = 17544  # 2020-01-01 00:00 to 2021-12-31 23:00, the common span
START = pd.Timestamp("2020-01-01 00:00")
CAPS = {"us": [56, 84, 140, 350], "eu": [55, 85, 140, 350], "sub": [55, 85, 140, 350]}


def monthly_means(regions):
    rows = pt.load_carboncast(CC, regions, HOURS, 0)
    df = pd.DataFrame(rows, columns=["hour", "region", "ci"])
    df["month"] = (START + pd.to_timedelta(df.hour, unit="h")).dt.to_period("M")
    return df.groupby(["month", "region"]).ci.mean().unstack("region")


def main():
    desc = pd.read_csv("data/subsets/subsets.csv")
    sets = {"us": pt.REAL_REGION_SETS["us"], "eu": pt.REAL_REGION_SETS["eu"]}
    sets.update({s: r.split("|") for s, r in zip(desc.set, desc.regions)})
    regions = sorted({r for v in sets.values() for r in v})
    mm = monthly_means(regions)
    months = list(mm.index)
    if len(months) != 24:
        raise SystemExit(f"expected 24 calendar months, found {len(months)}")

    loads = ph.seed_loads(Path("results/subsets"))
    load = float(np.mean(list(loads.values())))
    # The calibration is refitted exactly as in predict_holdout.py, from the
    # 720 h January window the subsets were simulated on.
    dirs = [d for d in sorted(Path("data/subsets").iterdir()) if d.is_dir()]
    if not dirs:
        raise SystemExit("data/subsets/sub*/ is missing; run make_subsets.py first")
    fits = ph.calibration(Path("results/subsets"), Path("data/subsets"), loads,
                          ph.region_means(dirs))

    out = []
    for name, regs in sets.items():
        caps = CAPS["us"] if name == "us" else CAPS["eu"] if name == "eu" else CAPS["sub"]
        for rank, cap in enumerate(caps):
            a, b = fits[(rank, "dyn")]
            for prev, cur in zip(months[:-1], months[1:]):
                hc_cur = 100 * ph.filled_headroom([mm.loc[cur, r] for r in regs], cap, load)
                hc_prev = 100 * ph.filled_headroom([mm.loc[prev, r] for r in regs], cap, load)
                clean_cur = min(regs, key=lambda r: mm.loc[cur, r])
                clean_prev = min(regs, key=lambda r: mm.loc[prev, r])
                out.append({"set": name, "kind": "subset" if name.startswith("sub") else name,
                            "util_rank": rank, "total_capacity": cap, "month": str(cur),
                            "hc_month": hc_cur, "hc_previous_month": hc_prev,
                            "hc_diff_pp": hc_prev - hc_cur,
                            "pred_diff_pp": b * (hc_prev - hc_cur),
                            "same_cleanest_region": clean_cur == clean_prev})
    o = pd.DataFrame(out)
    o.to_csv("results/monthly-means-check.csv", index=False, float_format="%.4f")

    summary = []
    for rank, g in o.groupby("util_rank"):
        rho = [stats.spearmanr(gm.hc_previous_month, gm.hc_month).statistic
               for _, gm in g.groupby("month")]
        summary.append({
            "util_rank": rank, "cells": len(g),
            "hc_abs_diff_median_pp": g.hc_diff_pp.abs().median(),
            "hc_abs_diff_p90_pp": g.hc_diff_pp.abs().quantile(0.9),
            "hc_abs_diff_max_pp": g.hc_diff_pp.abs().max(),
            "pred_abs_diff_median_pp": g.pred_diff_pp.abs().median(),
            "pred_abs_diff_p90_pp": g.pred_diff_pp.abs().quantile(0.9),
            "same_cleanest_region_share": g.same_cleanest_region.mean(),
            "spearman_across_sets_median": float(np.median(rho)),
            "spearman_across_sets_min": float(np.min(rho)),
        })
    s = pd.DataFrame(summary)
    s.to_csv("results/monthly-means-summary.csv", index=False, float_format="%.4f")
    print(f"{o.set.nunique()} sets, {len(months) - 1} month pairs, mean load {load:.2f}")
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("wrote results/monthly-means-check.csv and results/monthly-means-summary.csv")


if __name__ == "__main__":
    main()
