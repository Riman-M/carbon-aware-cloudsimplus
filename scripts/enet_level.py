"""Runs payback_offline.py or policy_offline.py at one network energy level dated to the carbon data.

Aslan et al. (2018, doi:10.1111/jiec.12630) give 0.06 kWh/GB for 2015 and find that
the electricity intensity of data transmission (core and fixed-line access
networks, developed countries) halved about every two years from 2000. Carrying
that rate on to 2021, the year of the carbon data, gives

    0.06 * 0.5 ** ((2021 - 2015) / 2) = 0.0075 kWh/GB.

Carrying the rate past 2015 is this study's assumption, not Aslan et al.'s
finding. The level was added after the held-out results (design note of
10 Dec 2026); 0.06 kWh/GB stays in the paper as the upper level.

The frozen scripts are not changed. This script sets their network energy levels
to the single value and calls their own main(), so every other part of the run
is the frozen code. Every file written must hold that level and no other.

Check of the wrapper: --level-check X runs an existing level X instead of the
2021 level, and --compare-dir DIR compares every file written with the frozen
file of the same name in DIR (the rows at X for files that hold several levels,
the whole file otherwise). It fails on any difference.

Usage (arguments after -- go to the frozen script unchanged):
    python scripts\\enet_level.py --stage offline -- --vmtable ... --split eval --out results\\paper-c\\offline-eval-enet2021-main
    python scripts\\enet_level.py --stage policy --level-check 0.004 --compare-dir results\\paper-c\\policy-train-main
        -- --vm-format huawei --assumed-cpu 50 ... --split train --out C:\\temp\\enet-check
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

import payback_offline
import policy_offline
from payback_offline import fail

ASLAN_YEAR = 2015
ASLAN_KWH_PER_GB = 0.06
ASLAN_HALVING_YEARS = 2.0
CARBON_YEAR = 2021
E_COL = "e_net_kwh_per_gb"


def dated_level():
    return ASLAN_KWH_PER_GB * 0.5 ** ((CARBON_YEAR - ASLAN_YEAR) / ASLAN_HALVING_YEARS)


def out_dir(rest):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--out", required=True)
    args, _ = p.parse_known_args(rest)
    return args.out


def stamps(folder):
    """Size and modification time, in nanoseconds, of every CSV file in the folder: a file is written
    by this run exactly when it is new or its stamp changed."""
    out = {}
    for f in glob.glob(os.path.join(folder, "*.csv")):
        st = os.stat(f)
        out[f] = (st.st_size, st.st_mtime_ns)
    return out


def compare(new, frozen_dir, level):
    name = os.path.basename(new)
    old = os.path.join(frozen_dir, name)
    if not os.path.isfile(old):
        fail(f"no frozen file {old} to compare with")
    a = pd.read_csv(new)
    b = pd.read_csv(old)
    if list(a.columns) != list(b.columns):
        fail(f"{name}: columns differ from the frozen file")
    if E_COL in b.columns:
        b = b[np.isclose(b[E_COL], level, rtol=0, atol=1e-12)]
    b = b.reset_index(drop=True)
    if len(a) != len(b):
        fail(f"{name}: {len(a)} rows here, {len(b)} in the frozen file at this level")
    worst = 0.0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
            same = np.isclose(x, y, rtol=1e-9, atol=1e-9) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                fail(f"{name}: column {c} differs from the frozen file")
            both = ~np.isnan(x) & ~np.isnan(y) & np.isfinite(x) & np.isfinite(y)
            if both.any():
                worst = max(worst, float(np.abs(x[both] - y[both]).max()))
        elif not a[c].astype(str).equals(b[c].astype(str)):
            fail(f"{name}: column {c} differs from the frozen file")
    print(f"  {name}: {len(a)} rows match the frozen file (largest difference {worst:.1e})")


def main():
    if "--" not in sys.argv:
        fail("put the frozen script's arguments after --")
    cut = sys.argv.index("--")
    ap = argparse.ArgumentParser(description="Run a frozen offline script at one network energy level.")
    ap.add_argument("--stage", choices=["offline", "policy"], required=True)
    ap.add_argument("--level-check", type=float, help="run this existing level instead, to check the wrapper")
    ap.add_argument("--compare-dir", help="frozen folder to compare with; needs --level-check")
    args = ap.parse_args(sys.argv[1:cut])
    rest = sys.argv[cut + 1:]
    if args.compare_dir and args.level_check is None:
        fail("--compare-dir needs --level-check")
    if args.level_check is not None and not np.isclose(payback_offline.E_NET_KWH_PER_GB, args.level_check).any():
        fail(f"--level-check {args.level_check} is not one of the frozen levels {payback_offline.E_NET_KWH_PER_GB}")
    level = args.level_check if args.level_check is not None else dated_level()
    print(f"Network energy level {level:g} kWh/GB"
          + ("" if args.level_check is not None else
             f" ({ASLAN_KWH_PER_GB:g} kWh/GB for {ASLAN_YEAR}, halved every {ASLAN_HALVING_YEARS:g} years, "
             f"to {CARBON_YEAR})"))

    out = out_dir(rest)
    before = stamps(out)
    payback_offline.E_NET_KWH_PER_GB = (level,)
    policy_offline.E_NET_KWH_PER_GB = (level,)
    module = payback_offline if args.stage == "offline" else policy_offline
    sys.argv = [module.__file__] + rest
    module.main()

    after = stamps(out)
    written = [f for f, st in after.items() if before.get(f) != st]
    if not written:
        fail(f"no files were written to {out}")
    clash = sorted(f for f in written if f in before)
    if clash and args.level_check is None:
        fail(f"files were overwritten in {out}: {clash[0]} and {len(clash) - 1} more")
    for f in sorted(written):
        d = pd.read_csv(f, usecols=lambda c: c == E_COL)
        if E_COL in d.columns and not np.isclose(d[E_COL], level, rtol=0, atol=1e-12).all():
            fail(f"{f} holds network energy levels other than {level:g}")
    print(f"Every file written holds only the level {level:g} kWh/GB where it has a network energy column")
    if args.compare_dir:
        for f in sorted(written):
            compare(f, args.compare_dir, level)


if __name__ == "__main__":
    main()
