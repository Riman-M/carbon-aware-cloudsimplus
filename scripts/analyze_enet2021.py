"""RQ1 to RQ3 tables at the network energy level dated to 2021 (0.0075 kWh/GB).

Runs the table code of analyze_c.py unchanged on the held-out folders written by
run_eval_enet2021_c.ps1 (enet2021-eval-offline-* and enet2021-eval-policy-*), with
the single level 0.0075 kWh/GB in place of the three frozen levels. Only the folder
pattern the loader searches is redirected; every statistic is analyze_c.py's own.
Tables go to results/paper-c/enet2021-paper-eval with a manifest of the input files
and their SHA-256. The level was added after the held-out results (design note,
10 Dec 2026).

Usage:
    python scripts\\analyze_enet2021.py --results results\\paper-c
"""

import argparse
import glob as _glob
import os

import pandas as pd

import analyze_c
from enet_level import dated_level

SPLIT = "eval"


class RedirectedGlob:
    """glob for analyze_c: offline-eval-* and policy-eval-* become enet2021-eval-offline-* and -policy-*."""

    @staticmethod
    def glob(pattern):
        for stage in ("offline", "policy"):
            pattern = pattern.replace(f"{os.sep}{stage}-{SPLIT}-", f"{os.sep}enet2021-{SPLIT}-{stage}-")
        return _glob.glob(pattern)


def main():
    ap = argparse.ArgumentParser(description="RQ1 to RQ3 tables at the 2021 network energy level.")
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    args = ap.parse_args()
    level = dated_level()
    analyze_c.E_NET = (level,)
    analyze_c.glob = RedirectedGlob
    out = os.path.join(args.results, f"enet2021-paper-{SPLIT}")
    os.makedirs(out, exist_ok=True)
    manifest = []
    analyze_c.rq1_tables(args.results, SPLIT, out, manifest)
    analyze_c.rq2_table(args.results, SPLIT, out, manifest)
    analyze_c.rq3_tables(args.results, SPLIT, out, manifest)
    m = pd.DataFrame(manifest).drop_duplicates()
    if (~m["file"].str.startswith("enet2021-")).any():
        analyze_c.fail("a file outside the enet2021 folders was read")
    m.to_csv(os.path.join(out, f"manifest-enet2021-{SPLIT}.csv"), index=False)
    print(f"Network energy {level:g} kWh/GB; read {len(m)} result files; wrote tables to {out}")


if __name__ == "__main__":
    main()
