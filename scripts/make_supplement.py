#!/usr/bin/env python3
"""
Build the tables of the supplementary material from the result files.

Reported in the manuscript only as ranges or summary statements, these results
are given here cell by cell, so that a reader without access to the repository
can check each statement. Every number is computed from a result file or from
a CSV written by an earlier analysis script; nothing is typed in.

Tables written to results/supplement/ (LaTeX tabular bodies):

  S1   deadline violations by capacity, margin and policy (Azure US and EU,
       Huawei US), with the rows excluded by the placement or timing check
  S2   exclusion census by results folder
  S3   origin region under every condition (January, July, delay-insensitive,
       linear power model, Huawei), per cell, both bases
  S4   capacity and margin effects and the reduction from space shifting
       under the measured and linear power models and the Huawei workload
  S5   substitution for the open-ended Azure size buckets
  S6   fleet sensitivity of each accounting basis
  S7   the 30 calibration subsets: composition, observed reduction and
       capacity-filled headroom at each capacity level
  S8   calibration coefficients used by each hold-out round
  S9   hold-out rounds set by set: calibrated prediction and observation
  S10  hold-out error by capacity level
  S11  monthly-means check

It also writes supplement-sources.csv, the SHA-256 of every input file read.

Inputs (all must exist; the script stops with a message otherwise):
  results/r1, results/huawei, results/bucket, results/fidelity,
  results/subsets, data/subsets, results/holdout-b/{azure,huawei}/score,
  results/holdout-c/{azure,huawei}/score, results/exclusions-summary.csv,
  results/exclusions-inside-window.csv, results/monthly-means-summary.csv

Usage (from the project root):
    python scripts/make_supplement.py
"""
import glob
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_r1 as ar  # noqa: E402
import analyze_subsets as asub  # noqa: E402
import predict_holdout as ph  # noqa: E402

OUT = Path("results/supplement")
R1, HUAWEI = Path("results/r1"), Path("results/huawei")
ROUNDS = [("Mean load", "holdout-b"), ("Profile", "holdout-c")]
WORKLOADS = [("Azure", "azure"), ("Huawei", "huawei")]
SOURCES = set()


# ---------------------------------------------------------------- helpers

def need(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"required input missing: {path}")
    return path


def read_csv(path):
    SOURCES.add(need(path))
    return pd.read_csv(path)


def tx(x, nd=1):
    """A number for a table, with a true minus sign; n/a when missing."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return ar.tx(x, nd)


def ci(m, lo, hi, nd=1):
    if np.isnan(lo):
        return tx(m, nd)
    return f"{tx(m, nd)} [{tx(lo, nd)}, {tx(hi, nd)}]"


def rci(t):
    r, lo, hi = t[0], t[1], t[2]
    return f"{tx(r, 3)} [{tx(lo, 2)}, {tx(hi, 2)}]"


def texregions(regs):
    """Region names as the manuscript writes them (AUS\\_QLD)."""
    return ", ".join(r.replace("_", "\\_") for r in regs)


def write(name, header, rows, note):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = header[0]
    body = [f"% {note}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule"]
    body += header[1:]
    body.append("\\midrule")
    for r in rows:
        body.append(r if r.startswith("\\addlinespace") else r + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / name).write_text("\n".join(body), encoding="utf-8")
    print(f"  wrote {OUT / name} ({len(rows)} rows)")


def raw(base, arm):
    """Every row of an arm, with the check that analyze_r1.load applies."""
    files = sorted(glob.glob(str(base / f"{arm}_seed*.csv")))
    if not files:
        raise SystemExit(f"no {arm}_seed*.csv under {base}")
    frames = []
    for p in files:
        SOURCES.add(Path(p))
        df = pd.read_csv(p)
        df["seed"] = int(re.search(r"seed(\d+)\.csv$", os.path.basename(p)).group(1))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["bad"] = ~df.placement_valid.astype(bool) | (df.late_vms > 0)
    df["family"] = df.policy.where(~df.policy.str.startswith("time@"), "time")
    return df


def arm(base, name):
    for p in glob.glob(str(base / f"{name}_seed*.csv")):
        SOURCES.add(Path(p))
    df = ar.load(base, name, record=False)
    if df is None:
        raise SystemExit(f"no {name}_seed*.csv under {base}")
    return df


def util(df, cap):
    return 100 * df[df.total_capacity == cap].vm_hours.mean() / (cap * 720)


# ---------------------------------------------------------------- S1, S2

def s1_violations():
    # The capacity sweeps (the *_full arms), from which Section 5.1 reports
    # violations. WaitAwhile there runs from one origin, named in the label.
    groups = [("Azure, US set", raw(R1, "us_full")),
              ("Azure, EU set", raw(R1, "eu_full")),
              ("Huawei, US set", raw(HUAWEI, "us_full"))]
    fams = ["round-robin", "space", "time", "space+time"]
    rows = []
    for label, data in groups:
        origins = sorted(data.policy[data.family == "time"].str.replace("time@", "").unique())
        req = int(data.requests.max())
        rows.append(f"\\addlinespace\\multicolumn{{8}}{{l}}{{\\emph{{{label}, {req} requests per sample, "
                    f"WaitAwhile from {', '.join(origins)}}}}} \\\\")
        # Utilisation over the rows kept, as in the manuscript's tables.
        for cap in sorted(data.total_capacity.unique()):
            for m in sorted(data.deadline_margin_h.unique()):
                cell = data[(data.total_capacity == cap) & (data.deadline_margin_h == m)]
                kept = cell[~cell.bad]
                vals = []
                for f in fams:
                    v = kept[kept.family == f].deadline_violations
                    vals.append("n/a" if v.empty else f"{v.mean():.1f} ({int(v.max())})")
                rows.append(f"{cap} & {util(data[~data.bad], cap):.1f}\\,\\% & {m} & " + " & ".join(vals)
                            + f" & {int(cell.bad.sum())} of {len(cell)}")
    header = ["rrrrrrrr",
              "& & & \\multicolumn{4}{c}{Missed deadlines, mean (maximum)} & \\\\",
              "\\cmidrule(lr){4-7}",
              "Slots & Utilisation & Margin (h) & Round-robin & Space & WaitAwhile & Space+time & Rows excluded \\\\"]
    write("s1-violations.tex", header, rows,
          "results/r1 and results/huawei, rows kept by the placement and timing check")


def s2_exclusions():
    s = read_csv("results/exclusions-summary.csv")
    rows = [f"{r.folder.replace(chr(92), '/').replace('results/', '')} & {int(r.files)} & {int(r.rows)} & "
            f"{int(r.excluded)} & {int(r.planned_past_window)} & {int(r.unfinished_inside_window)} & "
            f"{int(r.other_reason)}" for r in s.itertuples()]
    header = ["lrrrrrr",
              "Results & Files & Rows & Excluded & Planned past & Unfinished & Other \\\\",
              "& & & & window & inside window & reason \\\\"]
    write("s2-exclusions.tex", header, rows, "results/exclusions-summary.csv")
    ins = read_csv("results/exclusions-inside-window.csv")
    rows = [f"{Path(r.file).parent.name}/{Path(r.file).name}".replace("_", "\\_") + f" & {r.policy} & "
            f"{int(r.total_capacity)} & {int(r.deadline_margin_h)} & {r.unfinished_planned_end_h:.0f}"
            for r in ins.itertuples()]
    if not rows:
        rows = ["\\multicolumn{5}{l}{none}"]
    header = ["llrrr", "Result file & Policy & Slots & Margin (h) & Planned end (h) \\\\"]
    write("s2-inside-window.tex", header, rows, "results/exclusions-inside-window.csv")


# ---------------------------------------------------------------- S3, S4

def s3_origin():
    for p in Path("data/carboncast").glob("*"):
        if p.is_file():
            SOURCES.add(p)
    jan = ar.region_profiles(ar.US, ar.JAN)
    jul = ar.region_profiles(ar.US, ar.JULY)
    conds = [("January (main)", arm(R1, "us_home"), jan),
             ("July", arm(R1, "us_july_home"), jul),
             ("Delay-insensitive", arm(R1, "us_delayins_home"), jan),
             ("Linear power", arm(R1, "us_linear_home"), jan),
             ("Huawei", arm(HUAWEI, "us_home"), jan)]
    for basis in ar.BASES:
        rows = []
        for label, df, (mean_map, diu_map) in conds:
            b = ar.section_b(df, basis, mean_map, diu_map, quiet=True)
            c = {(r[0], r[1]): r for r in ar.section_c(df, basis, quiet=True)}
            rows.append(f"\\addlinespace\\multicolumn{{7}}{{l}}{{\\emph{{{label}}}}} \\\\")
            for cap, m, rc, rd, ps, share in b:
                cc = c[(cap, m)]
                rows.append(f"{cap} & {m} & {rci(rc)} & {rci(rd)} & {cc[2]:.1f} / {cc[4]:.1f} & "
                            f"{cc[5]:.2f} & {share:.2f}")
        header = ["rrllrrr",
                  "Slots & Margin (h) & $r$, origin mean intensity & $r$, origin diurnal amplitude & "
                  "Best / worst & Worst/best & Busiest-region share \\\\"]
        write(f"s3-origin-{basis}.tex", header, rows,
              f"results/r1 and results/huawei, {basis} basis, Pearson r over origin means with 95% Fisher CI")


def s4_capacity():
    conds = [("Measured power curve (main)", arm(R1, "us_full")),
             ("Linear power model", arm(R1, "us_linear_full")),
             ("Huawei workload", arm(HUAWEI, "us_full"))]
    for basis in ar.BASES:
        rows = []
        for label, df in conds:
            _, effects, ce, utl, margins = ar.section_a(df, basis, quiet=True)
            red = ar.reduction(df, basis)
            rows.append(f"\\addlinespace\\multicolumn{{6}}{{l}}{{\\emph{{{label}}}}} \\\\")
            for cap, u, m, lo, hi, p, n in effects:
                s = ar.mean_ci(red[red.total_capacity == cap].red)
                pp = "n/a" if np.isnan(p) else ar.fmt_p(p)
                rows.append(f"{cap} & {u:.1f}\\,\\% & {ci(m, lo, hi)} & {pp} & {ci(s[0], s[1], s[2])} & "
                            f"{n} / {s[3]}")
            rows.append(f"\\multicolumn{{2}}{{l}}{{{min(utl)} to {max(utl)} slots, {margins[-1]} h}} & "
                        f"{ci(ce[0], ce[1], ce[2])} & & & {ce[3]}")
        header = ["rrllll",
                  "Slots & Utilisation & Margin effect (\\%) & $p$ & Space against round-robin (\\%) & Samples \\\\"]
        write(f"s4-capacity-{basis}.tex", header, rows,
              f"results/r1 and results/huawei, {basis} basis, mean [95% CI] over workload samples")


# ---------------------------------------------------------------- S5, S6

def s5_bucket():
    t = read_csv("results/bucket/bucket-comparison.csv")
    variants = list(dict.fromkeys(t.variant))
    if len(variants) != 3:
        raise SystemExit(f"bucket-comparison.csv: expected 3 variants, found {variants}")
    for basis in ar.BASES:
        tb = t[t.basis == basis]
        rows = []
        for q in dict.fromkeys(tb.quantity):
            vals = []
            for v in variants:
                r = tb[(tb.quantity == q) & (tb.variant == v)].iloc[0]
                nd = 3 if q.startswith("r ") else 2 if "worst/best" in q else 1
                if v == variants[0]:
                    vals.append(ci(r.value, r.ci_lo, r.ci_hi, nd))
                else:
                    mark = "" if pd.isna(r.inside_baseline_ci) else (" (in)" if str(r.inside_baseline_ci) == "True" else " (out)")
                    vals.append(tx(r.value, nd) + mark)
            label = q.replace("space vs RR", "space against round-robin").replace("r origin CI", "r, origin mean intensity")
            label = label.replace("r origin diurnal", "r, origin diurnal amplitude")
            label = re.sub(r"cap (\d+) m (\d+)", r"\1 slots, \2 h", label)
            label = re.sub(r"cap (\d+)", r"\1 slots", label)
            label = label[0].upper() + label[1:]
            label = label.replace("R, origin", "$r$, origin")
            rows.append(label.replace("%", "\\%") + " & " + " & ".join(vals))

        def vname(v):
            word, size = v.split()
            cores, gb = size.split("/")
            return f"{word.capitalize()} ({cores} cores, {gb} GB)"
        header = ["llll", "Quantity & " + " & ".join(vname(v) for v in variants) + " \\\\"]
        write(f"s5-bucket-{basis}.tex", header, rows, f"results/bucket/bucket-comparison.csv, {basis} basis")
    c = read_csv("results/bucket/top-bucket-counts.csv")
    rows = [f"{r.variant} & {r.workload.replace('vm-requests-', '')} & {int(r.vms_by_cores)} & "
            f"{int(r.vms_by_memory)} & {int(r.vms_changed)} & {r.pct_vm_hours:.2f}" for r in c.itertuples()]
    header = ["llrrrr", "Variant & Sample & By cores & By memory & Machines changed & VM-hours (\\%) \\\\"]
    write("s5-bucket-counts.tex", header, rows, "results/bucket/top-bucket-counts.csv")


def s6_fleet():
    f = read_csv("results/fidelity/fleet-sensitivity.csv")
    names = {"total": "Total", "dyn": "Dynamic", "attr": "Attributed"}
    rows = [f"{names[r.basis]} & {int(r.cells)} & {tx(r.mean_change_pct, 2)} & {tx(r.min_change_pct, 2)} & "
            f"{tx(r.max_change_pct, 2)}" for r in f.itertuples()]
    header = ["lrrrr", "Basis & Cells & Mean change (\\%) & Smallest & Largest \\\\"]
    write("s6-fleet-basis.tex", header, rows, "results/fidelity/fleet-sensitivity.csv")
    a = read_csv("results/fidelity/fleet-sensitivity-attr-by-cell.csv")
    rows = [f"{int(r.total_capacity)} & {int(r.deadline_margin_h)} & "
            f"{r.family.replace('time@*', 'WaitAwhile')} & {tx(r.mean, 2)} & {tx(r.min, 2)} & {tx(r.max, 2)}"
            for r in a.itertuples()]
    header = ["rrlrrr", "Slots & Margin (h) & Policy & Mean change (\\%) & Smallest & Largest \\\\"]
    write("s6-fleet-attr-by-cell.tex", header, rows, "results/fidelity/fleet-sensitivity-attr-by-cell.csv")
    o = read_csv("results/fidelity/origin-ratio-by-fleet.csv")
    rows = [f"{int(r.fleet)} & {int(r.hosts_per_region)} & {int(r.seed)} & {r.dyn_ratio:.2f} & {r.attr_ratio:.2f}"
            for r in o.itertuples()]
    header = ["rrrrr", "Fleet sized for (slots) & Hosts per region & Sample & Worst/best, dynamic & "
              "Worst/best, attributed \\\\"]
    write("s6-fleet-origin-ratio.tex", header, rows, "results/fidelity/origin-ratio-by-fleet.csv")


# ---------------------------------------------------------------- S7

def s7_subsets():
    sub_res, sub_data = Path("results/subsets"), Path("data/subsets")
    desc = read_csv(sub_data / "subsets.csv")
    for p in glob.glob(str(sub_res / "sub*_core_seed*.csv")):
        SOURCES.add(Path(p))
    for d in sub_data.glob("sub*/carbon_intensity.csv"):
        SOURCES.add(d)
    mean_ci, _ = asub.region_profiles(sub_data)
    loads = ph.seed_loads(sub_res)
    caps = ph.CAPS[5]
    red = {"dyn": read_csv(sub_res / "summary_dyn" / "space_reduction_by_set.csv")}
    rows = []
    for s in desc.itertuples():
        regs = s.regions.split("|")
        cells = []
        for cap in caps:
            hc = np.mean([100 * ph.filled_headroom([mean_ci[x] for x in regs], cap, L) for L in loads.values()])
            obs = red["dyn"][(red["dyn"].set == s.set) & (red["dyn"].total_capacity == cap)].red
            if len(obs) != 1:
                raise SystemExit(f"{s.set} cap {cap}: expected one dynamic reduction, found {len(obs)}")
            cells.append(f"{obs.iloc[0]:.1f} ({hc:.1f})")
        rows.append(f"{s.set} & {texregions(regs)} & {s.dominance:.3f} & {s.spread:.2f} & "
                    + " & ".join(cells))
    header = ["lllr" + "r" * len(caps),
              "& & & & \\multicolumn{%d}{c}{Reduction, dynamic (\\%%), and $\\mathcal{H}$ in brackets, by slots} \\\\"
              % len(caps),
              "\\cmidrule(lr){5-%d}" % (4 + len(caps)),
              "Set & Regions & Dominance & Spread & " + " & ".join(str(c) for c in caps) + " \\\\"]
    write("s7-subsets.tex", header, rows,
          "results/subsets/summary_dyn/space_reduction_by_set.csv; H_c recomputed as in analyze_subsets.py")


# ---------------------------------------------------------------- S8 to S10

def scored(round_dir, wl):
    return read_csv(Path("results") / round_dir / wl / "score" / "holdout-scored.csv")


def s8_calibration():
    rows = []
    for form, rd in ROUNDS:
        az, hw = scored(rd, "azure"), scored(rd, "huawei")
        cols = ["cal_a_dyn", "cal_b_dyn", "cal_a_attr", "cal_b_attr"]
        ca = az.groupby("util_rank")[cols].first()
        ch = hw.groupby("util_rank")[cols].first()
        if not np.allclose(ca.values, ch.values):
            raise SystemExit(f"{rd}: Azure and Huawei predictions use different calibrations")
        if (az.groupby("util_rank")[cols].nunique() > 1).any().any():
            raise SystemExit(f"{rd}: more than one calibration per capacity level")
        for rank, r in ca.iterrows():
            rows.append(f"{form} & {rank + 1} & {ph.CAPS[5][rank]} & {tx(r.cal_a_dyn, 2)} & {r.cal_b_dyn:.3f} & "
                        f"{tx(r.cal_a_attr, 2)} & {r.cal_b_attr:.3f}")
        rows.append("\\addlinespace")
    rows.pop()
    header = ["lrrrrrr",
              "& & & \\multicolumn{2}{c}{Dynamic} & \\multicolumn{2}{c}{Attributed} \\\\",
              "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
              "Form & Level & Calibration slots & $a_k$ & $b_k$ & $a_k$ & $b_k$ \\\\"]
    write("s8-calibration.tex", header, rows, "cal_a_* and cal_b_* in results/holdout-*/*/score/holdout-scored.csv")


def s9_holdout():
    for form, rd in ROUNDS:
        for wl_name, wl in WORKLOADS:
            m = scored(rd, wl)
            rows = []
            for st, g in m.groupby("set", sort=True):
                g = g.sort_values("util_rank")
                if len(g) != 4:
                    raise SystemExit(f"{rd}/{wl} {st}: {len(g)} capacity levels scored, expected 4")
                regs = g.regions.iloc[0].split("|")
                cells = [f"{r.pred_dyn:.1f} / {r.dyn:.1f}" for r in g.itertuples()]
                rows.append(f"{st} & {texregions(regs)} & " + " & ".join(cells))
            header = ["ll" + "r" * 4,
                      "& & \\multicolumn{4}{c}{Calibrated prediction / observed reduction, dynamic (\\%)} \\\\",
                      "\\cmidrule(lr){3-6}",
                      "Set & Regions & Level 1 & Level 2 & Level 3 & Level 4 \\\\"]
            write(f"s9-holdout-{rd.split('-')[1]}-{wl}.tex", header, rows,
                  f"results/{rd}/{wl}/score/holdout-scored.csv, {form.lower()} form, {wl_name}")


def s10_levels():
    rows = []
    for form, rd in ROUNDS:
        for wl_name, wl in WORKLOADS:
            lv = read_csv(Path("results") / rd / wl / "score" / "error-by-level.csv")
            for basis, name in [("dyn", "Dynamic"), ("attr", "Attributed")]:
                g = lv[lv.basis == basis].sort_values("util_rank")
                cells = [f"{r.mae_pp:.2f} ({r.max_abs_pp:.1f})" for r in g.itertuples()]
                if len(cells) != 4:
                    raise SystemExit(f"{rd}/{wl}: {len(cells)} capacity levels in error-by-level.csv")
                rows.append(f"{form} & {wl_name} & {name} & " + " & ".join(cells))
        rows.append("\\addlinespace")
    rows.pop()
    header = ["lll" + "r" * 4,
              "& & & \\multicolumn{4}{c}{Mean absolute error (maximum), percentage points} \\\\",
              "\\cmidrule(lr){4-7}",
              "Form & Workload & Basis & Level 1 & Level 2 & Level 3 & Level 4 \\\\"]
    write("s10-holdout-levels.tex", header, rows, "results/holdout-*/*/score/error-by-level.csv")


# ---------------------------------------------------------------- S11

def s11_monthly():
    s = read_csv("results/monthly-means-summary.csv")
    caps = ph.CAPS[5]
    rows = [f"{int(r.util_rank) + 1} ({caps[int(r.util_rank)]}) & {int(r.cells)} & {r.hc_abs_diff_median_pp:.2f} & "
            f"{r.hc_abs_diff_p90_pp:.2f} & {r.pred_abs_diff_median_pp:.2f} & {r.pred_abs_diff_p90_pp:.2f} & "
            f"{100 * r.same_cleanest_region_share:.1f} & {r.spearman_across_sets_median:.3f}"
            for r in s.itertuples()]
    header = ["lrrrrrrr",
              "& & \\multicolumn{2}{c}{$|\\Delta\\mathcal{H}|$ (pp)} & \\multicolumn{2}{c}{$|\\Delta$ prediction$|$ (pp)} & & \\\\",
              "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
              "Level (subset slots) & Cells & Median & 90th pct. & Median & 90th pct. & "
              "Same cleanest (\\%) & Rank corr. \\\\"]
    write("s11-monthly-means.tex", header, rows, "results/monthly-means-summary.csv")


# ---------------------------------------------------------------- main

def main():
    for p in [R1, HUAWEI, Path("results/bucket"), Path("results/fidelity"), Path("results/subsets"),
              Path("data/subsets"), Path("data/carboncast")]:
        need(p)
    for _, rd in ROUNDS:
        for _, wl in WORKLOADS:
            need(Path("results") / rd / wl / "score" / "holdout-scored.csv")
    print(f"writing to {OUT}")
    s1_violations()
    s2_exclusions()
    s3_origin()
    s4_capacity()
    s5_bucket()
    s6_fleet()
    s7_subsets()
    s8_calibration()
    s9_holdout()
    s10_levels()
    s11_monthly()
    src = pd.DataFrame([{"file": p.as_posix(),
                         "sha256": hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
                        for p in sorted(SOURCES)])
    src.to_csv(OUT / "supplement-sources.csv", index=False)
    print(f"  wrote {OUT / 'supplement-sources.csv'} ({len(src)} input files)")
    print(f"\n{len(list(OUT.glob('*.tex')))} tables written to {OUT}")


if __name__ == "__main__":
    main()
