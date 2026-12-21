"""Builds the manuscript's LaTeX tables from the CSV files written by scripts/analyze_c.py.

The main text gets compact tables that fit the text width at normal size;
the long tables go to the supplementary material as longtables, which break
across pages. Every number is copied from the formatted columns of the CSV
files; where a table drops the seed intervals to save width, the caption
states the largest interval it dropped, computed from the same files.

Usage, from the repository root:
    python scripts/make_tables.py

The tables are written to results/paper-c/latex-tables: one file per main-text
table and supplementary-tables.tex for the supplementary material.
"""

import argparse
import os
import re

import pandas as pd

PM = re.compile(r"\s*\$\\pm\$\s*([0-9.]+)")


def fail(msg):
    raise SystemExit(f"make_tables: {msg}")

# Supplementary tables in the order the main text first cites them; Table S<n> is position n here.
SUPP_ORDER = [
    "tab:rq1-payback", "tab:rq1-breakeven", "tab:rq2-full", "tab:rq3-summary-train", "tab:rq3-bases",
    "tab:rq3-summary-enet2021", "tab:capacity-dynamic", "tab:hostlevel-policies-eval",
    "tab:hostlevel-policies-train", "tab:consolidation-sensitivity", "tab:rq5", "tab:placement-dynamic",
    "tab:placement-added",
]


def supp_number(label):
    if label not in SUPP_ORDER:
        fail(f"{label} is not a supplementary table")
    return f"S{SUPP_ORDER.index(label) + 1}"


def read(results, name, split="eval"):
    path = os.path.join(results, f"paper-{split}", f"{name}-{split}.csv")
    if not os.path.isfile(path):
        fail(f"missing {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def strip_pm(series):
    """Drops the seed interval from 'x $\\pm$ y' strings; returns values and the largest y."""
    widest = 0.0
    out = []
    for v in series:
        m = PM.search(v)
        if m:
            widest = max(widest, float(m.group(1)))
            v = PM.sub("", v)
        out.append(v)
    return out, widest


def tex_escape(s):
    return s.replace("%", r"\%").replace("&", r"\&")


def write(path, text):
    with open(path, "w", newline="\n") as fh:
        fh.write(text)


def table(caption, label, colspec, header, rows, note=None, size="\\small"):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    note_tex = f"\n\\par\\smallskip\\parbox{{\\textwidth}}{{\\footnotesize {note}}}" if note else ""
    return (f"\\begin{{table}}[tbp]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabularx}}{{\\textwidth}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
            f"\\bottomrule\n\\end{{tabularx}}{note_tex}\n\\end{{table}}\n")


def longtable(caption, label, colspec, header, rows, ncols):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"{{\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{longtable}}{{{colspec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n"
            f"\\toprule\n{header} \\\\\n\\midrule\n\\endfirsthead\n"
            f"\\multicolumn{{{ncols}}}{{l}}{{\\footnotesize Table \\thetable, continued}}\\\\\n"
            f"\\toprule\n{header} \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n{body}\n"
            f"\\end{{longtable}}\n}}\n")


SHORT_POLICY = {
    "Migrate all": "Migrate all",
    "P2 (H = 24 h)": "P2 ($H$ = 24 h)",
    "P3 (EV and q = 0.5)": "P3 (EV and $q$ = 0.5)",
    "Oracle": "Oracle",
    "Hindsight-greedy": "Hindsight-greedy",
}
TINY_POLICY = {"Migrate all": "All", "P2 (H = 24 h)": "P2", "P3 (EV and q = 0.5)": "P3", "Hindsight-greedy": "HG"}
ABLATION = {
    "P3 as first fixed: q = 0.5, one check, persistence": "P3 first form: $q$ = 0.5, one check, persistence",
    "P3 q = 0.5, re-checks, persistence": "P3 $q$ = 0.5, re-checks, persistence",
    "P3 q = 0.5, re-checks, trailing gap": "P3 $q$ = 0.5, re-checks, trailing gap",
    "P3 EV only, re-checks, trailing gap": "P3 EV only, re-checks, trailing gap",
    "P3 EV and q = 0.9, re-checks, trailing gap": "P3 EV and $q$ = 0.9, re-checks, trailing gap",
    "P3 EV and q = 0.5, perfect carbon foresight": "P3 EV and $q$ = 0.5, perfect foresight",
    "Oracle, first proposal only": "Oracle, first proposal only",
}


def main_rq3_summary(results, out):
    d = read(results, "table-rq3-summary")
    d["mean"], widest = strip_pm(d["Mean net saving (%)"])
    rows = []
    for _, r in d.iterrows():
        name = SHORT_POLICY.get(r["Policy"]) or ABLATION.get(r["Policy"])
        if name is None:
            fail(f"unknown policy label {r['Policy']}")
        if r["Policy"] == "P3 as first fixed: q = 0.5, one check, persistence":
            rows.append([r"\midrule\multicolumn{6}{l}{\emph{Variants of P3 and the oracle}}"])
        rows.append([name, r["mean"], r["Median cell (%)"], r["Worst cell (%)"],
                     r["Cells losing (%)"], r["Of oracle mean (%)"]])
    rows = [r if len(r) > 1 else [r[0]] for r in rows]
    write(os.path.join(out, "tab-rq3-summary.tex"), table(
        "Policies over all 360 held-out settings (24 runs, 5 classes, 3 network energy values; attributed power, "
        "1~Gbit/s). Net saving in \\% of no-migration emissions, mean over 5 seeds "
        f"(widest 95\\% seed interval $\\pm${widest:.2f} points); setting statistics use the seed mean of each setting. "
        "Of oracle: mean as a share of the oracle's mean.",
        "tab:rq3-summary", r">{\raggedright\arraybackslash}Xrrrrr",
        "Policy & \\makecell[r]{Mean\\\\(\\%)} & \\makecell[r]{Median\\\\setting (\\%)} & \\makecell[r]{Worst\\\\setting (\\%)} & \\makecell[r]{Settings\\\\losing (\\%)} & \\makecell[r]{Of\\\\oracle (\\%)}",
        rows))


def main_rq3_breakdown(results, out):
    d = read(results, "table-rq3-breakdown-wide")
    path = os.path.join(results, "enet2021-paper-eval", "table-rq3-breakdown-wide-eval.csv")
    if not os.path.isfile(path):
        fail(f"missing {path}")
    d = pd.concat([d, pd.read_csv(path, dtype=str, keep_default_na=False)], ignore_index=True)
    d = d.assign(_e=d["kWh/GB"].astype(float)).sort_values(["Trace", "Region set", "_e"], kind="stable")
    d["kWh/GB"] = [f"{e:g}" + ("$^{a}$" if e == 0.0075 else "") for e in d["_e"]]
    cols = ["Migrate all", "P2 (H = 24 h)", "P3 (EV and q = 0.5)", "Oracle"]
    widest = 0.0
    for c in cols:
        d[c], w = strip_pm(d[c])
        widest = max(widest, w)
    rows = [[r["Trace"], r["Region set"], r["kWh/GB"]] + [r[c] for c in cols] for _, r in d.iterrows()]
    write(os.path.join(out, "tab-rq3-breakdown.tex"), table(
        "Net saving (\\% of no-migration emissions) by trace, region set and network energy, averaged over "
        "windows, classes and (Huawei) CPU levels (attributed power, 1~Gbit/s, held-out split; 5 seeds, "
        f"widest 95\\% seed interval $\\pm${widest:.1f} points). $^{{a}}$Level dated to "
        "2021, added after the held-out results.",
        "tab:rq3-breakdown", r"l>{\raggedright\arraybackslash}Xrrrrr",
        "Trace & Region set & kWh/GB & Migrate all & P2 & P3 & Oracle", rows))


def main_capacity(results, out):
    d = read(results, "table-capacity-attributed")
    d["mean"], widest = strip_pm(d["Mean net saving (%)"])
    order = ["Migrate all", "P2 (H = 24 h)", "P3 (EV and q = 0.5)", "Hindsight-greedy"]
    heads = list(dict.fromkeys(d["Headroom"]))
    rows = []
    for p in order:
        sub = d[d["Policy"] == p].set_index("Headroom")
        if len(sub) != len(heads):
            fail(f"capacity table: {p} lacks a headroom")
        cells = []
        for h in heads:
            cells += [sub.loc[h, "mean"], sub.loc[h, "Worst cell (%)"]]
        rows.append([TINY_POLICY[p]] + cells)
    heads_tex = ["$\\infty$" if h == "unlimited" else h for h in heads]
    head = ("& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Headroom {h}}}" for h in heads_tex) + r" \\" + "\n"
            + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(heads))) + "\n"
            + "Policy & " + " & ".join(["Mean & Worst"] * len(heads)))
    write(os.path.join(out, "tab-capacity.tex"), table(
        "Policies under finite capacity (attributed power, 1~Gbit/s, held-out split). Each region keeps its own "
        "peak home demand and offers migrated VMs a headroom of that peak. Mean net saving and worst setting (\\% of "
        "no-migration emissions) over 360 settings per headroom, 50,000-VM samples and 5 seeds; "
        f"widest 95\\% seed interval $\\pm${widest:.2f} points. All: migrate all; P2: $H$ = 24 h; "
        "P3: EV and $q$ = 0.5; HG: hindsight-greedy reference, not an upper bound under capacity.",
        "tab:capacity", r">{\raggedright\arraybackslash}Xrrrrrrrr", head, rows,
        size="\\footnotesize\\setlength{\\tabcolsep}{4pt}"))


PLACE_ORDER = [("Random", "P3 (EV and q = 0.5)"), ("Carbon-aware", "No migration"), ("Carbon-aware", "P2 (H = 24 h)"),
               ("Carbon-aware", "P3 (EV and q = 0.5)"), ("Carbon-aware", "Migrate all"),
               ("Carbon-aware", "Hindsight-greedy")]


def main_placement(results, out):
    d = read(results, "table-placement-attributed")
    d["mean"], widest = strip_pm(d["Mean saving (%)"])
    rows = []
    last = None
    for (regions, head), g in d.groupby(["Regions", "Headroom"], sort=False):
        g = g.set_index(["Placement", "Migration"])
        missing = [k for k in PLACE_ORDER if k not in g.index]
        if missing:
            fail(f"placement table: {regions}, headroom {head} lacks {missing[0]}")
        label, last = ("" if regions == last else regions), regions
        rows.append([label,
                     "$\\infty$" if head == "unlimited" else head]
                    + [g.loc[k, "mean"] for k in PLACE_ORDER]
                    + [g.loc[("Carbon-aware", "No migration"), "Arrivals off first choice (%)"]])
    head = (" & & \\multicolumn{1}{c}{Random} & \\multicolumn{5}{c}{Carbon-aware placement} & \\\\\n"
            "\\cmidrule(lr){3-3}\\cmidrule(lr){4-8}\n"
            "Regions & \\makecell[l]{Head-\\\\room} & + P3 & Alone & + P2 & + P3 & + All & + HG & "
            "\\makecell[r]{Off\\\\cleanest (\\%)}")
    write(os.path.join(out, "tab-placement.tex"), table(
        "Carbon-aware placement and migration under finite capacity (attributed power, 1~Gbit/s, held-out "
        "split; added after the other stages' held-out results). Saving in \\% of random placement with no "
        "migration, over the life of every sampled VM. Each region holds (1 + headroom) times its peak demand "
        "with every VM at its random home; every VM present counts. Mean over 120 (no BPAT) or 240 (with BPAT) "
        f"settings and 5 seeds; widest 95\\% seed interval $\\pm${widest:.2f} points. Off cleanest: arrivals "
        "placed outside the cleanest region (placement alone). All: migrate all; P2: $H$ = 24 h; "
        "P3: EV and $q$ = 0.5; HG: hindsight-greedy.",
        "tab:placement", r"l>{\raggedright\arraybackslash}Xrrrrrrr", head, rows,
        size="\\footnotesize\\setlength{\\tabcolsep}{4pt}"))


def main_hypotheses(results, out):
    d = read(results, "placement-hypotheses")
    rows = []
    for _, r in d.iterrows():
        h = r["headroom"]
        h = "all" if h == "all" else ("$\\infty$" if h == "inf" else f"{float(h):g}")
        e = r["e_net_kwh_per_gb"]
        e = "all" if e == "all" else f"{float(e):g}"
        def f(x, k=2):
            return "" if x in ("", "nan") else f"{float(x):.{k}f}".replace("-", "$-$")
        if r["hypothesis"] == "H5":
            test = (f"alone {f(r['placement_alone_pct'])} vs.\\ random + P3 {f(r['random_p3_pct'])} "
                    f"(ratio {f(r['share_of_random_p3'])}); P3 adds {f(r['p3_added_pts'])}")
        elif r["hypothesis"] == "H6":
            test = f"P3 adds {f(r['p3_added_pts'])}; worst setting {f(r['p3_added_worst_cell_pts'])}"
        else:
            test = f"alone {f(r['placement_alone_pct'])} vs.\\ + all {f(r['carbon_all_pct'])}"
        rows.append([r["hypothesis"], {"attributed": "attr.", "dynamic": "dyn."}[r["power_basis"]], h, e, test,
                     "yes" if r["holds"] == "True" else "no"])
    write(os.path.join(out, "tab-placement-hypotheses.tex"), table(
        "Tests of H5 to H7 on the held-out split, recorded before any placement result and scored by script. "
        "Savings in \\% and additions in points, of random placement with no migration; means over settings. "
        "H5: sets with BPAT, finite headroom; H6: six regions, all headrooms; H7: all sets, 0.06~kWh/GB. "
        "attr.: attributed; dyn.: dynamic.",
        "tab:placement-hypotheses", r"llll>{\raggedright\arraybackslash}Xl",
        "H & Basis & \\makecell[l]{Head-\\\\room} & kWh/GB & Quantities tested & Holds", rows,
        size="\\footnotesize\\setlength{\\tabcolsep}{4pt}"))


SHORT_ACCOUNTING = {
    "CloudSim replay, no consolidation": "CloudSim replay, no consolidation",
    "Host simulator, consolidation at 50%": "Host simulator, consolidation at 0.5",
    "Ideal packing (exploratory)": "Ideal packing (exploratory)",
}


def main_hostlevel(results, out):
    d = read(results, "table-hostlevel-criteria")
    rows = [[r["Basis"], SHORT_ACCOUNTING[r["Host-level accounting"]], r["Order kept"], r["Order kept, amended"],
             r["Gap, median (points)"], r["Gap, range (points)"]] for _, r in d.iterrows()]
    write(os.path.join(out, "tab-hostlevel.tex"), table(
        "Host-level against planner net saving (held-out split; Azure, four sites, January, 50,000 VMs, seed 1; "
        "32 comparisons per basis). Order kept: comparisons with the planner's sign (P3 against P2; P2, P3 and "
        "the hindsight-greedy reference against migrate-all). Amended: only comparisons whose planner "
        "difference exceeds $T$ = 0.64 points (decided after the training results). Gap: host level minus "
        "planner, in points.",
        "tab:hostlevel", r"l>{\raggedright\arraybackslash}Xrrrr",
        "Basis & Host-level accounting & \\makecell[r]{Order\\\\kept} & \\makecell[r]{Kept,\\\\amended} & \\makecell[r]{Gap,\\\\median} & \\makecell[r]{Gap,\\\\range}", rows))


CONS_ROWS = [("Moves", "Moves"), ("Move carbon (kg)", "Move carbon (kg)"), ("Hosts emptied", "Hosts emptied"),
             ("Paid back (%)", "Hosts paid back (\\%)"), ("Median payback (s)", "Median payback (s)"),
             ("90th pct payback (s)", "90th pct.\\ payback (s)"),
             ("Attributed saving (%)", "Attributed saving (\\%)"), ("Dynamic saving (%)", "Dynamic saving (\\%)")]


def main_consolidation(results, out):
    d = read(results, "table-consolidation")
    keys = list(zip(d["Threshold"], d["Class"]))
    rows = [[label] + list(d[col]) for col, label in CONS_ROWS]
    head = "Threshold & " + " & ".join(t for t, _ in keys) + r" \\" + "\nClass & " + " & ".join(c for _, c in keys)
    write(os.path.join(out, "tab-consolidation.tex"), table(
        "Consolidation inside each region, no migration between regions (held-out split). A host is lightly "
        "loaded when its allocated cores and memory are both below the threshold, checked hourly. Payback: the "
        "moves' carbon against 230~W of idle power saved until the host is reused. Savings are relative to "
        "the same run without consolidation.",
        "tab:consolidation", r">{\raggedright\arraybackslash}Xrrrrrr", head, rows))


def main_rq2(results, out):
    """Summary of the full RQ2 supplementary table by network energy: one row per level, 20 combinations each."""
    d = read(results, "table-rq2-prevalence-1gbps")
    path = os.path.join(results, "enet2021-paper-eval", "table-rq2-prevalence-1gbps-eval.csv")
    if not os.path.isfile(path):
        fail(f"missing {path}")
    d = pd.concat([d, pd.read_csv(path, dtype=str, keep_default_na=False)], ignore_index=True)
    for c in ["e_net_kwh_per_gb", "paid_pct_mean", "net_all_pct_mean", "net_oracle_pct_mean"]:
        d[c] = d[c].astype(float)

    def pct(x):
        return f"{x:,.1f}".replace("-", "$-$")

    rows = []
    for e, g in d.groupby("e_net_kwh_per_gb", sort=True):
        if len(g) != 20:
            fail(f"expected 20 combinations at {e} kWh/GB, found {len(g)}")
        label = f"{e:g}" + ("$^{a}$" if e == 0.0075 else "")
        losing = int((g["net_all_pct_mean"] < 0).sum())
        rows.append([label,
                     f"{pct(g['paid_pct_mean'].min())} to {pct(g['paid_pct_mean'].max())}",
                     f"{losing} of 20",
                     pct(g["net_all_pct_mean"].min()),
                     f"{pct(g['net_oracle_pct_mean'].min())} to {pct(g['net_oracle_pct_mean'].max())}"])
    write(os.path.join(out, "tab-rq2.tex"), table(
        "Proposed migrations that pay back, by network energy (attributed power, 1~Gbit/s, held-out split; "
        "20 combinations of trace, region set and class per level, each the mean over 5 seeds). Paying back: "
        "share of first proposals that pay back before the VM ends. Migrate all: combinations in which migrating "
        "every proposal loses carbon, and its worst combination. Paying-back moves only: net saving when only "
        "the proposals that pay back are migrated. Net savings in \\% of no-migration emissions. "
        "$^{a}$Level dated to 2021, added after the held-out results. Full values in Supplementary "
        f"Table~{supp_number('tab:rq2-full')}.",
        "tab:rq2", r"l>{\raggedright\arraybackslash}Xrrr",
        "kWh/GB & \\makecell[l]{Paying\\\\back (\\%)} & \\makecell[r]{Migrate all:\\\\combinations\\\\losing} & "
        "\\makecell[r]{Migrate all:\\\\worst (\\%)} & \\makecell[r]{Paying-back\\\\moves only (\\%)}",
        rows))


def supp_tables(results, out):
    parts = []
    d = read(results, "table-rq1-payback-1gbps")
    rows = [[r["Trace"], r["Region set"], r["Class"], r["kWh/GB"], r["Median payback (h)"], r["Within 24 h (%)"],
             r["Within 168 h (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Payback time of one migration at 1~Gbit/s, attributed power, held-out split. Decision-hour-weighted "
        "median over region pairs and VM types of the per-pair, per-type median, and weighted shares of decision "
        "hours whose migration pays back within 24 h and 168 h.",
        "tab:rq1-payback", "lllrrrr",
        "Trace & Set & Class & kWh/GB & \\makecell[r]{Median\\\\payback (h)} & \\makecell[r]{Within\\\\24 h (\\%)} & \\makecell[r]{Within\\\\168 h (\\%)}", rows, 7))
    d = read(results, "table-rq1-breakeven-wide")
    rows = [[r["Trace"], r["Region set"], r["Class"], r["1 h"], r["6 h"], r["24 h"], r["168 h"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Break-even network energy (kWh/GB) at which a migration's carbon cost equals its saving within each "
        "horizon, attributed power, held-out split; decision-hour-weighted median. A negative value means the "
        "server-side energy alone exceeds the saving within that horizon.",
        "tab:rq1-breakeven", "lllrrrr", "Trace & Set & Class & 1 h & 6 h & 24 h & 168 h", rows, 7))
    d = read(results, "table-rq2-prevalence-1gbps")
    rows = [[r["Trace"], r["Region set"], r["Class"], r["kWh/GB"], r["Paying back (%)"], r["Migrate all (%)"],
             r["Oracle (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Share of first proposals that pay back before the VM ends, and net saving as a percentage of "
        "no-migration emissions when every proposal is migrated or only those that pay back (oracle). "
        "Attributed power, 1~Gbit/s, held-out split; mean and 95\\% interval over 5 seeds.",
        "tab:rq2-full", "lllrrrr",
        "Trace & Set & Class & kWh/GB & \\makecell[r]{Paying\\\\back (\\%)} & \\makecell[r]{Migrate\\\\all (\\%)} & \\makecell[r]{Oracle\\\\(\\%)}", rows, 7))
    d = read(results, "table-rq5-downtime-wide")
    rows = [[r["Hot set"], r["Class"], r["Gbps"], r["cap 0.1 s"], r["cap 0.5 s"], r["cap 1 s"], r["cap 5 s"]]
            for _, r in d.iterrows()]
    parts.append(longtable(
        "Share of the oracle carbon saving lost (\\%) when Interactive VMs may migrate only if their downtime "
        "stays under the limit. Azure, attributed power, 0.004~kWh/GB, held-out split; mean over 5 seeds.",
        "tab:rq5", "llrrrrr", "Final round & Class & Gbit/s & 0.1 s & 0.5 s & 1 s & 5 s", rows, 7))
    d = read(results, "table-rq3-summary", "train")
    rows = [[tex_escape(SHORT_POLICY.get(r["Policy"]) or ABLATION.get(r["Policy"]) or r["Policy"]),
             r["Mean net saving (%)"], r["Median cell (%)"], r["Worst cell (%)"], r["Cells losing (%)"],
             r["Of oracle mean (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Policies over all 360 training settings, attributed power, 1~Gbit/s; same layout as the main-text "
        "table of held-out results. The headline variants were selected on these settings.",
        "tab:rq3-summary-train", r"p{0.3\textwidth}rrrrr",
        "Policy & \\makecell[r]{Mean\\\\(\\%)} & \\makecell[r]{Median\\\\setting (\\%)} & \\makecell[r]{Worst\\\\setting (\\%)} & \\makecell[r]{Settings\\\\losing (\\%)} & \\makecell[r]{Of\\\\oracle (\\%)}", rows, 6))
    d = read(results, "table-capacity-dynamic")
    rows = [[r["Headroom"], SHORT_POLICY[r["Policy"]], r["Mean net saving (%)"], r["Worst cell (%)"],
             r["Cells losing (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Policies under finite capacity, dynamic power, 1~Gbit/s, held-out split; 360 settings per headroom, "
        "50,000 sampled VMs, mean with 95\\% interval over 5 seeds.",
        "tab:capacity-dynamic", "llrrr",
        "Headroom & Policy & \\makecell[r]{Mean net\\\\saving (\\%)} & \\makecell[r]{Worst\\\\setting (\\%)} & \\makecell[r]{Settings\\\\losing (\\%)}", rows, 5))
    for split, which in (("eval", "held-out"), ("train", "training")):
        d = read(results, "table-hostlevel-policies", split)
        rows = [[{"attributed": "attr.", "dynamic": "dyn."}[r["Basis"]], r["Class"], r["kWh/GB"], r["Headroom"].replace("unlimited", "$\\infty$"),
                 TINY_POLICY[r["Policy"]], r["Migrated"], r["Planner (%)"], r["CloudSim (%)"], r["Consolidation (%)"]]
                for _, r in d.iterrows()]
        parts.append(longtable(
            f"Net saving (\\% of the planner's baseline) per replay, {which} split: planner, CloudSim replay "
            "without consolidation, and host simulator with consolidation at 0.5. attr.: attributed; dyn.: "
            "dynamic; All: migrate all; P2: $H$ = 24 h; P3: EV and $q$ = 0.5; HG: hindsight-greedy.",
            f"tab:hostlevel-policies-{split}", "lllll rrrr",
            "Basis & Class & kWh/GB & \\makecell[l]{Head-\\\\room} & Policy & Migrated & \\makecell[r]{Planner\\\\(\\%)} & \\makecell[r]{CloudSim\\\\(\\%)} & \\makecell[r]{Consoli-\\\\dation (\\%)}", rows, 9))
    d = read(results, "table-consolidation-sensitivity")
    rows = [[r["Class"], r["kWh/GB"], TINY_POLICY[r["Policy"]], r["Planner (%)"], r["No consolidation (%)"],
             r["Threshold 0.3 (%)"], r["Threshold 0.5 (%)"], r["Threshold 0.7 (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Host-level net saving (\\% of the planner's baseline) of P2 and P3 at headroom 0.5, attributed power, "
        "held-out split, against the consolidation threshold. P2: $H$ = 24 h; P3: EV and $q$ = 0.5.",
        "tab:consolidation-sensitivity", "llll rrrr",
        "Class & kWh/GB & Policy & \\makecell[r]{Planner\\\\(\\%)} & \\makecell[r]{No consoli-\\\\dation (\\%)} & \\makecell[r]{Threshold\\\\0.3 (\\%)} & \\makecell[r]{Threshold\\\\0.5 (\\%)} & \\makecell[r]{Threshold\\\\0.7 (\\%)}", rows, 8))
    d = read(results, "table-placement-dynamic")
    d["Mean saving (%)"], widest_pd = strip_pm(d["Mean saving (%)"])
    rows = [[r["Regions"].replace("with ", ""), r["Headroom"].replace("unlimited", "$\\infty$"),
             {"Random": "rand.", "Carbon-aware": "carbon"}[r["Placement"]],
             TINY_POLICY.get(r["Migration"], "None" if r["Migration"] == "No migration" else r["Migration"]),
             r["Mean saving (%)"], r["Worst cell (%)"], r["Cells losing (%)"], r["VMs migrated (%)"]]
            for _, r in d.iterrows()]
    parts.append(longtable(
        "Placement and migration under finite capacity, dynamic power, 1~Gbit/s, held-out split. Saving in \\% of "
        "the emissions of random placement with no migration; mean over 5 seeds (widest 95\\% seed interval "
        f"$\\pm${widest_pd:.2f} points). rand.: random; carbon: "
        "carbon-aware; BPAT: with BPAT. All: migrate "
        "all; P2: $H$ = 24 h; P3: EV and $q$ = 0.5; HG: hindsight-greedy.",
        "tab:placement-dynamic", "llllrrrr",
        "Regions & \\makecell[l]{Head-\\\\room} & \\makecell[l]{Place-\\\\ment} & \\makecell[l]{Migra-\\\\tion} & \\makecell[r]{Mean\\\\saving (\\%)} & \\makecell[r]{Worst\\\\setting (\\%)} & \\makecell[r]{Settings\\\\losing (\\%)} & \\makecell[r]{VMs\\\\migrated (\\%)}", rows, 8))
    d = read(results, "table-placement-added")
    rows = [[r["Regions"], {"attributed": "attr.", "dynamic": "dyn."}[r["Power"]],
             r["Headroom"].replace("unlimited", "$\\infty$"), TINY_POLICY[r["Migration"]], r["Added (points)"],
             r["Worst cell (points)"], r["Cells below zero (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "What each migration rule adds on top of carbon-aware placement, in points of the emissions of random "
        "placement with no migration, 1~Gbit/s, held-out split; mean with 95\\% interval over 5 seeds. attr.: "
        "attributed; dyn.: dynamic; All: migrate all; P2: $H$ = 24 h; P3: EV and $q$ = 0.5; HG: hindsight-greedy.",
        "tab:placement-added", "llllrrr",
        "Regions & Basis & \\makecell[l]{Head-\\\\room} & Rule & \\makecell[r]{Added\\\\(points)} & \\makecell[r]{Worst\\\\setting} & \\makecell[r]{Settings below\\\\zero (\\%)}", rows, 7))
    path = os.path.join(results, "enet2021-paper-eval", "table-rq3-summary-eval.csv")
    if not os.path.isfile(path):
        fail(f"missing {path}")
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = [[tex_escape(SHORT_POLICY.get(r["Policy"]) or ABLATION.get(r["Policy"]) or r["Policy"]),
             r["Mean net saving (%)"], r["Median cell (%)"], r["Worst cell (%)"], r["Cells losing (%)"],
             r["Of oracle mean (%)"]] for _, r in d.iterrows()]
    parts.append(longtable(
        "Policies at the network energy level dated to 2021 (0.0075~kWh/GB, added after the held-out results) "
        "over the 120 held-out settings (24 runs, 5 workload classes), attributed power, 1~Gbit/s; same layout as the "
        "main-text table. Mean with 95\\% interval over 5 seeds.",
        "tab:rq3-summary-enet2021", r"p{0.3\textwidth}rrrrr",
        "Policy & \\makecell[r]{Mean\\\\(\\%)} & \\makecell[r]{Median\\\\setting (\\%)} & \\makecell[r]{Worst\\\\setting (\\%)} & \\makecell[r]{Settings\\\\losing (\\%)} & \\makecell[r]{Of\\\\oracle (\\%)}", rows, 6))
    b = pd.read_csv(os.path.join(results, "paper-eval", "table-rq3-bases-eval.csv"))
    sp = pd.read_csv(os.path.join(results, "paper-eval", "table-rq3-spread-eval.csv"))
    abbr = {"Migrate all": "All", "P2 (H = 24 h)": "P2", "P3 (EV and q = 0.5)": "P3", "Oracle": "Oracle"}
    sets = {"four sites": "4 sites", "seven regions": "7 regions", "six regions": "6 regions"}
    rows = [[{"attributed": "attr.", "dynamic": "dyn."}[r.power_basis], "all 360", abbr[r.policy],
             f"{r.mean_pct:.2f}".replace("-", "$-$"), f"{r.worst_cell_pct:.2f}".replace("-", "$-$"),
             f"{100 * r.share_cells_losing:.1f}", f"{100 * r.share_of_oracle_mean:.1f}".replace("-", "$-$")]
            for r in b.itertuples()]
    rows += [[{"attributed": "attr.", "dynamic": "dyn."}[r.power_basis], f"{sets[r.region_set]}, {r.window[:3]}",
              "P3", f"{r.p3_mean_pct:.2f}", "", "", f"{100 * r.p3_share_of_oracle:.1f}"]
             for r in sp.itertuples()]
    parts.append(longtable(
        "Policies over the 360 held-out settings on both power bases, and P3 for each combination of region set and "
        "window (60 settings each), attributed power and 1~Gbit/s unless the basis says otherwise. Net saving in \\% "
        "of no-migration emissions, mean over 5 seeds; setting statistics use the seed mean of each setting; of oracle: "
        "mean as a share of the oracle's mean over the same settings. attr.: attributed; dyn.: dynamic; All: migrate all; "
        "P2: $H$ = 24 h; P3: EV and $q$ = 0.5; Jan and Jul: windows from 4 January and 5 July 2021.",
        "tab:rq3-bases", "lllrrrr",
        "Basis & Settings & Policy & \\makecell[r]{Mean\\\\(\\%)} & \\makecell[r]{Worst\\\\setting (\\%)} & \\makecell[r]{Settings\\\\losing (\\%)} & \\makecell[r]{Of\\\\oracle (\\%)}", rows, 7))
    by_label = {}
    for part in parts:
        m = re.search(r"\\label\{([^}]+)\}", part)
        if not m:
            fail("a supplementary table has no label")
        by_label[m.group(1)] = part
    if sorted(by_label) != sorted(SUPP_ORDER):
        fail(f"supplementary labels {sorted(by_label)} do not match SUPP_ORDER")
    write(os.path.join(out, "supplementary-tables.tex"), "\n".join(by_label[k] for k in SUPP_ORDER))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    ap.add_argument("--out", default=os.path.join("results", "paper-c", "latex-tables"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    main_rq2(args.results, args.out)
    main_rq3_summary(args.results, args.out)
    main_rq3_breakdown(args.results, args.out)
    main_capacity(args.results, args.out)
    main_hostlevel(args.results, args.out)
    main_consolidation(args.results, args.out)
    main_placement(args.results, args.out)
    main_hypotheses(args.results, args.out)
    supp_tables(args.results, args.out)
    print(f"wrote the main-text tables and supplementary-tables.tex to {args.out}")


if __name__ == "__main__":
    main()
