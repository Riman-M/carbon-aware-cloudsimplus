"""Tables and figures for Paper C from the committed result files.

Reads results/paper-c (offline-<split>-*, policy-<split>-*, capacity-<split>-*,
replay-<split> and rq4-<split> folders, and noise-threshold-train) and
writes every table as CSV and LaTeX and every figure as PDF and PNG into
results/paper-c/paper-<split>. Nothing is recomputed from the traces: every
number comes from the result files, and manifest-<split>.csv lists each input
file with its SHA-256. The hash is taken after turning Windows line endings
into Unix ones, so it is the same for a Windows working copy and for the file
as git stores it.

Conventions (also printed in the LaTeX captions):
  - Region sets: "with BPAT" pools the four-site and seven-region sets, "no
    BPAT" is the six-region set. Both seasonal windows are pooled.
  - Huawei results pool the three assumed CPU levels with equal weight.
  - Policy and prevalence numbers use attributed power and 1 Gbps unless a
    table says otherwise.
  - Seed intervals: for each of the 5 seeds the metric is averaged over the
    runs in a group; the table gives the mean over seeds and a 95% t interval
    (t = 2.776, 4 degrees of freedom). The interval covers only the random
    home-region assignment, not the choice of window or region set.
  - RQ1 statistics are decision-hour-weighted medians over region pairs and
    VM types of the per-pair, per-type medians in the rq1 files.
  - Simulator stage: capacity tables use all 24 capacity runs; the host-level
    tables use the fixed replay cells (Azure, four sites, January, seed 1).
    The order criteria are recomputed here from the per-policy files: the
    original counts every comparison, the amended one (decided after the
    training results) only those where the planner's two policies differ by
    more than the noise threshold T from noise-threshold-train.

Usage:
    python scripts\\analyze_c.py --results results\\paper-c --split eval
    python scripts\\analyze_c.py --results results\\paper-c --split train
"""

import argparse
import glob
import hashlib
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T95_DF4 = 2.776
SEEDS = [1, 2, 3, 4, 5]
E_NET = (0.0, 0.004, 0.06)
CLASSES = ("idle", "tpcc", "dbench", "linpack", "specweb")
EXPECTED_RUNS = 24

# Policy variants named in the paper. Keys are (policy, parameter, checks, ci_knowledge).
FROZEN_P3 = ("p3", "EV and q=0.5", "recheck", "trailing24")
FROZEN_P2 = ("p2", "H=24h", "recheck", "trailing24")
MAIN_POLICIES = {
    ("all", "", "once", "not used"): "Migrate all",
    FROZEN_P2: "P2 (H = 24 h)",
    FROZEN_P3: "P3 (EV and q = 0.5)",
    ("oracle", "", "recheck", "not used"): "Oracle",
}
ABLATIONS = {
    ("p3", "q=0.5", "once", "persistence"): "P3 as first fixed: q = 0.5, one check, persistence",
    ("p3", "q=0.5", "recheck", "persistence"): "P3 q = 0.5, re-checks, persistence",
    ("p3", "q=0.5", "recheck", "trailing24"): "P3 q = 0.5, re-checks, trailing gap",
    ("p3", "EV", "recheck", "trailing24"): "P3 EV only, re-checks, trailing gap",
    ("p3", "EV and q=0.9", "recheck", "trailing24"): "P3 EV and q = 0.9, re-checks, trailing gap",
    ("p3", "EV and q=0.5", "recheck", "perfect"): "P3 EV and q = 0.5, perfect carbon foresight",
    ("oracle", "", "once", "not used"): "Oracle, first proposal only",
}

# Simulator-stage policy keys (capacity planner, replay, RQ4). Under capacity the oracle is a
# hindsight-greedy reference, not an upper bound.
SIM_POLICIES = {"all": "Migrate all", "p2": "P2 (H = 24 h)", "p3": "P3 (EV and q = 0.5)", "oracle": "Hindsight-greedy"}
HEADROOMS = (0.25, 0.5, 1.0, float("inf"))
ORDER_PAIRS = [("p3", "p2"), ("p2", "all"), ("p3", "all"), ("oracle", "all")]
SIM_CELL = ["power_basis", "workload_class", "e_net_kwh_per_gb", "headroom"]

# Validated categorical slots (dataviz reference palette, light mode, adjacent pairs pass;
# two slots fall below 3:1 contrast, so every figure has a table with the same numbers).
POLICY_COLORS = {"Migrate all": "#257de0", "P2 (H = 24 h)": "#f47230",
                 "P3 (EV and q = 0.5)": "#00b894", "Oracle": "#6a4ce2", "Hindsight-greedy": "#6a4ce2"}
ORDINAL_BLUE = ("#84b9f3", "#257de0", "#0f4a96")
TRACE_COLORS = {"Azure": "#257de0", "Huawei": "#f47230"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


# ---------------------------------------------------------------- inputs

LABEL = re.compile(r"^(?P<kind>rq\d-[a-z-]+?)-(?P<workload>azure|huawei-cpu\d+)-(?P<regions>[a-z-]+?)"
                   r"-(?P<basis>lifecycle|direct)-(?P<date>\d{8})-(?P<split>train|eval)\.csv$")


def parse(path):
    m = LABEL.match(os.path.basename(path))
    if not m:
        fail(f"unexpected file name {path}")
    g = m.groupdict()
    g["trace"] = "Azure" if g["workload"] == "azure" else "Huawei"
    g["set"] = "with BPAT" if "bpat" in g["regions"].split("-") else "no BPAT"
    g["window"] = {"20210104": "January", "20210705": "July"}.get(g["date"])
    if g["window"] is None:
        fail(f"unknown window in {path}")
    return g


def load(results, split, stage, kind, manifest):
    files = sorted(glob.glob(os.path.join(results, f"{stage}-{split}-*", f"{kind}-*-{split}.csv")))
    if not files:
        fail(f"no {kind} files for split {split} under {results}")
    parts = []
    for f in files:
        meta = parse(f)
        if meta["kind"] != kind:
            continue
        with open(f, "rb") as fh:
            content = fh.read().replace(b"\r\n", b"\n")
        manifest.append({"file": os.path.relpath(f, results).replace(os.sep, "/"),
                         "sha256_lf": hashlib.sha256(content).hexdigest()})
        d = pd.read_csv(f, keep_default_na=False, na_values=[""])
        if "parameter" in d.columns:
            d["parameter"] = d["parameter"].fillna("")
        for key in ("trace", "set", "window", "workload", "regions"):
            d[key] = meta[key]
        d["run"] = os.path.basename(f)[len(kind) + 1:-len(f"-{split}.csv")]
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    runs = out["run"].nunique()
    if kind in ("rq1-payback", "rq1-breakeven-enet", "rq2-proposals", "rq3-policies", "rq3-survival") \
            and runs != EXPECTED_RUNS:
        fail(f"{kind}: expected {EXPECTED_RUNS} runs for split {split}, found {runs}")
    return out


# ---------------------------------------------------------------- statistics

def seed_ci(frame, group, value):
    """Mean over seeds of the per-seed mean over runs, with a 95% t interval."""
    per_seed = frame.groupby(group + ["seed"], as_index=False)[value].mean()
    n = per_seed.groupby(group)["seed"].nunique()
    if (n != len(SEEDS)).any():
        fail(f"{value}: some groups do not have {len(SEEDS)} seeds")
    agg = per_seed.groupby(group)[value].agg(["mean", "std"]).reset_index()
    agg["ci95"] = T95_DF4 * agg["std"] / np.sqrt(len(SEEDS))
    return agg.drop(columns="std").rename(columns={"mean": f"{value}_mean", "ci95": f"{value}_ci95"})


def weighted_median(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = ~np.isnan(v) & (w > 0)
    v, w = v[keep], w[keep]
    if len(v) == 0:
        return np.nan
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, 0.5 * cum[-1])])


def weighted_mean(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = ~np.isnan(v) & (w > 0)
    return float(np.sum(v[keep] * w[keep]) / np.sum(w[keep])) if keep.any() else np.nan


# ---------------------------------------------------------------- output helpers

def fmt(x, digits=1):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if np.isinf(x):
        return "$\\infty$"
    return f"{x:.{digits}f}".replace("-", "$-$")


def pm(mean, ci, digits=1):
    return f"{fmt(mean, digits)} $\\pm$ {fmt(ci, digits)}"


def write_table(out, name, frame, latex_cols, caption, label):
    frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    if not latex_cols:
        return
    head = " & ".join(c.replace("%", "\\%") for c in latex_cols) + " \\\\"
    rows = [" & ".join(str(x).replace("%", "\\%") for x in r) + " \\\\" for r in frame[latex_cols].itertuples(index=False)]
    tex = ["\\begin{table}[t]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\begin{tabular}{" + "l" * len(latex_cols) + "}", "\\toprule", head, "\\midrule", *rows,
           "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    with open(os.path.join(out, f"{name}.tex"), "w", encoding="ascii", errors="strict") as fh:
        fh.write("\n".join(tex))


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=7)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- RQ1

def rq1_tables(results, split, out, manifest):
    pb = load(results, split, "offline", "rq1-payback", manifest)
    pb = pb[pb["power_basis"] == "attributed"]
    rows = []
    for key, g in pb.groupby(["trace", "set", "workload_class", "e_net_kwh_per_gb", "bandwidth_gbps"]):
        w = g["decision_hours"]
        rows.append(dict(zip(["trace", "set", "workload_class", "e_net_kwh_per_gb", "bandwidth_gbps"], key),
                         median_payback_h=weighted_median(g["median_payback_h"].replace(np.inf, 1e12), w),
                         share_within_24h=weighted_mean(g["share_within_24h"], w),
                         share_within_168h=weighted_mean(g["share_within_168h"], w)))
    t = pd.DataFrame(rows)
    t.loc[t["median_payback_h"] >= 1e12, "median_payback_h"] = np.inf
    t["workload_class"] = pd.Categorical(t["workload_class"], CLASSES, ordered=True)
    t = t.sort_values(["trace", "set", "workload_class", "e_net_kwh_per_gb", "bandwidth_gbps"])
    show = t[t["bandwidth_gbps"] == 1.0].copy()
    show["Trace"], show["Region set"], show["Class"] = show["trace"], show["set"], show["workload_class"].astype(str)
    show["kWh/GB"] = show["e_net_kwh_per_gb"].map(lambda x: f"{x:g}")
    show["Median payback (h)"] = show["median_payback_h"].map(lambda x: fmt(x, 2))
    show["Within 24 h (%)"] = (100 * show["share_within_24h"]).map(fmt)
    show["Within 168 h (%)"] = (100 * show["share_within_168h"]).map(fmt)
    write_table(out, f"table-rq1-payback-{split}", t, [], "", "")
    write_table(out, f"table-rq1-payback-1gbps-{split}", show,
                ["Trace", "Region set", "Class", "kWh/GB", "Median payback (h)", "Within 24 h (%)", "Within 168 h (%)"],
                f"Payback time of one migration at 1 Gbps, attributed power, {split} split. Decision-hour-weighted "
                "median over region pairs and VM types of the per-pair, per-type median, and weighted shares of "
                "decision hours whose migration pays back within 24 h and 168 h.", f"tab:rq1-payback-{split}")

    be = load(results, split, "offline", "rq1-breakeven-enet", manifest)
    be = be[be["power_basis"] == "attributed"]
    rows = []
    for key, g in be.groupby(["trace", "set", "workload_class", "horizon_h"]):
        w = g["decision_hours"]
        rows.append(dict(zip(["trace", "set", "workload_class", "horizon_h"], key),
                         median_breakeven_kwh_per_gb=weighted_median(g["median_breakeven_kwh_per_gb"], w),
                         share_positive=weighted_mean(g["share_positive"], w)))
    b = pd.DataFrame(rows)
    b["workload_class"] = pd.Categorical(b["workload_class"], CLASSES, ordered=True)
    b = b.sort_values(["trace", "set", "workload_class", "horizon_h"])
    wide = b.pivot_table(index=["trace", "set", "workload_class"], columns="horizon_h",
                         values="median_breakeven_kwh_per_gb", observed=True).reset_index()
    wide.columns = [c if isinstance(c, str) else f"{int(c)} h" for c in wide.columns]
    wide["Trace"], wide["Region set"], wide["Class"] = wide["trace"], wide["set"], wide["workload_class"].astype(str)
    hcols = [c for c in wide.columns if c.endswith(" h")]
    for c in hcols:
        wide[c] = wide[c].map(lambda x: fmt(x, 4))
    write_table(out, f"table-rq1-breakeven-{split}", b, [], "", "")
    write_table(out, f"table-rq1-breakeven-wide-{split}", wide, ["Trace", "Region set", "Class"] + hcols,
                f"Break-even network energy (kWh/GB) at which a migration's carbon cost equals its saving within "
                f"each horizon, attributed power, {split} split. Decision-hour-weighted median.",
                f"tab:rq1-breakeven-{split}")
    return pb, t


def rq1_figure(t, out, split):
    d = t[(t["set"] == "with BPAT")]
    ceiling = 2000.0
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey=True)
    for i, trace in enumerate(("Azure", "Huawei")):
        for j, bw in enumerate((0.1, 1.0, 10.0)):
            ax = axes[i, j]
            style(ax)
            for e, col in zip(E_NET, ORDINAL_BLUE):
                s = d[(d["trace"] == trace) & (d["bandwidth_gbps"] == bw) & (d["e_net_kwh_per_gb"] == e)]
                s = s.set_index("workload_class").reindex(CLASSES)
                y = s["median_payback_h"].to_numpy(dtype=float)
                fin = np.isfinite(y)
                ax.plot(np.arange(len(CLASSES)), np.where(fin, y, np.nan), color=col, lw=2, marker="o", ms=4,
                        label=f"{e:g} kWh/GB")
                if (~fin).any():
                    ax.plot(np.arange(len(CLASSES))[~fin], np.full((~fin).sum(), ceiling), linestyle="none",
                            marker="^", ms=5, mfc="white", mec=col, mew=1.5)
            ax.set_yscale("log")
            ax.set_ylim(0.1, ceiling * 1.6)
            ax.set_xticks(range(len(CLASSES)))
            ax.set_xticklabels(CLASSES, rotation=30, fontsize=7)
            if i == 0:
                ax.set_title(f"{bw:g} Gbps", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{trace}\nmedian payback (h)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], linestyle="none", marker="^", ms=5, mfc="white", mec=TEXT_2, mew=1.5))
    labels.append("median beyond the trace window")
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.03),
               title="Network energy", title_fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, f"figure-rq1-payback-{split}")


# ---------------------------------------------------------------- RQ2

def rq2_table(results, split, out, manifest):
    r = load(results, split, "offline", "rq2-proposals", manifest)
    r = r[r["group"] == "all"].copy()
    r["net_all_pct"] = 100 * r["net_migrate_all_kg"] / r["baseline_kg"]
    r["net_oracle_pct"] = 100 * r["net_oracle_kg"] / r["baseline_kg"]
    r["paid_pct"] = 100 * r["share_paid_back"]
    g = ["trace", "set", "power_basis", "bandwidth_gbps", "workload_class", "e_net_kwh_per_gb"]
    t = seed_ci(r, g, "paid_pct").merge(seed_ci(r, g, "net_all_pct"), on=g).merge(seed_ci(r, g, "net_oracle_pct"), on=g)
    t["workload_class"] = pd.Categorical(t["workload_class"], CLASSES, ordered=True)
    t = t.sort_values(g)
    show = t[(t["power_basis"] == "attributed") & (t["bandwidth_gbps"] == 1.0)].copy()
    show["Trace"], show["Region set"], show["Class"] = show["trace"], show["set"], show["workload_class"].astype(str)
    show["kWh/GB"] = show["e_net_kwh_per_gb"].map(lambda x: f"{x:g}")
    show["Paying back (%)"] = [pm(a, b) for a, b in zip(show["paid_pct_mean"], show["paid_pct_ci95"])]
    show["Migrate all (%)"] = [pm(a, b) for a, b in zip(show["net_all_pct_mean"], show["net_all_pct_ci95"])]
    show["Oracle (%)"] = [pm(a, b) for a, b in zip(show["net_oracle_pct_mean"], show["net_oracle_pct_ci95"])]
    write_table(out, f"table-rq2-prevalence-{split}", t, [], "", "")
    write_table(out, f"table-rq2-prevalence-1gbps-{split}", show,
                ["Trace", "Region set", "Class", "kWh/GB", "Paying back (%)", "Migrate all (%)", "Oracle (%)"],
                f"Share of first proposals that pay back before the VM ends, and net saving as a percentage of "
                f"no-migration emissions when every proposal is migrated or only those that pay back (oracle). "
                f"Attributed power, 1 Gbps, {split} split; mean and 95\\% interval over 5 seeds.",
                f"tab:rq2-{split}")


# ---------------------------------------------------------------- RQ3

def rq3_cells(results, split, manifest):
    r = load(results, split, "policy", "rq3-policies", manifest)
    r = r[(r["group"] == "all") & (r["power_basis"] == "attributed") & (r["bandwidth_gbps"] == 1.0)].copy()
    r["variant"] = list(zip(r["policy"], r["parameter"], r["checks"], r["ci_knowledge"]))
    return r


def rq3_tables(results, split, out, manifest):
    r = rq3_cells(results, split, manifest)
    names = {**MAIN_POLICIES, **ABLATIONS}
    missing = [v for v in names if v not in set(r["variant"])]
    if missing:
        fail(f"policy variants missing from the {split} files: {missing}")
    r = r[r["variant"].map(names).notna()].copy()
    r["Policy"] = r["variant"].map(names)
    cell = ["run", "workload_class", "e_net_kwh_per_gb"]
    per_seed = r.groupby(["Policy", "seed"])["net_pct_of_baseline"].mean().unstack("seed")
    cells = r.groupby(["Policy"] + cell)["net_pct_of_baseline"].mean().reset_index()
    n_cells = cells.groupby("Policy").size()
    if (n_cells != EXPECTED_RUNS * len(CLASSES) * len(E_NET)).any():
        fail(f"expected {EXPECTED_RUNS * len(CLASSES) * len(E_NET)} cells per policy, found {n_cells.unique()}")
    summ = pd.DataFrame({
        "cells": n_cells,
        "mean_net_pct": per_seed.mean(axis=1),
        "ci95": T95_DF4 * per_seed.std(axis=1) / np.sqrt(len(SEEDS)),
        "median_cell_pct": cells.groupby("Policy")["net_pct_of_baseline"].median(),
        "worst_cell_pct": cells.groupby("Policy")["net_pct_of_baseline"].min(),
        "share_cells_losing": cells.groupby("Policy")["net_pct_of_baseline"].apply(lambda x: (x < 0).mean()),
    })
    oracle = summ.loc["Oracle", "mean_net_pct"]
    summ["share_of_oracle_mean"] = summ["mean_net_pct"] / oracle
    order = list(MAIN_POLICIES.values()) + list(ABLATIONS.values())
    summ = summ.reindex(order).reset_index().rename(columns={"index": "Policy"})
    show = summ.copy()
    show["Mean net saving (%)"] = [pm(a, b, 2) for a, b in zip(show["mean_net_pct"], show["ci95"])]
    show["Median cell (%)"] = show["median_cell_pct"].map(lambda x: fmt(x, 2))
    show["Worst cell (%)"] = show["worst_cell_pct"].map(lambda x: fmt(x, 2))
    show["Cells losing (%)"] = (100 * show["share_cells_losing"]).map(fmt)
    show["Of oracle mean (%)"] = (100 * show["share_of_oracle_mean"]).map(fmt)
    write_table(out, f"table-rq3-summary-{split}", show,
                ["Policy", "Mean net saving (%)", "Median cell (%)", "Worst cell (%)", "Cells losing (%)",
                 "Of oracle mean (%)"],
                f"Policies over all {int(n_cells.iloc[0])} cells (24 runs, 5 workload classes, 3 network energy "
                f"values), attributed power, 1 Gbps, {split} split. Net saving as a percentage of no-migration "
                f"emissions; mean with 95\\% interval over 5 seeds; cell statistics use the seed mean of each cell.",
                f"tab:rq3-summary-{split}")

    main = r[r["Policy"].isin(MAIN_POLICIES.values())]
    g = ["trace", "set", "e_net_kwh_per_gb", "Policy"]
    b = seed_ci(main, g, "net_pct_of_baseline")
    wide = b.pivot_table(index=["trace", "set", "e_net_kwh_per_gb"], columns="Policy",
                         values=["net_pct_of_baseline_mean", "net_pct_of_baseline_ci95"]).reset_index()
    show = pd.DataFrame({"Trace": wide["trace"], "Region set": wide["set"],
                         "kWh/GB": wide["e_net_kwh_per_gb"].map(lambda x: f"{x:g}")})
    for p in MAIN_POLICIES.values():
        show[p] = [pm(a, c) for a, c in zip(wide[("net_pct_of_baseline_mean", p)], wide[("net_pct_of_baseline_ci95", p)])]
    write_table(out, f"table-rq3-breakdown-{split}", b, [], "", "")
    write_table(out, f"table-rq3-breakdown-wide-{split}", show, ["Trace", "Region set", "kWh/GB"] + list(MAIN_POLICIES.values()),
                f"Net saving (\\% of no-migration emissions) by trace, region set and network energy, averaged over "
                f"windows, workload classes and (Huawei) CPU levels; attributed power, 1 Gbps, {split} split; "
                f"mean and 95\\% interval over 5 seeds.", f"tab:rq3-breakdown-{split}")
    return b


def rq3_figure(b, out, split):
    lo = -60.0
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
    pols = list(MAIN_POLICIES.values())
    width = 0.2
    for i, trace in enumerate(("Azure", "Huawei")):
        for j, rs in enumerate(("with BPAT", "no BPAT")):
            ax = axes[i, j]
            style(ax)
            for k, p in enumerate(pols):
                s = b[(b["trace"] == trace) & (b["set"] == rs) & (b["Policy"] == p)].set_index("e_net_kwh_per_gb").reindex(E_NET)
                x = np.arange(len(E_NET)) + (k - 1.5) * width
                y = s["net_pct_of_baseline_mean"].to_numpy()
                ci = s["net_pct_of_baseline_ci95"].to_numpy()
                shown = np.maximum(y, lo)
                ax.bar(x, shown, width=width * 0.9, color=POLICY_COLORS[p], label=p,
                       hatch="//" if p == "Oracle" else None, edgecolor="white", linewidth=0.5)
                ok = y >= lo
                ax.errorbar(x[ok], y[ok], yerr=ci[ok], fmt="none", ecolor=TEXT_2, elinewidth=0.8, capsize=1.5)
                for xi, yi in zip(x[~ok], y[~ok]):
                    ax.text(xi, lo + 2, f"{yi:.0f}", rotation=90, ha="center", va="bottom", fontsize=6, color=TEXT)
            ax.axhline(0, color=TEXT_2, lw=0.8)
            ax.set_ylim(lo, 90)
            ax.set_xticks(range(len(E_NET)))
            ax.set_xticklabels([f"{e:g}" for e in E_NET], fontsize=7)
            ax.set_title(f"{trace}, {rs}", fontsize=8)
            if i == 1:
                ax.set_xlabel("Network energy (kWh/GB)", fontsize=8)
            if j == 0:
                ax.set_ylabel("Net saving (% of baseline)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, f"figure-rq3-net-saving-{split}")


def survival_figure(results, split, out, manifest):
    s = load(results, split, "policy", "rq3-survival", manifest)
    x0 = 0.01
    notes = []
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    style(ax)
    for trace in ("Azure", "Huawei"):
        runs = s[s["trace"] == trace].groupby("run")
        curves = [g[["lifetime_h", "survival"]].reset_index(drop=True) for _, g in runs]
        if any(not c.equals(curves[0]) for c in curves):
            fail(f"{trace}: survival curves differ between runs")
        c = curves[0]
        before = c[c["lifetime_h"] <= x0]
        s0 = float(before["survival"].iloc[-1]) if len(before) else 1.0
        at0 = c[c["lifetime_h"] == 0]
        notes.append({"trace": trace, "survival_after_lifetime_0": float(at0["survival"].iloc[0]) if len(at0) else 1.0,
                      **{f"survival_at_{h}h": float(c[c["lifetime_h"] <= h]["survival"].iloc[-1])
                         for h in (1, 24, 168)}})
        c = pd.concat([pd.DataFrame({"lifetime_h": [x0], "survival": [s0]}), c[c["lifetime_h"] > x0]])
        ax.step(c["lifetime_h"], c["survival"], where="post", color=TRACE_COLORS[trace], lw=2, label=trace)
    pd.DataFrame(notes).to_csv(os.path.join(out, "figure-survival-train-fit-values.csv"), index=False)
    ax.set_xscale("log")
    ax.set_xlim(x0, 400)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("VM lifetime (h)", fontsize=8)
    ax.set_ylabel("Share of VMs still running", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "figure-survival-train-fit")


# ---------------------------------------------------------------- RQ5

def rq5(results, split, out, manifest):
    r = load(results, split, "offline", "rq5-downtime-cap", manifest)
    r = r[r["power_basis"] == "attributed"].copy()
    if r["trace"].nunique() != 1 or r["trace"].iloc[0] != "Azure":
        fail("RQ5 files are expected for Azure only")
    r["forgone_pct_of_oracle"] = 100 * r["forgone_oracle_kg"] / r["net_oracle_kg"]
    r["blocked_pct"] = 100 * r["share_critical_blocked"]
    g = ["hot_set_scaling", "workload_class", "e_net_kwh_per_gb", "bandwidth_gbps", "downtime_cap_s"]
    t = seed_ci(r, g, "forgone_pct_of_oracle").merge(seed_ci(r, g, "blocked_pct"), on=g)
    t["workload_class"] = pd.Categorical(t["workload_class"], CLASSES, ordered=True)
    t = t.sort_values(g)
    write_table(out, f"table-rq5-downtime-{split}", t, [], "", "")
    show = t[t["e_net_kwh_per_gb"] == 0.004].copy()
    wide = show.pivot_table(index=["hot_set_scaling", "workload_class", "bandwidth_gbps"], columns="downtime_cap_s",
                            values="forgone_pct_of_oracle_mean", observed=True).reset_index()
    caps = [c for c in wide.columns if not isinstance(c, str)]
    out_w = pd.DataFrame({"Hot set": wide["hot_set_scaling"], "Class": wide["workload_class"].astype(str),
                          "Gbps": wide["bandwidth_gbps"].map(lambda x: f"{x:g}")})
    for c in caps:
        out_w[f"cap {c:g} s"] = wide[c].map(fmt)
    write_table(out, f"table-rq5-downtime-wide-{split}", out_w, list(out_w.columns),
                f"Share of the oracle carbon saving lost (\\%) when Interactive VMs may migrate only if their "
                f"downtime stays under the cap. Azure, attributed power, 0.004 kWh/GB, {split} split; mean over "
                f"5 seeds (intervals in the CSV).", f"tab:rq5-{split}")

    d = show[show["hot_set_scaling"] == "proportional"]
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(7.2, 2.2), sharey=True)
    for ax, cls in zip(axes, CLASSES):
        style(ax)
        for bw, col in zip((0.1, 1.0, 10.0), ORDINAL_BLUE):
            s = d[(d["workload_class"] == cls) & (d["bandwidth_gbps"] == bw)].sort_values("downtime_cap_s")
            ax.plot(s["downtime_cap_s"], s["forgone_pct_of_oracle_mean"], color=col, lw=2, marker="o", ms=4,
                    label=f"{bw:g} Gbps")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.5, 1, 5])
        ax.set_xticklabels(["0.1", "0.5", "1", "5"])
        ax.minorticks_off()
        ax.set_title(cls, fontsize=8)
        ax.set_xlabel("Downtime cap (s)", fontsize=7)
    axes[0].set_ylabel("Oracle saving lost (%)", fontsize=8)
    axes[-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save(fig, out, f"figure-rq5-downtime-{split}")


# ---------------------------------------------------------------- simulator stage: inputs

CAP_LABEL = re.compile(r"^rq3-capacity-(?P<workload>azure|huawei-cpu\d+)-(?P<regions>[a-z-]+?)-(?P<basis>lifecycle|direct)"
                       r"-(?P<date>\d{8})-n(?P<n>\d+)-(?P<split>train|eval)\.csv$")


def hashed_csv(results, path, manifest, **kw):
    """Read one result file and record its line-ending-independent hash in the manifest."""
    if not os.path.isfile(path):
        fail(f"missing result file {path}")
    with open(path, "rb") as fh:
        content = fh.read().replace(b"\r\n", b"\n")
    manifest.append({"file": os.path.relpath(path, results).replace(os.sep, "/"),
                     "sha256_lf": hashlib.sha256(content).hexdigest()})
    return pd.read_csv(path, **kw)


def capacity_cells(results, split, manifest):
    files = sorted(glob.glob(os.path.join(results, f"capacity-{split}-*", f"rq3-capacity-*-{split}.csv")))
    if len(files) != EXPECTED_RUNS:
        fail(f"capacity: expected {EXPECTED_RUNS} files for split {split}, found {len(files)}")
    parts = []
    for f in files:
        m = CAP_LABEL.match(os.path.basename(f))
        if not m:
            fail(f"unexpected file name {f}")
        g = m.groupdict()
        d = hashed_csv(results, f, manifest)
        d["run"] = os.path.basename(f)
        d["trace"] = "Azure" if g["workload"] == "azure" else "Huawei"
        d["set"] = "with BPAT" if "bpat" in g["regions"].split("-") else "no BPAT"
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    if set(d["policy"]) != set(SIM_POLICIES) or set(d["headroom"]) != set(HEADROOMS) \
            or set(d["seed"]) != set(SEEDS):
        fail("capacity files do not hold the expected policies, headroom levels and seeds")
    return d


def order_counts(frame, planner_col, host_col, T):
    """Original and amended order criteria over the cells of one basis."""
    rows = []
    for _, g in frame.groupby(SIM_CELL):
        g = g.set_index("policy")
        for a, b in ORDER_PAIRS:
            if a not in g.index or b not in g.index:
                continue
            pdiff = g.loc[a, planner_col] - g.loc[b, planner_col]
            hdiff = g.loc[a, host_col] - g.loc[b, host_col]
            rows.append({"same": np.sign(pdiff) == np.sign(hdiff), "counted": abs(pdiff) > T})
    r = pd.DataFrame(rows)
    c = r[r["counted"]]
    return len(r), int(r["same"].sum()), len(c), int(c["same"].sum())


# ---------------------------------------------------------------- simulator stage: capacity

def capacity_tables(results, split, out, manifest):
    d = capacity_cells(results, split, manifest)
    d["Policy"] = d["policy"].map(SIM_POLICIES)
    per_cell = ["run", "workload_class", "e_net_kwh_per_gb"]
    n_expected = EXPECTED_RUNS * len(CLASSES) * len(E_NET)
    summaries, ranks = [], []
    for basis in ("attributed", "dynamic"):
        b = d[d["power_basis"] == basis]
        ci = seed_ci(b, ["headroom", "Policy"], "net_pct_of_baseline")
        cells = b.groupby(["headroom", "Policy"] + per_cell)["net_pct_of_baseline"].mean().reset_index()
        n = cells.groupby(["headroom", "Policy"]).size()
        if (n != n_expected).any():
            fail(f"capacity {basis}: expected {n_expected} cells per headroom and policy")
        st = cells.groupby(["headroom", "Policy"])["net_pct_of_baseline"].agg(
            worst_cell_pct="min", share_cells_losing=lambda x: (x < 0).mean()).reset_index()
        summ = ci.merge(st, on=["headroom", "Policy"]).assign(power_basis=basis, cells=n_expected)
        summaries.append(summ)
        wide = cells.pivot_table(index=["headroom"] + per_cell, columns="Policy", values="net_pct_of_baseline")
        for h, g in wide.groupby(level="headroom"):
            ranks.append({"power_basis": basis, "headroom": h, "cells": len(g),
                          "p3_above_p2": int((g["P3 (EV and q = 0.5)"] > g["P2 (H = 24 h)"]).sum()),
                          "p3_below_p2_by_more_than_half_point": int(
                              (g["P3 (EV and q = 0.5)"] < g["P2 (H = 24 h)"] - 0.5).sum()),
                          "p3_above_hindsight_greedy": int((g["P3 (EV and q = 0.5)"] > g["Hindsight-greedy"]).sum())})
    summ = pd.concat(summaries, ignore_index=True)
    write_table(out, f"table-capacity-rank-{split}", pd.DataFrame(ranks), [], "", "")
    order = list(SIM_POLICIES.values())
    for basis in ("attributed", "dynamic"):
        s = summ[summ["power_basis"] == basis].copy()
        s["k"] = s["Policy"].map(order.index)
        s = s.sort_values(["headroom", "k"])
        show = pd.DataFrame({
            "Headroom": s["headroom"].map(lambda h: "unlimited" if np.isinf(h) else f"{h:g}"),
            "Policy": s["Policy"],
            "Mean net saving (%)": [pm(a, c, 2) for a, c in zip(s["net_pct_of_baseline_mean"], s["net_pct_of_baseline_ci95"])],
            "Worst cell (%)": s["worst_cell_pct"].map(lambda x: fmt(x, 2)),
            "Cells losing (%)": (100 * s["share_cells_losing"]).map(fmt)})
        write_table(out, f"table-capacity-{basis}-{split}", show, list(show.columns),
                    f"Policies under finite capacity, {basis} power, 1 Gbps, {split} split: each region keeps its own "
                    f"peak home demand and offers migrants a headroom of that peak. Over the {n_expected} cells per "
                    f"headroom (24 runs, 5 workload classes, 3 network energy values) of 50,000 sampled VMs; mean with "
                    f"95\\% interval over 5 seeds. Under capacity the oracle is a hindsight-greedy reference, not an "
                    f"upper bound.", f"tab:capacity-{basis}-{split}")
    write_table(out, f"table-capacity-summary-{split}", summ, [], "", "")
    return summ


def capacity_figure(summ, out, split):
    lo = -60.0
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    pols = list(SIM_POLICIES.values())
    width = 0.2
    for j, basis in enumerate(("attributed", "dynamic")):
        ax = axes[j]
        style(ax)
        for k, p in enumerate(pols):
            s = summ[(summ["power_basis"] == basis) & (summ["Policy"] == p)].set_index("headroom").reindex(HEADROOMS)
            x = np.arange(len(HEADROOMS)) + (k - 1.5) * width
            y = s["net_pct_of_baseline_mean"].to_numpy()
            ci = s["net_pct_of_baseline_ci95"].to_numpy()
            ax.bar(x, np.maximum(y, lo), width=width * 0.9, color=POLICY_COLORS[p], label=p,
                   hatch="//" if p == "Hindsight-greedy" else None, edgecolor="white", linewidth=0.5)
            ok = y >= lo
            ax.errorbar(x[ok], y[ok], yerr=ci[ok], fmt="none", ecolor=TEXT_2, elinewidth=0.8, capsize=1.5)
            for xi, yi in zip(x[~ok], y[~ok]):
                ax.text(xi, lo + 2, f"{yi:.0f}", rotation=90, ha="center", va="bottom", fontsize=6, color=TEXT)
        ax.axhline(0, color=TEXT_2, lw=0.8)
        ax.set_ylim(lo, 70)
        ax.set_xticks(range(len(HEADROOMS)))
        ax.set_xticklabels(["0.25", "0.5", "1.0", "unlimited"], fontsize=7)
        ax.set_xlabel("Headroom for migrated VMs (share of home peak)", fontsize=8)
        ax.set_title(f"{basis.capitalize()} power", fontsize=8, loc="left")
        if j == 0:
            ax.set_ylabel("Net saving (% of baseline)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, f"figure-capacity-net-saving-{split}")


# ---------------------------------------------------------------- simulator stage: host level

def hostlevel_tables(results, split, out, manifest):
    T = float(hashed_csv(results, os.path.join(results, "noise-threshold-train", "noise-threshold.csv"),
                         manifest)["threshold_points"].iloc[0])
    rc = hashed_csv(results, os.path.join(results, f"replay-{split}", "replay-compare.csv"), manifest)
    ip = hashed_csv(results, os.path.join(results, f"replay-{split}", "ideal-packing-check.csv"), manifest)
    rq = hashed_csv(results, os.path.join(results, f"rq4-{split}", "rq4a-policies.csv"), manifest)
    hv = hashed_csv(results, os.path.join(results, f"rq4-{split}", "hostsim-validate-check.csv"), manifest)
    on = rq[rq["threshold"] == 0.5]
    if len(rc) != 64 or len(ip) != 64 or len(on) != 64 or len(hv) != 65:
        fail(f"host-level files for split {split} do not hold the 64 replays (65 with the no-migration run)")

    key = SIM_CELL + ["policy"]
    pol = rc[key + ["migrated", "planner_net_pct", "host_net_pct"]].merge(
        ip[key + ["ideal_net_pct"]], on=key).merge(on[key + ["host_net_on_pct"]], on=key)
    if len(pol) != 64:
        fail("host-level files do not line up cell by cell")

    rows = []
    for basis in ("attributed", "dynamic"):
        b = pol[pol["power_basis"] == basis]
        for label, col in (("CloudSim replay, no consolidation", "host_net_pct"),
                           ("Host simulator, consolidation at 50%", "host_net_on_pct"),
                           ("Ideal packing (exploratory)", "ideal_net_pct")):
            tot, same, cnt, csame = order_counts(b, "planner_net_pct", col, T)
            gap = b[col] - b["planner_net_pct"]
            rows.append({"power_basis": basis, "comparison": label, "comparisons": tot, "same_sign": same,
                         "counted_amended": cnt, "same_sign_amended": csame, "gap_median_points": gap.median(),
                         "gap_min_points": gap.min(), "gap_max_points": gap.max()})
    crit = pd.DataFrame(rows)
    show = pd.DataFrame({
        "Basis": crit["power_basis"], "Host-level accounting": crit["comparison"],
        "Order kept": [f"{a} of {b}" for a, b in zip(crit["same_sign"], crit["comparisons"])],
        "Order kept, amended": [f"{a} of {b}" for a, b in zip(crit["same_sign_amended"], crit["counted_amended"])],
        "Gap, median (points)": crit["gap_median_points"].map(lambda x: fmt(x, 1)),
        "Gap, range (points)": [f"{fmt(a, 1)} to {fmt(b, 1)}" for a, b in zip(crit["gap_min_points"], crit["gap_max_points"])]})
    write_table(out, f"table-hostlevel-criteria-{split}", show, list(show.columns),
                f"Host-level net saving against the planner's, {split} split (Azure, four sites, January, 50,000 VMs, "
                f"seed 1; 32 cells and policy pairs per basis). Order kept: policy pairs (P3 against P2; P2, P3 and the "
                f"hindsight-greedy reference against migrate-all) whose difference has the planner's sign. Amended: "
                f"only pairs whose planner difference exceeds T = {T:.2f} points, twice the median seed spread of the "
                f"training capacity runs (decided after the training results). Gap: host level minus planner, points "
                f"of the planner's baseline.", f"tab:hostlevel-criteria-{split}")
    write_table(out, f"table-hostlevel-criteria-raw-{split}", crit, [], "", "")

    lst = pol.copy()
    lst["k"] = lst["policy"].map(list(SIM_POLICIES).index)
    lst = lst.sort_values(SIM_CELL + ["k"])
    show = pd.DataFrame({
        "Basis": lst["power_basis"], "Class": lst["workload_class"],
        "kWh/GB": lst["e_net_kwh_per_gb"].map(lambda x: f"{x:g}"),
        "Headroom": lst["headroom"].map(lambda h: "unlimited" if np.isinf(h) else f"{h:g}"),
        "Policy": lst["policy"].map(SIM_POLICIES), "Migrated": lst["migrated"],
        "Planner (%)": lst["planner_net_pct"].map(lambda x: fmt(x, 1)),
        "CloudSim (%)": lst["host_net_pct"].map(lambda x: fmt(x, 1)),
        "Consolidation (%)": lst["host_net_on_pct"].map(lambda x: fmt(x, 1))})
    write_table(out, f"table-hostlevel-policies-{split}", show, list(show.columns),
                f"Net saving (\\% of the planner's baseline) per replay, {split} split: planner, CloudSim replay "
                f"without consolidation, and host simulator with consolidation at 50\\%.", f"tab:hostlevel-policies-{split}")

    chk = pd.DataFrame([{
        "replays": len(hv), "within_tolerance": int(hv["within_tolerance"].sum()),
        "max_rel_diff_attributed": hv["attributed_kg_rel_diff"].abs().max(),
        "max_rel_diff_dynamic": hv["dynamic_kg_rel_diff"].abs().max(),
        "peak_hosts_equal": int((hv["peak_active_hosts_hostsim"] == hv["peak_active_hosts_cloudsim"]).sum())}])
    write_table(out, f"table-hostsim-check-{split}", chk, [], "", "")
    return pol


def hostlevel_figure(pol, out, split):
    window = (-60.0, 100.0)          # points outside are counted and listed beside the figure
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    outside = 0
    for j, basis in enumerate(("attributed", "dynamic")):
        ax = axes[j]
        style(ax)
        b = pol[pol["power_basis"] == basis]
        shown = []
        for key, name in SIM_POLICIES.items():
            p = b[b["policy"] == key]
            # filled first, open rings on top, so both stay visible where they coincide
            for col, filled in (("host_net_on_pct", True), ("host_net_pct", False)):
                keep = p["planner_net_pct"].between(*window) & p[col].between(*window)
                outside += int((~keep).sum())
                shown += [p.loc[keep, "planner_net_pct"], p.loc[keep, col]]
                ax.scatter(p.loc[keep, "planner_net_pct"], p.loc[keep, col], s=18, zorder=4 if not filled else 3,
                           facecolors=POLICY_COLORS[name] if filled else "none",
                           edgecolors=POLICY_COLORS[name], linewidths=1.0)
        v = pd.concat(shown)
        lo, hi = float(v.min()), float(v.max())
        pad = 0.06 * (hi - lo)
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Planner net saving (% of baseline)", fontsize=8)
        ax.set_ylabel("Host-level net saving (% of baseline)", fontsize=8)
        ax.set_title(f"{basis.capitalize()} power", fontsize=8, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=POLICY_COLORS[n], label=n, markersize=5)
               for n in SIM_POLICIES.values()]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=TEXT_2,
                       label="CloudSim, no consolidation", markersize=5),
                Line2D([], [], marker="o", ls="", markerfacecolor=TEXT_2, markeredgecolor=TEXT_2,
                       label="With consolidation at 50%", markersize=5),
                Line2D([], [], ls="--", color=TEXT_2, label="Host level = planner")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, out, f"figure-hostlevel-{split}")
    pd.DataFrame([{"points_outside_window": outside, "window": f"{window[0]:g} to {window[1]:g}"}]).to_csv(
        os.path.join(out, f"figure-hostlevel-{split}-outside.csv"), index=False)


# ---------------------------------------------------------------- simulator stage: consolidation (RQ4)

def consolidation_tables(results, split, out, manifest):
    alone = hashed_csv(results, os.path.join(results, f"rq4-{split}", "rq4b-consolidation-alone.csv"), manifest)
    rq = hashed_csv(results, os.path.join(results, f"rq4-{split}", "rq4a-policies.csv"), manifest)
    em = hashed_csv(results, os.path.join(results, f"rq4-{split}", "rq4b-emptied-hosts-no-migration.csv"), manifest,
                    keep_default_na=False, na_values=[""])
    if len(alone) != 6:
        fail(f"rq4b-consolidation-alone.csv for split {split} should hold 6 runs")
    a = alone.sort_values(["threshold", "workload_class"])
    show = pd.DataFrame({
        "Threshold": a["threshold"].map(lambda x: f"{x:g}"), "Class": a["workload_class"],
        "Moves": a["cons_moves"], "Move carbon (kg)": a["cons_move_kg"].map(lambda x: fmt(x, 2)),
        "Hosts emptied": a["hosts_emptied"],
        "Paid back (%)": (100 * a["share_emptied_paid_back"]).map(fmt),
        "Median payback (s)": a["payback_s_median"].map(lambda x: fmt(x, 0)),
        "90th pct payback (s)": a["payback_s_p90"].map(lambda x: fmt(x, 0)),
        "Attributed saving (%)": a["attributed_saving_pct_of_no_consolidation"].map(lambda x: fmt(x, 1)),
        "Dynamic saving (%)": a["dynamic_saving_pct_of_no_consolidation"].map(lambda x: fmt(x, 1))})
    write_table(out, f"table-consolidation-{split}", show, list(show.columns),
                f"Consolidation inside each region with no migration between regions, {split} split, two weeks "
                f"(training) or the evaluation window. A host is lightly loaded when its allocated cores and memory "
                f"are both below the threshold; checked hourly. Payback: the moves' carbon against 230 W of idle "
                f"power saved until the host is used again; paid back: share of emptied hosts that pay back before "
                f"reuse. Savings relative to the same run without consolidation.", f"tab:consolidation-{split}")

    s = rq[(rq["power_basis"] == "attributed") & (rq["headroom"] == 0.5) & rq["policy"].isin(["p2", "p3"])]
    wide = s.pivot_table(index=["workload_class", "e_net_kwh_per_gb", "policy"], columns="threshold",
                         values="host_net_on_pct").reset_index()
    base = s[s["threshold"] == 0.5].set_index(["workload_class", "e_net_kwh_per_gb", "policy"])
    wide = wide.join(base[["planner_net_pct", "host_net_off_pct"]], on=["workload_class", "e_net_kwh_per_gb", "policy"])
    if len(wide) != 8 or not {0.3, 0.5, 0.7} <= set(wide.columns):
        fail("sensitivity runs incomplete")
    show = pd.DataFrame({
        "Class": wide["workload_class"], "kWh/GB": wide["e_net_kwh_per_gb"].map(lambda x: f"{x:g}"),
        "Policy": wide["policy"].map(SIM_POLICIES), "Planner (%)": wide["planner_net_pct"].map(fmt),
        "No consolidation (%)": wide["host_net_off_pct"].map(fmt),
        "Threshold 0.3 (%)": wide[0.3].map(fmt), "Threshold 0.5 (%)": wide[0.5].map(fmt),
        "Threshold 0.7 (%)": wide[0.7].map(fmt)})
    write_table(out, f"table-consolidation-sensitivity-{split}", show, list(show.columns),
                f"Host-level net saving (\\% of the planner's baseline) of P2 and P3 at headroom 0.5, attributed power, "
                f"{split} split, against the consolidation threshold.", f"tab:consolidation-sensitivity-{split}")
    return em


def consolidation_figure(em, out, split):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for j, cls in enumerate(("idle", "specweb")):
        ax = axes[j]
        style(ax)
        for k, thr in enumerate((0.3, 0.5, 0.7)):
            e = em[(em["workload_class"] == cls) & (em["threshold"] == thr)]
            if len(e) == 0:
                fail(f"no emptied hosts for {cls} at threshold {thr}")
            t = np.sort(e.loc[e["paid_back"].astype(str).str.lower() == "true", "payback_s"].to_numpy(dtype=float))
            y = np.arange(1, len(t) + 1) / len(e)
            ax.step(np.r_[t[0], t], np.r_[0, y], where="post", color=ORDINAL_BLUE[k], lw=1.4,
                    label=f"threshold {thr:g} ({len(e)} hosts)")
        ax.set_xscale("log")
        ax.set_xlabel("Payback time of an emptied host (s)", fontsize=8)
        ax.set_title(f"{cls} workload class", fontsize=8, loc="left")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        if j == 0:
            ax.set_ylabel("Share of emptied hosts paid back", fontsize=8)
    fig.tight_layout()
    save(fig, out, f"figure-consolidation-payback-{split}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Tables and figures for Paper C from the committed results.")
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    ap.add_argument("--split", choices=["train", "eval"], default="eval")
    args = ap.parse_args()

    out = os.path.join(args.results, f"paper-{args.split}")
    os.makedirs(out, exist_ok=True)
    manifest = []
    _, t1 = rq1_tables(args.results, args.split, out, manifest)
    rq1_figure(t1, out, args.split)
    rq2_table(args.results, args.split, out, manifest)
    b = rq3_tables(args.results, args.split, out, manifest)
    rq3_figure(b, out, args.split)
    survival_figure(args.results, args.split, out, manifest)
    rq5(args.results, args.split, out, manifest)
    summ = capacity_tables(args.results, args.split, out, manifest)
    capacity_figure(summ, out, args.split)
    pol = hostlevel_tables(args.results, args.split, out, manifest)
    hostlevel_figure(pol, out, args.split)
    em = consolidation_tables(args.results, args.split, out, manifest)
    consolidation_figure(em, out, args.split)
    m = pd.DataFrame(manifest).drop_duplicates()
    m.to_csv(os.path.join(out, f"manifest-{args.split}.csv"), index=False)
    print(f"Read {len(m)} result files; wrote tables and figures to {out}")
    for f in sorted(os.listdir(out)):
        print("  " + f)


if __name__ == "__main__":
    main()
