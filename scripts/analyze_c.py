"""Tables and figures for Paper C from the committed result files.

Reads results/paper-c (offline-<split>-* and policy-<split>-* folders) and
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

# Validated categorical slots (dataviz reference palette, light mode, adjacent pairs pass;
# two slots fall below 3:1 contrast, so every figure has a table with the same numbers).
POLICY_COLORS = {"Migrate all": "#257de0", "P2 (H = 24 h)": "#f47230",
                 "P3 (EV and q = 0.5)": "#00b894", "Oracle": "#6a4ce2"}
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
    m = pd.DataFrame(manifest).drop_duplicates()
    m.to_csv(os.path.join(out, f"manifest-{args.split}.csv"), index=False)
    print(f"Read {len(m)} result files; wrote tables and figures to {out}")
    for f in sorted(os.listdir(out)):
        print("  " + f)


if __name__ == "__main__":
    main()
