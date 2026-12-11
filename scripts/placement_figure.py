"""Figure of the placement baseline for the paper (RQ6).

Reads the committed placement files of one split through score_placement.load (which
checks their completeness and records their hashes) and draws, for the region sets
with and without BPAT, the mean saving against regional headroom of four arms:
P3 under random placement, carbon-aware placement alone, and carbon-aware placement
with P3 or with the hindsight-greedy reference on top. Migrate-all on top of
placement is left out of the figure because its losses would compress the scale; it
is in the placement table. Savings are in percent of the emissions of random
placement with no migration, attributed power, mean with a 95% t interval over the
5 seeds, as in analyze_c.py. The plotted values are written next to the figure.

Usage:
    python scripts\\placement_figure.py --results results\\paper-c --split eval
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_c import GRID, POLICY_COLORS, TEXT, save, seed_ci, style  # noqa: E402
from score_placement import HEADROOMS, load  # noqa: E402

ARMS = [  # (placement, policy, label, colour, hatch)
    ("random", "p3", "Random placement + P3", POLICY_COLORS["P3 (EV and q = 0.5)"], "////"),
    ("carbon", "none", "Carbon-aware placement alone", "#4d4d4d", None),
    ("carbon", "p3", "Carbon-aware placement + P3", POLICY_COLORS["P3 (EV and q = 0.5)"], None),
    ("carbon", "oracle", "Carbon-aware placement + hindsight-greedy", POLICY_COLORS["Hindsight-greedy"], None),
]
SETS = (("with BPAT", "Region sets with BPAT (four sites, seven regions)"),
        ("no BPAT", "Six regions without BPAT"))


def main():
    ap = argparse.ArgumentParser(description="Placement baseline figure.")
    ap.add_argument("--results", default=os.path.join("results", "paper-c"))
    ap.add_argument("--split", choices=["train", "eval"], default="eval")
    args = ap.parse_args()
    out = os.path.join(args.results, f"paper-{args.split}")
    os.makedirs(out, exist_ok=True)
    manifest = []
    d = load(args.results, args.split, manifest)
    d = d[d["power_basis"] == "attributed"]
    keep = pd.Series(False, index=d.index)
    for plc, pol, *_ in ARMS:
        keep |= (d["placement"] == plc) & (d["policy"] == pol)
    d = d[keep]
    group = ["set", "headroom", "placement", "policy"]
    v = seed_ci(d, group, "saving_pct_of_ref")
    v.to_csv(os.path.join(out, f"figure-placement-{args.split}-values.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    width = 0.2
    for ax, (rs, title) in zip(axes, SETS):
        style(ax)
        for k, (plc, pol, label, col, hatch) in enumerate(ARMS):
            s = v[(v["set"] == rs) & (v["placement"] == plc) & (v["policy"] == pol)].set_index("headroom")
            s = s.reindex(HEADROOMS)
            if s["saving_pct_of_ref_mean"].isna().any():
                raise SystemExit(f"ERROR: {label} lacks a headroom in {rs}")
            x = np.arange(len(HEADROOMS)) + (k - 1.5) * width
            ax.bar(x, s["saving_pct_of_ref_mean"], width=width * 0.9, color=col if hatch is None else "white",
                   edgecolor=col, hatch=hatch, linewidth=0.8, label=label,
                   yerr=s["saving_pct_of_ref_ci95"], error_kw={"elinewidth": 0.8, "ecolor": TEXT, "capsize": 1.5})
        ax.set_xticks(range(len(HEADROOMS)))
        ax.set_xticklabels(["0.25", "0.5", "1", "unlimited"], fontsize=7)
        ax.set_xlabel("Headroom $s$ (capacity $(1+s)$ times peak home demand)", fontsize=8)
        ax.set_title(title, fontsize=8, loc="left")
        ax.axhline(0, color=GRID, lw=0.8)
    axes[0].set_ylabel("Saving (% of random placement,\nno migration)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out, f"figure-placement-{args.split}")
    pd.DataFrame(manifest).drop_duplicates().to_csv(
        os.path.join(out, f"manifest-placement-figure-{args.split}.csv"), index=False)
    print(f"Read {len(pd.DataFrame(manifest).drop_duplicates())} placement files; wrote figure-placement-{args.split} "
          f"and its values to {out}")


if __name__ == "__main__":
    main()
