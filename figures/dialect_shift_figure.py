"""Draws figures/dialect_shift.png: change from MSA to Gulf questions in the unsupported-answer
rate (a) and grounded coverage (b) at alpha = 0.10, with 95% bootstrap intervals.

Usage: python dialect_shift_figure.py [path/to/results_gulf/analysis.json]
Default input: ../../results_gulf/analysis.json relative to this script.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "results_gulf" / "analysis.json"
A = json.loads(src.read_text())

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
BB = [("Qwen7B", "Qwen2.5-7B"), ("ALLaM7B", "ALLaM-7B"), ("Qwen14B", "Qwen2.5-14B")]
GATES = [("SC-Gen", "SC-Gen"), ("Semantic Entropy", "SE"), ("Lookback Lens", "Lookback Lens"),
         ("CERA (training-free)", "EviGate-TF"), ("CERA", "EviGate")]
FOCAL, OTHER = "#1f5fa8", "#8c8c8c"

ys, labels, rows, y = [], [], [], 0
for tag, _ in BB:
    for key, lab in GATES:
        ys.append(y); labels.append(lab); rows.append((tag, key)); y -= 1
    y -= 0.8
ys = np.array(ys)

fig, axes = plt.subplots(1, 2, figsize=(3.05, 3.4), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, key in zip(axes, ["uar_diff", "gc_diff"]):
    for yy, (tag, g) in zip(ys, rows):
        m, lo, hi = (100 * v for v in A[tag]["guarantee"][f"{g}@0.1"][key])
        foc = g == "CERA"
        c = FOCAL if foc else OTHER
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.4 if foc else 1.0, solid_capstyle="butt", zorder=2)
        ax.plot([m], [yy], marker="D" if foc else "o", ms=4.0 if foc else 3.2, color=c, zorder=3)
    ax.axvline(0, color="#444444", lw=0.6, zorder=1)
    ax.margins(x=0.06, y=0.02)
axes[0].set_xlabel("Unsupported-answer\nrate, Gulf − MSA\n(points)")
axes[1].set_xlabel("Grounded\ncoverage, Gulf − MSA\n(points)")
axes[0].set_yticks(ys)
axes[0].set_yticklabels(labels)
for ax in axes:
    ax.tick_params(axis="y", length=0)
for tag, name in BB:
    top = ys[[i for i, r in enumerate(rows) if r[0] == tag][0]]
    axes[0].text(-0.03, top + 0.8, name, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=8, style="italic")
axes[1].set_ylim(ys.min() - 0.8, ys.max() + 1.4)
axes[0].text(-0.62, 1.02, "a", transform=axes[0].transAxes, fontweight="bold", fontsize=9)
axes[1].text(-0.12, 1.02, "b", transform=axes[1].transAxes, fontweight="bold", fontsize=9)
fig.savefig(HERE / "dialect_shift.png")
