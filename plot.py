"""Plot per-bucket accuracy (GCN vs MLP) for each dataset in results/."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"GCN": "#2a78d6", "MLP": "#eb6834"}
TEXT, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

datasets = sys.argv[1:] or ["cora", "roman-empire"]
fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4), sharey=True)
axes = np.atleast_1d(axes)
for ax, name in zip(axes, datasets):
    r = json.load(open(f"results/{name}.json"))
    x = np.arange(len(r["bins"]))
    for model in ("MLP", "GCN"):
        m, s = np.array(r[model]["bucket_mean"]), np.array(r[model]["bucket_std"])
        ax.plot(x, m, color=COLORS[model], lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
        ax.fill_between(x, m - s, m + s, color=COLORS[model], alpha=0.15, lw=0)
        ax.annotate(f"{model} ({r[model]['overall_mean']:.2f})", (x[-1], m[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, [f"{b}\nn={n:.0f}" for b, n in zip(r["bins"], r["test_nodes_per_bucket"])],
                  fontsize=8.5, color=MUTED)
    ax.set_title(f"{name}  (edge homophily {r['global_edge_homophily']:.2f})", fontsize=11, color=TEXT, loc="left")
    ax.set_xlabel("local homophily of test node (n = avg. test nodes per split)", fontsize=9, color=MUTED)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.3, len(x) - 0.3 + 1.0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
axes[0].set_ylabel("test accuracy (mean ± std over 10 splits)", fontsize=9, color=MUTED)
handles = [plt.Line2D([], [], color=c, lw=2, marker="o", label=k) for k, c in COLORS.items()]
fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("local_homophily_buckets.png", dpi=200)
print("saved local_homophily_buckets.png")
