"""Plot per-bucket accuracy gap (GCN - MLP) and share of test nodes per bucket."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POS, NEG, SHARE = "#2a78d6", "#eb6834", "#b8b7b0"
TEXT, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

datasets = ["cora", "roman-empire"]
fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.4), sharex=True,
                         gridspec_kw={"height_ratios": [2.2, 1]})
for j, name in enumerate(datasets):
    r = json.load(open(f"results/{name}.json"))
    x = np.arange(len(r["bins"]))
    gap = np.array(r["GCN"]["bucket_mean"]) - np.array(r["MLP"]["bucket_mean"])
    counts = np.array(r["test_nodes_per_bucket"])
    share = counts / counts.sum()

    ax = axes[0, j]
    ax.bar(x, gap, width=0.6, color=[POS if g >= 0 else NEG for g in gap], edgecolor="white", lw=2)
    for xi, g in zip(x, gap):
        ax.annotate(f"{g:+.2f}", (xi, g), xytext=(0, 4 if g >= 0 else -4), textcoords="offset points",
                    ha="center", va="bottom" if g >= 0 else "top", fontsize=9, color=TEXT)
    ax.axhline(0, color=MUTED, lw=1)
    overall = r["GCN"]["overall_mean"] - r["MLP"]["overall_mean"]
    ax.set_title(f"{name}: GCN − MLP accuracy per bucket (overall {overall:+.2f})",
                 fontsize=10.5, color=TEXT, loc="left")
    ax.set_ylim(-0.6, 0.6)
    ax.grid(axis="y", color=GRID, lw=0.8)

    ax = axes[1, j]
    ax.bar(x, share, width=0.6, color=SHARE, edgecolor="white", lw=2)
    for xi, s, n in zip(x, share, counts):
        ax.annotate(f"{s:.0%} (n={n:.0f})" if s >= 0.01 else f"<1% (n={n:.0f})", (xi, s), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_title("share of test nodes", fontsize=9.5, color=MUTED, loc="left")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xticks(x, r["bins"])
    ax.set_xlabel("local homophily h(v) of test node", fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)

for ax in axes.flat:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    ax.set_axisbelow(True)
axes[0, 0].set_ylabel("accuracy gap", fontsize=9, color=MUTED)
handles = [plt.Rectangle((0, 0), 1, 1, color=POS, label="GCN better"),
           plt.Rectangle((0, 0), 1, 1, color=NEG, label="MLP better")]
fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("gap_by_bucket.png", dpi=200)
print("saved gap_by_bucket.png")
