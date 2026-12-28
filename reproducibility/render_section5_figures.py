import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent / "generated"
DATA = ROOT / "section5_data.json"
OUTPUT = ROOT / "figures"
WORKLOADS = ("replace", "tetris", "abacus", "fbm")
WORKLOAD_LABELS = {
    "replace": "Global placement",
    "tetris": "Tetris",
    "abacus": "Abacus",
    "fbm": "FBM",
}
PHASES = ("Construction", "Preprocessing", "Conversion", "Write-back")
PHASE_COLORS = ("#52758E", "#D5B479", "#8AB2A5", "#9A829C")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h")
LINES = ("-", (0, (5, 2)), (0, (1, 2)), (0, (4, 2, 1, 2)),
         (0, (7, 2)), (0, (2, 2)), (0, (5, 2, 1, 2, 1, 2)), (0, (2, 1, 2, 3)))
COLORS = ("#222222", "#0072B2", "#009E73", "#D55E00", "#6F4A8E",
          "#A85A00", "#B65482", "#237B9D")


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    OUTPUT.mkdir(parents=True, exist_ok=True)


def shared_phases(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for ax, workload in zip(axes.flat, WORKLOADS):
        rows = data["phases"][workload]
        labels = [row["implementation"].replace("Shared ", "") for row in rows]
        left = np.zeros(len(rows))
        for phase, color in zip(PHASES, PHASE_COLORS):
            values = np.array([row[phase] for row in rows]) * 100
            ax.barh(labels, values, left=left, color=color, edgecolor="#262626",
                    linewidth=0.35, label=phase)
            left += values
        padding = left.max() * 0.22
        for index, total in enumerate(left):
            precision = 4 if workload == "replace" else 2
            ax.text(total + padding * 0.08, index, f"{total:.{precision}f}%", va="center", fontsize=6.5)
        ax.set_title(WORKLOAD_LABELS[workload])
        ax.set_xlim(0, left.max() + padding)
        ax.set_xlabel("Non-kernel share of algorithm time (%)")
        ax.grid(axis="x", color="#d9d9d9", linewidth=0.5)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False)
    fig.savefig(OUTPUT / "section5_shared_phases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def speedup_heatmap(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.0), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("speed", ["#bdbdbd", "#ffffff", "#4d4d4d"])
    norm = TwoSlopeNorm(vmin=0.2, vcenter=1.0, vmax=1.9)
    image = None
    for ax, workload in zip(axes.flat, WORKLOADS):
        block = data["heatmaps"][workload]
        designs = [d.replace("_mpl6_placed", "").replace("_replace_global", "") for d in block["designs"]]
        labels = [row["implementation"].replace("Shared ", "S ").replace("Independent ", "I ").replace("Hybrid ", "H ") for row in block["rows"]]
        values = np.array([[row[design] for design in block["designs"]] for row in block["rows"]])
        image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(WORKLOAD_LABELS[workload])
        ax.set_xticks(range(len(designs)), designs, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                color = "white" if values[row, col] > 1.45 else "black"
                ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", fontsize=5.5, color=color)
        if workload != "replace":
            ibm_count = sum(design.startswith("ibm") for design in block["designs"])
            ax.axvline(ibm_count - 0.5, color="black", linewidth=1.0)
        ax.tick_params(length=0)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.7, pad=0.02)
    colorbar.set_label("Runtime speedup relative to Shared NumPy")
    fig.savefig(OUTPUT / "section5_speedup_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def algorithmic_work(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for ax, workload in zip(axes.flat, WORKLOADS):
        rows = data["work"][workload]["rows"]
        for index, abbreviation in enumerate(row["abbreviation"] for row in data["summary"]):
            points = sorted((row for row in rows if row["abbreviation"] == abbreviation), key=lambda row: row["work_count"])
            ax.plot(
                [row["work_count"] for row in points],
                [row["runtime_s"] for row in points],
                marker=MARKERS[index], linestyle=LINES[index], color=COLORS[index],
                linewidth=1.0, markersize=4.4, markerfacecolor="white",
                markeredgewidth=0.85, label=abbreviation,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(WORKLOAD_LABELS[workload])
        ax.set_xlabel(data["work"][workload]["work_metric"])
        ax.set_ylabel("Algorithm time (s)")
        ax.grid(True, which="major", color="#d9d9d9", linewidth=0.5)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=8, frameon=False)
    fig.savefig(OUTPUT / "section5_algorithmic_work.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def runtime_memory(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for ax, workload in zip(axes.flat, WORKLOADS):
        for index, row in enumerate(data["summary"]):
            runtime = row[f"{workload}_runtime"]
            memory = row[f"{workload}_memory"]
            ax.scatter(runtime, memory, marker=MARKERS[index], color=COLORS[index], s=32, edgecolor="black", linewidth=0.4)
        ax.axvline(1, color="#808080", linestyle="--", linewidth=0.8)
        ax.axhline(1, color="#808080", linestyle="--", linewidth=0.8)
        ax.set_title(WORKLOAD_LABELS[workload])
        ax.set_xlabel("Runtime speedup")
        ax.set_ylabel("Memory reduction ratio")
        ax.grid(True, color="#e0e0e0", linewidth=0.5)
        ax.set_axisbelow(True)
    global_ax = axes[0, 0]
    xlim, ylim = (0.989, 1.010), (0.950, 1.006)
    global_ax.add_patch(Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0],
                                  ylim[1] - ylim[0], fill=False,
                                  edgecolor="#666666", linewidth=0.65))
    inset = global_ax.inset_axes([0.09, 0.47, 0.53, 0.47])
    inset.set(xlim=xlim, ylim=ylim, xticks=[0.99, 1.00, 1.01],
              yticks=[0.95, 0.975, 1.0])
    inset.tick_params(labelsize=5.5, length=2, pad=1)
    inset.set_yticklabels(["0.950", "0.975", "1.000"])
    inset.axvline(1, color="#888888", linestyle="--", linewidth=0.55)
    inset.axhline(1, color="#888888", linestyle="--", linewidth=0.55)
    for index, row in enumerate(data["summary"]):
        inset.scatter(row["replace_runtime"], row["replace_memory"],
                      marker=MARKERS[index], color=COLORS[index], s=18,
                      edgecolor="black", linewidth=0.35)
    inset.set_title("Near Shared NumPy", fontsize=6, pad=2)
    handles = [
        Line2D([0], [0], marker=MARKERS[index], color="none", markerfacecolor=COLORS[index],
               markeredgecolor="black", markeredgewidth=0.25, markersize=5,
               label=row["abbreviation"])
        for index, row in enumerate(data["summary"])
    ]
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=8, frameon=False)
    fig.savefig(OUTPUT / "section5_runtime_memory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    setup()
    data = json.loads(DATA.read_text())
    shared_phases(data)
    speedup_heatmap(data)
    algorithmic_work(data)
    runtime_memory(data)


if __name__ == "__main__":
    main()
