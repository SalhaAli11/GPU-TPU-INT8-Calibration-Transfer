import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_result(filename):
    with open(Path("results") / filename) as f:
        return json.load(f)

gpu = load_result("gpu_int8_from_tpu.json")
tpu = load_result("tpu_int8_from_gpu.json")

gpu_extended = load_result(
    "gpu_extended_performance.json"
)

tpu_extended = load_result(
    "tpu_extended_performance.json"
)

# Forward-pass latency
forward_bf16 = [
    gpu["bf16_reference"]["mean_latency_ms"],
    tpu["bf16_reference"]["mean_latency_ms"]
]

forward_int8 = [
    gpu["int8"]["mean_latency_ms"],
    tpu["int8"]["mean_latency_ms"]
]

# Latency including data transfers
e2e_bf16 = [
    gpu_extended["bf16"]["mean_e2e_ms"],
    tpu_extended["bf16"]["mean_e2e_ms"]
]

e2e_int8 = [
    gpu_extended["int8"]["mean_e2e_ms"],
    tpu_extended["int8"]["mean_e2e_ms"]
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8
})

fig, axes = plt.subplots(
    1, 2, figsize=(7.0, 2.7)
)

x = np.arange(2)
width = 0.32

def draw_panel(ax, bf16, int8, title):

    bars1 = ax.bar(
        x - width/2, bf16, width,
        label="BF16",
        color="#35648D",
        edgecolor="black",
        linewidth=0.5
    )

    bars2 = ax.bar(
        x + width/2, int8, width,
        label="INT8",
        color="#E3B778",
        edgecolor="black",
        linewidth=0.5,
        hatch="//"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["GPU", "TPU"])
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title(title, fontsize=9)

    ax.set_ylim(0, max(bf16 + int8) * 1.25)

    ax.bar_label(bars1, fmt="%.2f",
                 fontsize=7, padding=2)

    ax.bar_label(bars2, fmt="%.2f",
                 fontsize=7, padding=2)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

draw_panel(
    axes[0], forward_bf16, forward_int8,
    "(a) Forward pass"
)

draw_panel(
    axes[1], e2e_bf16, e2e_int8,
    "(b) Transfer-inclusive"
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    ncol=2,
    frameon=False
)

fig.tight_layout(rect=[0, 0, 1, 0.89])

Path("figures").mkdir(exist_ok=True)

fig.savefig("figures/inference_latency.pdf",
            bbox_inches="tight")

fig.savefig("figures/inference_latency.png",
            dpi=600, bbox_inches="tight")

plt.close(fig)

print("Figure 3 saved successfully.")
