import json
import matplotlib.pyplot as plt
from pathlib import Path

def get_perplexity(filename):
    with open(Path("results") / filename) as f:
        return json.load(f)["int8"]["perplexity"]

budgets = [0, 4, 12, 24]

gpu = [
    get_perplexity("gpu_int8_from_tpu.json"),
    get_perplexity("gpu_int8_from_tpu_repair4.json"),
    get_perplexity("gpu_int8_from_tpu_repair12.json"),
    get_perplexity("gpu_int8_from_tpu_repair24.json")
]

tpu = [
    get_perplexity("tpu_int8_from_gpu.json"),
    get_perplexity("tpu_int8_from_gpu_repair4.json"),
    get_perplexity("tpu_int8_from_gpu_repair12.json"),
    get_perplexity("tpu_int8_from_gpu_repair24.json")
]

gpu_local = get_perplexity("gpu_int8_local.json")
tpu_local = get_perplexity("tpu_int8_local.json")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7
})

fig, ax = plt.subplots(figsize=(3.5, 2.6))

ax.plot(
    budgets, gpu,
    marker="o",
    color="#35648D",
    linewidth=1.5,
    markersize=4,
    label="TPU to GPU"
)

ax.plot(
    budgets, tpu,
    marker="s",
    color="#C28B42",
    linewidth=1.5,
    markersize=4,
    label="GPU to TPU"
)

# Local calibration references
ax.axhline(
    gpu_local,
    color="#35648D",
    linestyle="--",
    linewidth=0.9,
    label="GPU local"
)

ax.axhline(
    tpu_local,
    color="#C28B42",
    linestyle=":",
    linewidth=0.9,
    label="TPU local"
)

ax.set_xlabel("Recalibrated projections")
ax.set_ylabel("Perplexity")
ax.set_xticks(budgets)
ax.set_ylim(50.3, 51.1)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.legend(frameon=False, loc="lower left")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

Path("figures").mkdir(exist_ok=True)

fig.savefig("figures/perplexity.pdf",
            bbox_inches="tight")

fig.savefig("figures/perplexity.png",
            dpi=600, bbox_inches="tight")

plt.close(fig)

print("Figure 2 saved successfully.")
