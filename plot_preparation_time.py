import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Read preparation time from the saved results
def get_time(filename):
    with open(Path("results") / filename) as f:
        data = json.load(f)

    if "total_preparation_s" in data:
        return data["total_preparation_s"]

    # Sum the individual timings for the earlier GPU run
    return sum(data[key] for key in [
        "calibration_init_s",
        "calibration_compile_s",
        "calibration_time_s",
        "quantization_time_s"
    ])


methods = [
    "Local",
    "Transfer",
    "Repair 4",
    "Repair 12",
    "Repair 24"
]

gpu = [
    get_time("gpu_int8_local.json"),
    get_time("gpu_int8_from_tpu.json"),
    get_time("gpu_int8_from_tpu_repair4.json"),
    get_time("gpu_int8_from_tpu_repair12.json"),
    get_time("gpu_int8_from_tpu_repair24.json")
]

tpu = [
    get_time("tpu_int8_local.json"),
    get_time("tpu_int8_from_gpu.json"),
    get_time("tpu_int8_from_gpu_repair4.json"),
    get_time("tpu_int8_from_gpu_repair12.json"),
    get_time("tpu_int8_from_gpu_repair24.json")
]

# Figure settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42
})

x = np.arange(len(methods))

# Bar width and spacing
width = 0.30
offset = 0.20

fig, ax = plt.subplots(figsize=(3.5, 2.6))

bars_gpu = ax.bar(
    x - offset, gpu, width,
    label="Target GPU",
    color="#35648D",
    edgecolor="black",
    linewidth=0.5
)

bars_tpu = ax.bar(
    x + offset, tpu, width,
    label="Target TPU",
    color="#E3B778",
    edgecolor="black",
    linewidth=0.5,
    hatch="//"
)

ax.set_ylabel("Target preparation time (s)")
ax.set_xticks(x)
ax.set_xticklabels(methods, rotation=25, ha="right")

ax.set_ylim(0, max(gpu + tpu) * 1.20)

ax.legend(
    frameon=False,
    loc="upper left"
)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Display preparation times above the bars
ax.bar_label(
    bars_gpu,
    fmt="%.2f",
    fontsize=6,
    padding=2
)

ax.bar_label(
    bars_tpu,
    fmt="%.2f",
    fontsize=6,
    padding=2
)

fig.tight_layout()

# Save both PDF and PNG versions
Path("figures").mkdir(exist_ok=True)

fig.savefig(
    "figures/preparation_time.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "figures/preparation_time.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)

print("Figure 1 saved successfully.")
