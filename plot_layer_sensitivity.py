import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_scores(filename):
    with open(Path("results") / filename) as f:
        return json.load(f)["sensitivity_scores"]

gpu_scores = load_scores(
    "gpu_int8_from_tpu_repair24.json"
)

tpu_scores = load_scores(
    "tpu_int8_from_gpu_repair24.json"
)

projections = [
    "attn/c_attn",
    "attn/c_proj",
    "mlp/c_fc",
    "mlp/c_proj"
]

labels = [
    "Attention input",
    "Attention output",
    "MLP expansion",
    "MLP output"
]

# Arrange sensitivity scores by projection and block
def create_matrix(scores):

    matrix = np.zeros((4, 12))

    for block in range(12):
        for row, projection in enumerate(projections):

            key = f"transformer/h/{block}/{projection}"

            matrix[row, block] = scores[key]

    return matrix

gpu_matrix = create_matrix(gpu_scores)
tpu_matrix = create_matrix(tpu_scores)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "pdf.fonttype": 42
})

fig, axes = plt.subplots(
    2, 1,
    figsize=(7.0, 3.8),
    constrained_layout=True
)

# Use the same color scale for both devices
vmax = max(gpu_matrix.max(), tpu_matrix.max())

for ax, matrix, title in [
    (axes[0], gpu_matrix, "(a) TPU to GPU"),
    (axes[1], tpu_matrix, "(b) GPU to TPU")
]:

    image = ax.imshow(
        matrix,
        cmap="YlOrRd",
        vmin=0,
        vmax=vmax,
        aspect="auto"
    )

    ax.set_xticks(range(12))
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)

    ax.set_title(title, fontsize=10)

    # Display the sensitivity value in each cell
    for i in range(4):
        for j in range(12):

            value = matrix[i, j]

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 0.65 else "black"
            )

axes[1].set_xlabel("Transformer block (zero-indexed)")

cbar = fig.colorbar(
    image,
    ax=axes,
    shrink=0.9,
    pad=0.02
)

cbar.set_label("Relative RMSE")

Path("figures").mkdir(exist_ok=True)

fig.savefig(
    "figures/layer_sensitivity.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "figures/layer_sensitivity.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)

print("Figure 4 saved successfully.")
