import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

root = Path("results/roofline")

gpu = json.loads(
    (root / "gpu_roofline.json").read_text()
)

tpu = json.loads(
    (root / "tpu_roofline.json").read_text()
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42
})

colors = {
    "BF16": "#35648D",
    "INT8": "#C28B42"
}

intensity = np.logspace(0, 4, 500)

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.0, 3.3),
    sharey=True
)


def aggregate(data, precision):

    records = [
        r for r in data["projections"]
        if r["precision"] == precision
    ]

    assert len(records) == 4

    operations = sum(
        r["gemm_operations"] for r in records
    )

    traffic = sum(
        r["modeled_bytes"] for r in records
    )

    latency = sum(
        r["median_s"] for r in records
    )

    ai = operations / traffic
    performance = operations / latency / 1e12

    return ai, performance


def draw_roofline(ax, data, title):

    bandwidth = data["bandwidth"]["effective_GB_s"]

    for precision in ["BF16", "INT8"]:

        peak = max(
            r["effective_TOPS"]
            for r in data["compute_reference"]
            if r["precision"] == precision
        )

        roof = np.minimum(
            peak,
            bandwidth * intensity / 1000
        )

        ax.plot(
            intensity,
            roof,
            color=colors[precision],
            linestyle="-" if precision == "BF16" else "--",
            linewidth=1.6
        )

        # Estimated ridge point
        ridge = peak * 1000 / bandwidth

        ax.axvline(
            ridge,
            color=colors[precision],
            linestyle=":",
            linewidth=0.7,
            alpha=0.5
        )

        ax.scatter(
            ridge, peak,
            marker="x",
            color=colors[precision],
            s=24
        )

    before = aggregate(data, "BF16")
    after = aggregate(data, "INT8")

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlim(20, 2000)
    ax.set_ylim(0.5, 500)

    # Show the direction of optimization
    ax.annotate(
        "",
        xy=after,
        xytext=before,
        arrowprops=dict(
            arrowstyle="-|>",
            color="black",
            linewidth=1.4,
            mutation_scale=8,
            shrinkA=2,
            shrinkB=2
        ),
        zorder=6
    )

    # Before and after performance points
    ax.scatter(
        *before,
        color=colors["BF16"],
        edgecolor="black",
        linewidth=0.5,
        s=16,
        zorder=5
    )

    ax.scatter(
        *after,
        color=colors["INT8"],
        edgecolor="black",
        linewidth=0.5,
        s=16,
        zorder=5
    )

    ax.annotate(
        "Before\n(BF16)",
        xy=before,
        xytext=(-22, -25),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=colors["BF16"],
        arrowprops=dict(
            arrowstyle="-",
            color=colors["BF16"],
            linewidth=0.7,
            shrinkB=3
        )
    )

    ax.annotate(
        "After\n(INT8)",
        xy=after,
        xytext=(20, 23),
        textcoords="offset points",
        ha="left",
        fontsize=8,
        color=colors["INT8"],
        arrowprops=dict(
            arrowstyle="-",
            color=colors["INT8"],
            linewidth=0.7,
            shrinkB=3
        )
    )

    ax.set_title(title, fontsize=10)

    ax.set_xlabel(
        "Modeled arithmetic intensity (ops/B)"
    )

    ax.grid(
        which="major",
        linestyle=":",
        alpha=0.25
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    print(title)
    print("BF16:", before)
    print("INT8:", after)


draw_roofline(
    axes[0], gpu,
    "(a) RTX 5060 Laptop GPU"
)

draw_roofline(
    axes[1], tpu,
    "(b) Google TPU v5e-1"
)

axes[0].set_ylabel(
    "Effective throughput (TOPS)"
)

legend = [
    Line2D(
        [0], [0],
        color=colors["BF16"],
        linewidth=1.6,
        label="BF16 reference"
    ),
    Line2D(
        [0], [0],
        color=colors["INT8"],
        linestyle="--",
        linewidth=1.6,
        label="INT8 reference"
    )
]

fig.legend(
    handles=legend,
    loc="upper center",
    ncol=2,
    frameon=False
)

fig.tight_layout(rect=[0, 0, 1, 0.89])

Path("figures").mkdir(exist_ok=True)

fig.savefig(
    "figures/roofline.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "figures/roofline.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)

print("Final Roofline figure saved successfully.")
