import json
from pathlib import Path
from textwrap import dedent

cells = []

def markdown(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(text).strip().splitlines(True)
    })

def code(text):
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": dedent(text).strip().splitlines(True)
    })


markdown("""
# Transferring Low-Precision Calibration Between GPU and TPU

**COSC 738 – High Performance Computing**

**Khalifa University**

## Project 17

This notebook reproduces the experimental tables and figures
using the recorded GPU and TPU measurements.

Model: GPT-2 Small

GPU: NVIDIA GeForce RTX 5060 Laptop GPU

TPU: Google TPU v5e-1

Frameworks: JAX, Flax and Qwix
""")


markdown("""
## 1. Setup

The notebook uses previously collected experimental results.
No accelerator is required for the results analysis.
""")

code("""
import csv
import json
import sys
import subprocess
import numpy as np

from pathlib import Path
from IPython.display import display, Image, Markdown

def run_script(filename):
    result = subprocess.run(
        [sys.executable, filename],
        check=True,
        capture_output=True,
        text=True
    )
    print(result.stdout)

def load_csv(filename):
    with open(Path("tables") / filename) as f:
        return list(csv.DictReader(f))

def show_table(rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"
    ]

    for row in rows:
        values = []

        for column in columns:
            value = row[column]

            try:
                value = f"{float(value):.4f}"
            except (ValueError, TypeError):
                pass

            values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    display(Markdown("\\n".join(lines)))
""")


markdown("""
## 2. Model and dataset configuration

The metadata records the model revision, dataset information
and experimental data checksums.
""")

code("""
metadata = json.loads(
    Path("data/metadata.json").read_text()
)

print(json.dumps(metadata, indent=4))

calibration = np.load("data/calibration.npy")
evaluation = np.load("data/evaluation.npy")
validation = np.load("data/validation.npy")

print("Calibration:", calibration.shape)
print("Evaluation:", evaluation.shape)
print("Validation:", validation.shape)

assert calibration.shape == (128, 256)
assert evaluation.shape == (1108, 256)
assert validation.shape == (64, 256)
""")


markdown("""
## 3. Experimental results

Regenerate the CSV files from the saved JSON measurements.
""")

code("""
run_script("export_results.py")

calibration_results = load_csv(
    "calibration_summary.csv"
)

inference_results = load_csv(
    "inference_summary.csv"
)

extended_results = load_csv(
    "extended_performance.csv"
)

raw_latency = load_csv("raw_latency.csv")

assert len(calibration_results) == 10
assert len(inference_results) == 20
assert len(extended_results) == 4
assert len(raw_latency) == 5780

print("Result counts verified.")
""")


markdown("""
## 4. Calibration preparation cost

Compare local calibration, direct transfer and selective
recalibration of 4, 12 and 24 projections.
""")

code("""
show_table(calibration_results, [
    "target",
    "method",
    "target_projections",
    "repair_ranking_s",
    "calibration_time_s",
    "total_preparation_s"
])

run_script("plot_preparation_time.py")

display(Image(
    filename="figures/preparation_time.png",
    width=600
))
""")


markdown("""
## 5. Prediction quality

Perplexity is used to compare the prediction quality of
the different calibration strategies.
""")

code("""
show_table(calibration_results, [
    "target",
    "method",
    "perplexity"
])

run_script("plot_perplexity.py")

display(Image(
    filename="figures/perplexity.png",
    width=600
))
""")


markdown("""
## 6. Inference performance

Compare synchronized forward-pass latency with latency
including input and output transfers between the host
and accelerator.
""")

code("""
transfer_results = [
    row for row in inference_results
    if row["method"] == "Transfer"
]

show_table(transfer_results, [
    "target",
    "precision",
    "mean_ms",
    "median_ms",
    "p95_ms"
])

show_table(extended_results, [
    "target",
    "precision",
    "mean_ms",
    "median_ms",
    "p95_ms"
])

run_script("plot_inference_latency.py")

display(Image(
    filename="figures/inference_latency.png",
    width=850
))
""")


markdown("""
## 7. Memory analysis

Parameter storage and compiler memory estimates are
reported separately from process-level peak memory.
""")

code("""
for row in transfer_results:

    parameters = float(
        row["parameter_bytes"]
    ) / 1e6

    compiler_memory = float(
        row["compiler_total_bytes"]
    ) / 1e6

    print(
        row["target"],
        row["precision"],
        f"Parameters: {parameters:.2f} MB",
        f"Compiler estimate: {compiler_memory:.2f} MB"
    )

print()

for row in extended_results:
    peak = float(row["process_peak_bytes"]) / 1e6

    print(
        row["target"],
        row["precision"],
        f"Process-level peak: {peak:.2f} MB"
    )
""")


markdown("""
## 8. Layer-level sensitivity

Relative RMSE measures numerical discrepancies between
BF16 and transferred INT8 intermediate outputs.
The scores may include propagated numerical errors.
""")

code("""
run_script("plot_layer_sensitivity.py")

display(Image(
    filename="figures/layer_sensitivity.png",
    width=850
))
""")


markdown("""
## 9. Calibration transfer and selective repair

Calculate the relative preparation-time savings and
perplexity differences for direct transfer.
""")

code("""
for target in ["gpu", "tpu"]:

    local = next(
        row for row in calibration_results
        if row["target"] == target
        and row["method"] == "Local"
    )

    transfer = next(
        row for row in calibration_results
        if row["target"] == target
        and row["method"] == "Transfer"
    )

    local_time = float(local["total_preparation_s"])
    transfer_time = float(
        transfer["total_preparation_s"]
    )

    saving = 100 * (
        local_time - transfer_time
    ) / local_time

    local_ppl = float(local["perplexity"])
    transfer_ppl = float(transfer["perplexity"])

    quality_change = 100 * (
        transfer_ppl - local_ppl
    ) / local_ppl

    print(target.upper())
    print(f"Preparation reduction: {saving:.2f}%")
    print(f"Perplexity change: {quality_change:.2f}%")
    print()
""")



markdown("""
## 9.1. Before-and-after Roofline analysis

Representative GPT-2 projection shapes were benchmarked
using synthetic BF16 and INT8 inputs on GPU and TPU.

Arithmetic intensity is calculated from modeled tensor
traffic. Streaming bandwidth, GEMM reference rates and
projection execution times are experimentally measured.

Each plotted performance point aggregates four projection
shapes using total GEMM operations divided by the sum
of their measured median execution times.
""")

code("""
run_script("export_roofline.py")
run_script("plot_roofline.py")

display(Image(
    filename="figures/roofline.png",
    width=850
))
""")

markdown("""
The higher INT8 computational reference rates and modeled
arithmetic intensity did not consistently translate into
higher achieved projection throughput.

The Roofline comparison characterizes quantization rather
than calibration transfer alone. It does not use measured
off-chip memory traffic or directly measured full-model
throughput.
""")

markdown("""
## 10. Experimental limitations

- One transformer model and one GPU-TPU hardware pair.
- Preparation times are individual measurements.
- Transfer-inclusive latency excludes tokenization and
  model loading.
- Process-level peak memory includes model preparation
  and resident parameter sets.
- GPU runtime profiling was collected; TPU operation
  verification relies on compiler outputs.
- Sensitivity scores may include propagated errors.
- Earlier exploratory test-set results were inspected
  before selecting the final range multiplier using
  validation data.
- The notebook reproduces results analysis, not new
  accelerator measurements.
""")


markdown("""
## 11. Conclusion

Direct calibration transfer maintained comparable INT8
prediction quality while eliminating target-device
calibration passes.

Selective recalibration reduced the number of projections
requiring calibration but increased total preparation
time because of additional computational overhead.

The results demonstrate the importance of evaluating
both computation and data movement in heterogeneous
computing environments.
""")


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (Project 17)",
            "language": "python",
            "name": "project17-aligned"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

Path("Project17_Results.ipynb").write_text(
    json.dumps(notebook, indent=2)
)

print("Project17_Results.ipynb created successfully.")
