# Transferring Low-Precision Calibration Between GPU and TPU

COSC 738 - High Performance Computing
Khalifa University
Project 17 - Fall 2026

## Overview

This project investigates the portability of INT8
calibration statistics between GPU and TPU backends
using GPT-2, JAX and Qwix.

The experiments compare full local calibration,
direct calibration transfer and sensitivity-guided
selective recalibration.

## Hardware

- NVIDIA GeForce RTX 5060 Laptop GPU
- Google TPU v5e-1
- WSL Ubuntu for GPU experiments
- Google Colab for TPU experiments

The laptop GPU was used instead of the suggested G24
allocation because the selected model and batch size
fit within the available accelerator memory.

Hardware details are provided in hardware_gpu.txt
and hardware_tpu.txt.

## Experimental configuration

- Model: GPT-2 Small
- Reference precision: BF16
- Quantized projections: INT8 weights and activations
- Transformer blocks: 12
- Quantized projections: 48
- Sequence length: 256
- Batch size: 4
- Static range multiplier: 3.0
- Calibration dataset: FineWeb-Edu
- Evaluation dataset: WikiText-103
- Calibration sequences: 128
- Evaluation sequences: 1108
- Evaluated next-token predictions: 282540
- Selective repair budgets: 4, 12 and 24 projections

Model revisions, dataset revisions and recorded
checksums are provided in data/metadata.json.

## Experiments

| ID | Experiment |
|---|---|
| E1 | GPU BF16 reference |
| E2 | TPU BF16 reference |
| E3 | GPU local INT8 calibration |
| E4 | TPU local INT8 calibration |
| E5 | GPU-to-TPU calibration transfer |
| E6 | TPU-to-GPU calibration transfer |
| E7 | Selective TPU recalibration |
| E8 | Selective GPU recalibration |

## Reproduce the tables and figures

The recorded results can be analyzed without a
GPU or TPU and without downloading the model.

From a Python environment with NumPy and Matplotlib:

    bash reproduce_results.sh

This regenerates the five paper figures and the
experimental CSV tables.

The executed Jupyter notebook is available as:

    Project17_Results.ipynb

## GPU environment

The original experimental dependencies are recorded in:

    requirements_gpu.txt

The final environment, including visualization and
notebook dependencies, is recorded in:

    requirements_gpu_final.txt

A compatible CUDA driver and GPU are required for
accelerator experiments.

## TPU environment

The recorded essential TPU package versions are in:

    requirements_tpu.txt

A supported Google TPU runtime is required.

This file records the essential package versions,
rather than a complete Colab environment snapshot.

## Model preparation

To download the exact pretrained model revision:

    python download_model.py

The fixed experimental token arrays are included
in the data directory. Use these arrays to reproduce
the original experimental comparisons.

The prepare_data.py script records the original data
preparation procedure. Running it again may resolve
newer dataset and model revisions.

## GPU experiments

Disable the compilation cache and Triton GEMM path
for consistency with the final GPU experiments.

Local calibration:

    JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false python int8_calibration.py

TPU-to-GPU direct transfer:

    JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false python int8_calibration.py --source-stats results/tpu_gpt2_calibration.msgpack --source-backend tpu

Selective GPU recalibration:

    JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false python int8_calibration.py --source-stats results/tpu_gpt2_calibration.msgpack --source-backend tpu --repair-projections 4

Repeat with repair budgets of 12 and 24.

## TPU experiments

Local calibration:

    JAX_PLATFORMS=tpu JAX_ENABLE_COMPILATION_CACHE=false python int8_calibration.py

GPU-to-TPU direct transfer:

    JAX_PLATFORMS=tpu JAX_ENABLE_COMPILATION_CACHE=false python int8_calibration.py --source-stats results/gpu_gpt2_calibration.msgpack --source-backend gpu

Selective TPU recalibration:

    JAX_PLATFORMS=tpu JAX_ENABLE_COMPILATION_CACHE=false python int8_calibration.py --source-stats results/gpu_gpt2_calibration.msgpack --source-backend gpu --repair-projections 4

Repeat with repair budgets of 12 and 24.

On Colab, avoid initializing the TPU in the notebook
process before launching a separate Python process.

Run accelerator experiments in a separate copy of
the project to preserve the original recorded results.

## Extended performance benchmark

GPU:

    JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false python benchmark_extended.py --source-stats results/tpu_gpt2_calibration.msgpack --source-backend tpu

TPU:

    JAX_PLATFORMS=tpu JAX_ENABLE_COMPILATION_CACHE=false python benchmark_extended.py --source-stats results/gpu_gpt2_calibration.msgpack --source-backend gpu

The benchmark includes input transfer, model execution
and transfer of the complete output back to the host.

Tokenization and model loading are excluded.

## GPU profiling

    JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false python profile_inference.py --source-stats results/tpu_gpt2_calibration.msgpack --source-backend tpu

Recorded execution traces are included in:

    results/profiles/

StableHLO and optimized HLO files are provided for
compiler-level operation verification.

## Results

- results/: Experimental JSON files, calibration
  statistics, compiler outputs and profiling traces.
- tables/: Summary tables and raw latency CSV files.
- figures/: Figures in PDF and PNG formats.
- diagnostics/: Earlier exploratory experiments
  and supporting correctness checks.

## Main findings

Direct calibration transfer maintained comparable
INT8 prediction quality while eliminating new
target-device calibration passes.

Selective recalibration reduced the number of
projections requiring calibration but increased
total preparation costs.

INT8 improved forward-pass performance on both
platforms, but transfer-inclusive performance
improvements differed between the two backends.

## Limitations

- One transformer model and one hardware pair.
- Preparation timings are individual measurements.
- Sensitivity scores may include propagated errors.
- Earlier test results were inspected before final
  range selection using validation data.
- Process-level memory measurements do not isolate
  individual precision configurations.
- TPU runtime profiling traces were not collected.
- Physical instruction-level utilization counters
  were not measured.
- Cross-device latency differences are not interpreted
  as algorithmic speedups.


## Notebook execution

Register the Python environment as a Jupyter kernel:

    python -m ipykernel install --user --name project17-aligned

Execute the notebook:

    python -m nbconvert --to notebook --execute --inplace Project17_Results.ipynb

## Historical diagnostic scripts

The diagnostics directory contains supporting scripts
and exploratory results from earlier development stages.
Some scripts depend on the original directory layout
and earlier versions of the main implementation.
They are not required to reproduce the final tables
and figures.

## Before-and-after Roofline analysis

Additional Roofline benchmarks characterize representative
GPT-2 projection shapes before and after INT8 quantization.

GPU benchmark:

    JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false python roofline_benchmark.py

TPU benchmark:

    JAX_PLATFORMS=tpu JAX_ENABLE_COMPILATION_CACHE=false python roofline_benchmark.py

The recorded measurements, execution logs and compiled HLO
files are included in results/roofline/.

To reproduce the Roofline figure:

    python plot_roofline.py

To export the raw timing measurements:

    python export_roofline.py

The Roofline analysis uses measured streaming bandwidth
and GEMM reference rates with analytically modeled tensor
traffic. The plotted aggregate points characterize
synthetic projection benchmarks rather than full-model
inference.

The empirical reference roofs are not guaranteed hardware
maximums. Actual off-chip memory traffic was not measured.
