import time
import json
import hashlib
import numpy as np
import jax
import jax.numpy as jnp
import qwix

from pathlib import Path
from flax import linen as nn
from flax import serialization
from flax.traverse_util import flatten_dict, unflatten_dict
from transformers import FlaxGPT2LMHeadModel
from transformers.models.gpt2 import modeling_flax_gpt2 as gpt2

BATCH_SIZE = 4
backend = jax.default_backend()

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--source-stats", type=Path)
parser.add_argument(
    "--source-backend", choices=["gpu", "tpu"]
)
parser.add_argument(
    "--repair-projections",
    type=int,
    choices=[0, 4, 12, 24],
    default=0
)
parser.add_argument(
    "--same-device-check",
    action="store_true"
)
args = parser.parse_args()

if args.repair_projections:
    assert args.source_stats is not None


transfer = args.source_stats is not None

if transfer:
    assert args.source_backend is not None
    assert (
        args.source_backend != backend
        or args.same_device_check
    )
else:
    assert args.source_backend is None

calibration_source = (
    args.source_backend if transfer else backend
)

label = (
    f"int8_from_{calibration_source}"
    if transfer else "int8_local"
)


Path("results").mkdir(exist_ok=True)

print("Device:", jax.devices()[0], flush=True)

# Load the same calibration and evaluation data
calibration = np.load("data/calibration.npy")
evaluation = np.load("data/evaluation.npy")

metadata = json.loads(
    Path("data/metadata.json").read_text()
)

for name, array in [
    ("calibration", calibration),
    ("evaluation", evaluation)
]:
    checksum = hashlib.sha256(array.tobytes()).hexdigest()
    assert checksum == metadata[name + "_sha256"]

if args.same_device_check:
    assert transfer
    assert args.source_backend == backend
    assert args.repair_projections > 0

    # Short validation run for software checking
    evaluation = np.load("data/validation.npy")[:4]

    print("Same-device implementation check")

print("Calibration shape:", calibration.shape)
print("Evaluation shape:", evaluation.shape)

# Load pretrained GPT-2
model = FlaxGPT2LMHeadModel.from_pretrained(
    "model", dtype=jnp.bfloat16
)

params = jax.device_put(model.to_bf16(model.params))

sample = jax.device_put(calibration[:BATCH_SIZE])

# Original BF16 output for correctness checking
original_logits = jax.jit(
    lambda p, x: model(x, params=p, train=False).logits
)(params, sample).block_until_ready()

# Convert GPT-2 projection weights to Dense layout
flat_params = flatten_dict(params)
converted = 0

for path in flat_params:
    if (
        path[-1] == "kernel"
        and path[-2] in ("c_attn", "c_proj", "c_fc")
    ):
        flat_params[path] = flat_params[path].T
        converted += 1

dense_params = unflatten_dict(flat_params)

assert converted == 48
print("Converted projection layers:", converted)

# Use Dense layers with the same pretrained weights
gpt2.FlaxConv1D = nn.Dense

dense_model = gpt2.FlaxGPT2LMHeadModule(
    config=model.config,
    dtype=jnp.bfloat16
)

def inputs(ids):
    mask = jnp.ones_like(ids)
    pos = jnp.broadcast_to(
        jnp.arange(ids.shape[1], dtype=jnp.int32),
        ids.shape
    )
    return ids, mask, pos

@jax.jit
def dense_forward(p, ids):
    return dense_model.apply(
        {"params": p},
        *inputs(ids),
        deterministic=True,
        return_dict=False
    )[0]

dense_logits = dense_forward(
    dense_params, sample
).block_until_ready()

difference = jnp.abs(
    original_logits.astype(jnp.float32)
    - dense_logits.astype(jnp.float32)
)

layout_mae = float(jnp.mean(difference))
layout_max = float(jnp.max(difference))

equivalent = bool(jnp.allclose(
    original_logits.astype(jnp.float32),
    dense_logits.astype(jnp.float32),
    rtol=0.01,
    atol=0.05
))

print("Layout check MAE:", layout_mae)
print("Layout check maximum error:", layout_max)
print("Layout equivalence:", equivalent)

assert equivalent, "Dense conversion check failed"

del original_logits, dense_logits, difference

# Quantize attention and MLP projection layers
rules = [
    qwix.QuantizationRule(
        module_path=r"transformer/h/\d+/(attn|mlp)/(c_attn|c_proj|c_fc)",
        weight_qtype="int8",
        act_qtype="int8",
        act_static_scale=True,
        act_batch_axes=(0, 1)
    )
]

transfer_load_s = 0.0
if not transfer:
    # Collect static calibration statistics
    print("Initializing calibration...", flush=True)

    qt_model = qwix.quantize_model(
        dense_model, qwix.QtProvider(rules)
    )

    start = time.perf_counter()

    abstract_vars = jax.eval_shape(
        lambda: qt_model.init(
            jax.random.key(42),
            *inputs(sample),
            deterministic=True,
            return_dict=False
        )
    )

    stats = jax.tree.map(
        lambda x: jnp.zeros(x.shape, x.dtype),
        abstract_vars["quant_stats"]
    )

    jax.block_until_ready(stats)

    calibration_init_s = time.perf_counter() - start

    @jax.jit
    def calibrate(p, stats, ids):
        _, updated = qt_model.apply(
            {"params": p, "quant_stats": stats},
            *inputs(ids),
            deterministic=True,
            return_dict=False,
            mutable=["quant_stats"]
        )
        return updated["quant_stats"]

    # Compile calibration separately
    start = time.perf_counter()

    calibrate_fn = calibrate.lower(
        dense_params, stats, sample
    ).compile()

    calibration_compile_s = time.perf_counter() - start

    # Process all FineWeb-Edu calibration batches
    start = time.perf_counter()

    for i in range(0, len(calibration), BATCH_SIZE):

        batch = jax.device_put(
            calibration[i:i + BATCH_SIZE]
        )

        stats = calibrate_fn(
            dense_params, stats, batch
        )

        jax.block_until_ready(stats)

        print(
            "Calibration sequences:",
            i + BATCH_SIZE,
            "/", len(calibration),
            flush=True
        )

    calibration_time_s = time.perf_counter() - start

    # Verify calibration coverage
    flat_stats = flatten_dict(stats)

    counts = {
        "/".join(path[:-1]): int(value)
        for path, value in flat_stats.items()
        if path[-1] == "count"
    }

    expected_batches = len(calibration) // BATCH_SIZE

    assert len(counts) == 48
    assert all(n == expected_batches for n in counts.values())

    print("Calibrated projections:", len(counts))

    # Save statistics for cross-device transfer
    stats_file = Path(
        f"results/{backend}_gpt2_calibration.msgpack"
    )

    stats_file.write_bytes(
        serialization.to_bytes(jax.device_get(stats))
    )

    print("Calibration saved:", stats_file)

else:
    start = time.perf_counter()

    stats_file = args.source_stats

    stats = serialization.msgpack_restore(
        stats_file.read_bytes()
    )

    stats = jax.device_put(stats)
    jax.block_until_ready(stats)

    transfer_load_s = time.perf_counter() - start

    counts = {
        "/".join(path[:-1]): int(value)
        for path, value in flatten_dict(stats).items()
        if path[-1] == "count"
    }

    expected_batches = len(calibration) // BATCH_SIZE

    assert len(counts) == 48
    assert all(
        n == expected_batches for n in counts.values()
    )

    calibration_init_s = 0.0
    calibration_compile_s = 0.0
    calibration_time_s = 0.0

    print("Calibration source:", calibration_source)
    print("Evaluation device:", backend)
    print("New calibration batches: 0")

# Construct the static INT8 model
ptq_model = qwix.quantize_model(
    dense_model, qwix.PtqProvider(rules)
)

start = time.perf_counter()

template = jax.eval_shape(
    lambda: ptq_model.init(
        jax.random.key(42),
        *inputs(sample),
        deterministic=True,
        return_dict=False
    )
)["params"]

# Static range multiplier selected on validation data
RANGE_MULTIPLIER = 3.0

adjusted_stats = unflatten_dict({
    path: (
        value * RANGE_MULTIPLIER
        if path[-1] == "sum_of_absmax"
        else value
    )
    for path, value in flatten_dict(stats).items()
})

print("Static range multiplier:", RANGE_MULTIPLIER)

int8_params = qwix.quantize_params(
    dense_params, template, adjusted_stats
)

jax.block_until_ready(int8_params)

quantization_time_s = time.perf_counter() - start

# Verify INT8 parameter storage
int8_values = sum(
    x.size for x in jax.tree.leaves(int8_params)
    if x.dtype == jnp.int8
)

assert int8_values > 0
print("Stored INT8 values:", int8_values)

@jax.jit
def int8_forward(p, ids):
    return ptq_model.apply(
        {"params": p},
        *inputs(ids),
        deterministic=True,
        return_dict=False
    )[0]

@jax.jit
def calculate_loss(logits, ids):
    logits = logits[:, :-1, :].astype(jnp.float32)
    labels = ids[:, 1:]

    log_probs = jax.nn.log_softmax(logits, axis=-1)

    selected = jnp.take_along_axis(
        log_probs, labels[..., None], axis=-1
    )

    return -jnp.sum(selected)

# Evaluate both precisions using the same model layout
def evaluate(forward, p, label):

    print("Evaluating:", label, flush=True)

    batch = jax.device_put(
        evaluation[:BATCH_SIZE]
    )

    start = time.perf_counter()
    lowered = forward.lower(p, batch)
    compiled = lowered.compile()
    compile_s = time.perf_counter() - start

    Path(
        f"results/{backend}_{label}_stablehlo.txt"
    ).write_text(lowered.as_text())

    optimized_hlo = compiled.as_text()

    if optimized_hlo:
        Path(
            f"results/{backend}_{label}_optimized_hlo.txt"
        ).write_text(optimized_hlo)

    memory = {}

    try:
        m = compiled.memory_analysis()

        if m is not None:
            for name in [
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "temp_size_in_bytes",
                "alias_size_in_bytes"
            ]:
                value = getattr(m, name, None)
                if value is not None:
                    memory[name] = int(value)
    except Exception as e:
        print("Memory analysis unavailable:", e)

    for _ in range(3):
        compiled(p, batch).block_until_ready()

    total_loss = 0.0
    total_tokens = 0
    latencies = []

    for i in range(0, len(evaluation), BATCH_SIZE):

        batch = jax.device_put(
            evaluation[i:i + BATCH_SIZE]
        )
        batch.block_until_ready()

        start = time.perf_counter()

        logits = compiled(
            p, batch
        ).block_until_ready()

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

        total_loss += float(
            calculate_loss(logits, batch)
        )

        total_tokens += (
            batch.shape[0] * (batch.shape[1] - 1)
        )

        if i % 100 == 0:
            print(
                label, "evaluated sequences:",
                i + BATCH_SIZE,
                flush=True
            )

    result = {
        "backend": backend,
        "device": str(jax.devices()[0]),
        "precision": label,
        "perplexity": float(np.exp(
            total_loss / total_tokens
        )),
        "evaluated_tokens": total_tokens,
        "compile_time_s": compile_s,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "parameter_bytes": sum(
            x.size * x.dtype.itemsize
            for x in jax.tree.leaves(p)
        ),
        "compiler_memory_estimate": memory
    }

    Path(
        f"results/{backend}_{label}_latencies.json"
    ).write_text(json.dumps(latencies))

    return result


# Selective recalibration
repair_ranking_s = 0.0
selected_projections = []
sensitivity_scores = {}
probe_sequences = 0

if transfer and args.repair_projections:

    import re

    raw_stats = flatten_dict(stats)

    # Identify projection paths from source statistics
    projection_paths = {
        path[:-2]
        for path in raw_stats
        if path[-1] == "count"
    }

    assert len(projection_paths) == 48

    # Capture intermediate projection outputs
    def capture_filter(module, method):
        return (
            isinstance(module, nn.Dense)
            and method == "__call__"
            and module.name in (
                "c_attn", "c_proj", "c_fc"
            )
        )

    @jax.jit
    def measure_sensitivity(bp, qp, ids):

        _, bf = dense_model.apply(
            {"params": bp},
            *inputs(ids),
            deterministic=True,
            return_dict=False,
            capture_intermediates=capture_filter,
            mutable=["intermediates"]
        )

        _, qt = ptq_model.apply(
            {"params": qp},
            *inputs(ids),
            deterministic=True,
            return_dict=False,
            capture_intermediates=capture_filter,
            mutable=["intermediates"]
        )

        bf = flatten_dict(bf["intermediates"])
        qt = flatten_dict(qt["intermediates"])

        scores = {}

        for path in sorted(projection_paths):

            key = path + ("__call__",)

            a = bf[key][0].astype(jnp.float32)
            b = qt[key][0].astype(jnp.float32)

            # Relative root mean squared error
            error = jnp.sqrt(
                jnp.mean((a - b) ** 2)
                / (jnp.mean(a ** 2) + 1e-8)
            )

            scores["/".join(path)] = error

        return scores

    print("Measuring layer sensitivity...", flush=True)

    start = time.perf_counter()

    measured = measure_sensitivity(
        dense_params, int8_params, sample
    )

    jax.block_until_ready(measured)

    sensitivity_scores = {
        name: float(value)
        for name, value in measured.items()
    }

    ranked = sorted(
        sensitivity_scores,
        key=lambda name: (
            -sensitivity_scores[name], name
        )
    )

    selected_projections = ranked[
        :args.repair_projections
    ]

    repair_ranking_s = time.perf_counter() - start
    probe_sequences = BATCH_SIZE

    print("Selected projections:")

    for name in selected_projections:
        print(name, sensitivity_scores[name])

    # Build separate rules for selected and other layers
    selected_paths = {
        tuple(name.split("/"))
        for name in selected_projections
    }

    other_paths = projection_paths - selected_paths

    def exact_pattern(paths):
        return (
            "^(?:"
            + "|".join(
                re.escape("/".join(p))
                for p in sorted(paths)
            )
            + ")$"
        )

    repair_rules = [
        qwix.QuantizationRule(
            module_path=exact_pattern(selected_paths),
            weight_qtype="int8",
            act_qtype="int8",
            act_static_scale=True,
            act_batch_axes=(0, 1)
        ),
        qwix.QuantizationRule(
            module_path=exact_pattern(other_paths),
            weight_qtype="int8",
            act_qtype="int8",
            act_static_scale=False,
            act_batch_axes=(0, 1)
        )
    ]

    start = time.perf_counter()

    repair_model = qwix.quantize_model(
        dense_model, qwix.QtProvider(repair_rules)
    )

    abstract = jax.eval_shape(
        lambda: repair_model.init(
            jax.random.key(42),
            *inputs(sample),
            deterministic=True,
            return_dict=False
        )
    )

    repaired = jax.tree.map(
        lambda x: jnp.zeros(x.shape, x.dtype),
        abstract["quant_stats"]
    )

    jax.block_until_ready(repaired)

    calibration_init_s = time.perf_counter() - start

    @jax.jit
    def repair_pass(p, s, ids):

        _, updated = repair_model.apply(
            {"params": p, "quant_stats": s},
            *inputs(ids),
            deterministic=True,
            return_dict=False,
            mutable=["quant_stats"]
        )

        return updated["quant_stats"]

    start = time.perf_counter()

    compiled_repair = repair_pass.lower(
        dense_params, repaired, sample
    ).compile()

    calibration_compile_s = time.perf_counter() - start

    # Collect statistics only for selected projections
    start = time.perf_counter()

    for i in range(0, len(calibration), BATCH_SIZE):

        batch = jax.device_put(
            calibration[i:i + BATCH_SIZE]
        )

        repaired = compiled_repair(
            dense_params, repaired, batch
        )

        jax.block_until_ready(repaired)

        print(
            "Selective calibration:",
            i + BATCH_SIZE,
            "/", len(calibration),
            flush=True
        )

    calibration_time_s = time.perf_counter() - start

    repaired_flat = flatten_dict(repaired)

    repaired_paths = {
        path[:-2]
        for path in repaired_flat
        if path[-1] == "count"
    }

    assert repaired_paths == selected_paths

    assert all(
        int(value) == expected_batches
        for path, value in repaired_flat.items()
        if path[-1] == "count"
    )

    # Replace only the selected source statistics
    merged = dict(raw_stats)
    merged.update(repaired_flat)

    assert set(merged) == set(raw_stats)

    for path in raw_stats:
        if path[:-2] not in selected_paths:
            assert bool(jnp.array_equal(
                merged[path], raw_stats[path]
            ))

    stats = unflatten_dict(merged)

    label = (
        f"int8_from_{calibration_source}"
        f"_repair{args.repair_projections}"
    )

    Path(
        f"results/{backend}_{label}_calibration.msgpack"
    ).write_bytes(
        serialization.to_bytes(jax.device_get(stats))
    )

    # Apply the fixed range multiplier once
    start = time.perf_counter()

    adjusted_stats = unflatten_dict({
        path: (
            value * RANGE_MULTIPLIER
            if path[-1] == "sum_of_absmax"
            else value
        )
        for path, value in merged.items()
    })

    int8_params = qwix.quantize_params(
        dense_params, template, adjusted_stats
    )

    jax.block_until_ready(int8_params)

    quantization_time_s += time.perf_counter() - start

    print(
        "Recalibrated projections:",
        len(selected_projections)
    )


bf16_results = evaluate(
    dense_forward, dense_params, f"bf16_dense_for_{label}" if transfer else "bf16_dense"
)

int8_results = evaluate(
    int8_forward, int8_params, label
)

results = {
    "experiment": "calibration_transfer" if transfer else "local_static_int8",
    "range_multiplier": RANGE_MULTIPLIER,
    "same_device_check": args.same_device_check,
    "repair_ranking_s": repair_ranking_s,
    "probe_sequences": probe_sequences,
    "sensitivity_scores": sensitivity_scores,
    "selected_projections": selected_projections,
    "target_calibrated_projections": (
        len(selected_projections)
        if transfer else 48
    ),
    "total_preparation_s": (
        transfer_load_s
        + repair_ranking_s
        + calibration_init_s
        + calibration_compile_s
        + calibration_time_s
        + quantization_time_s
    ),
    "calibration_source": calibration_source,
    "evaluation_backend": backend,
    "transfer_load_s": transfer_load_s,
    "calibration_sequences": len(calibration) if (not transfer or selected_projections) else 0,
    "calibration_batches": expected_batches if (not transfer or selected_projections) else 0,
    "source_calibration_batches": expected_batches,
    "calibrated_projections": len(counts),
    "calibration_init_s": calibration_init_s,
    "calibration_compile_s": calibration_compile_s,
    "calibration_time_s": calibration_time_s,
    "quantization_time_s": quantization_time_s,
    "calibration_file_bytes": stats_file.stat().st_size,
    "layout_check_mae": layout_mae,
    "layout_check_max_error": layout_max,
    "int8_parameter_values": int8_values,
    "bf16_reference": bf16_results,
    "int8": int8_results
}

Path(
    f"results/{backend}_{label}.json"
).write_text(json.dumps(results, indent=4))

print(json.dumps(results, indent=4))
print("Experiment completed.")
