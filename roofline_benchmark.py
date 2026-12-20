import json
import time
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


backend = jax.default_backend()
device = jax.devices()[0]

out = Path("results/roofline")
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(17)

print("Backend:", backend)
print("Device:", device)
print("JAX:", jax.__version__)


# Matrix multiplication
def bf16_dot(a, b):
    return jax.lax.dot_general(
        a, b,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.bfloat16
    )


def int8_dot(a, b):
    return jax.lax.dot_general(
        a, b,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32
    )


# Representative BF16 projection
@jax.jit
def bf16_projection(a, w, bias):
    return bf16_dot(a, w) + bias


# Representative static INT8 projection
@jax.jit
def int8_projection(a, w, act_scale,
                    weight_scale, bias):

    q = jnp.clip(
        jnp.rint(a / act_scale),
        -127, 127
    ).astype(jnp.int8)

    output = int8_dot(q, w)

    output = output.astype(jnp.bfloat16)

    return output * act_scale * weight_scale + bias


# Compile separately and synchronize every execution
def measure(function, args, label):

    compiled = function.lower(*args).compile()

    hlo = compiled.as_text()

    if hlo is not None:
        (out / f"{backend}_{label}_hlo.txt").write_text(hlo)

    for _ in range(3):
        compiled(*args).block_until_ready()

    samples = []

    for _ in range(10):

        start = time.perf_counter()

        result = compiled(*args)
        result.block_until_ready()

        samples.append(time.perf_counter() - start)

    return {
        "median_s": float(np.median(samples)),
        "mean_s": float(np.mean(samples)),
        "samples_s": samples
    }


# Measure effective streaming bandwidth
@jax.jit
def stream_add(a, b):
    return a + b


def measure_bandwidth():

    n = 2**25

    a = jax.device_put(
        rng.standard_normal(n, dtype=np.float32)
    )

    b = jax.device_put(
        rng.standard_normal(n, dtype=np.float32)
    )

    a.block_until_ready()
    b.block_until_ready()

    timing = measure(
        stream_add, (a, b), "stream_add"
    )

    # Two input reads and one output write
    modeled_bytes = 3 * n * 4

    bandwidth = (
        modeled_bytes / timing["median_s"] / 1e9
    )

    print("Effective bandwidth:", bandwidth, "GB/s")

    return {
        "elements": n,
        "modeled_bytes": modeled_bytes,
        "effective_GB_s": bandwidth,
        **timing
    }


# Large matrix multiplication reference rates
def measure_compute_reference():

    records = []

    for size in [4096, 6144]:

        for precision in ["BF16", "INT8"]:

            a = jax.device_put(
                rng.integers(
                    -16, 17,
                    size=(size, size),
                    dtype=np.int8
                )
            )

            b = jax.device_put(
                rng.integers(
                    -16, 17,
                    size=(size, size),
                    dtype=np.int8
                )
            )

            if precision == "BF16":

                a = a.astype(jnp.bfloat16)
                b = b.astype(jnp.bfloat16)

                function = jax.jit(bf16_dot)

            else:

                function = jax.jit(int8_dot)

            a.block_until_ready()
            b.block_until_ready()

            timing = measure(
                function,
                (a, b),
                f"reference_{precision}_{size}"
            )

            operations = 2 * size**3

            tops = (
                operations / timing["median_s"] / 1e12
            )

            records.append({
                "precision": precision,
                "matrix_size": size,
                "operations": operations,
                "effective_TOPS": tops,
                **timing
            })

            print(
                precision, size,
                "reference TOPS:", tops
            )

    return records


# GPT-2 projection shapes
shapes = [
    ("Attention input", 1024, 768, 2304),
    ("Attention output", 1024, 768, 768),
    ("MLP expansion", 1024, 768, 3072),
    ("MLP output", 1024, 3072, 768)
]


def measure_projections():

    records = []

    for index, (name, m, k, n) in enumerate(shapes):

        a = jax.device_put(
            rng.standard_normal((m, k), dtype=np.float32)
        ).astype(jnp.bfloat16)

        w8 = jax.device_put(
            rng.integers(
                -32, 33,
                size=(k, n),
                dtype=np.int8
            )
        )

        act_scale = jnp.asarray(
            0.05, dtype=jnp.bfloat16
        )

        weight_scale = jnp.full(
            (n,), 0.02, dtype=jnp.bfloat16
        )

        w16 = (
            w8.astype(jnp.bfloat16) * weight_scale
        )

        bias = jnp.zeros((n,), dtype=jnp.bfloat16)

        jax.block_until_ready(
            (a, w8, w16, bias, act_scale, weight_scale)
        )

        operations = 2 * m * n * k

        cases = [
            (
                "BF16",
                bf16_projection,
                (a, w16, bias),
                2 * (m*k + k*n + m*n + n)
            ),
            (
                "INT8",
                int8_projection,
                (a, w8, act_scale, weight_scale, bias),
                2*m*k + k*n + 2*m*n + 4*n + 2
            )
        ]

        for precision, function, args, modeled_bytes in cases:

            timing = measure(
                function,
                args,
                f"projection_{index}_{precision}"
            )

            intensity = operations / modeled_bytes

            performance = (
                operations / timing["median_s"] / 1e12
            )

            records.append({
                "projection": name,
                "precision": precision,
                "M": m,
                "K": k,
                "N": n,
                "gemm_operations": operations,
                "modeled_bytes": modeled_bytes,
                "modeled_ops_per_byte": intensity,
                "effective_gemm_TOPS": performance,
                **timing
            })

            print(
                name, precision,
                "AI:", round(intensity, 2),
                "TOPS:", round(performance, 3)
            )

    return records


results = {
    "backend": backend,
    "device": str(device),
    "python": platform.python_version(),
    "jax": jax.__version__,
    "bandwidth": measure_bandwidth(),
    "compute_reference": measure_compute_reference(),
    "projections": measure_projections()
}

filename = out / f"{backend}_roofline.json"

filename.write_text(
    json.dumps(results, indent=4)
)

print("Results saved:", filename)
print("Roofline benchmarking completed.")
