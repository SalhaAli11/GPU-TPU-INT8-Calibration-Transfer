from pathlib import Path

# Reuse the model and calibration setup
source = Path("int8_calibration.py").read_text()
exec(source.split("# Selective recalibration")[0])

def memory_stats():
    try:
        return jax.devices()[0].memory_stats()
    except Exception as e:
        return {"unavailable": str(e)}

def benchmark(forward, parameters, label):

    sample_batch = jax.device_put(evaluation[:4])

    compiled = forward.lower(
        parameters, sample_batch
    ).compile()

    # Warm-up
    for _ in range(3):
        compiled(
            parameters, sample_batch
        ).block_until_ready()

    latencies = []
    memory_before = memory_stats()

    # Three repetitions of 20 batches
    for repeat in range(3):
        for i in range(0, 80, 4):

            host_batch = evaluation[i:i+4]

            start = time.perf_counter()

            batch = jax.device_put(host_batch)
            output = compiled(parameters, batch)

            host_output = np.asarray(
                jax.device_get(output)
            )

            latencies.append(
                (time.perf_counter() - start) * 1000
            )

        print(label, "repetition", repeat + 1)

    return {
        "precision": label,
        "batches": len(latencies),
        "mean_e2e_ms": float(np.mean(latencies)),
        "median_e2e_ms": float(np.median(latencies)),
        "p95_e2e_ms": float(
            np.percentile(latencies, 95)
        ),
        "memory_before": memory_before,
        "memory_after": memory_stats(),
        "raw_latencies_ms": latencies
    }

results = {
    "backend": backend,
    "device": str(jax.devices()[0]),
    "bf16": benchmark(
        dense_forward, dense_params, "BF16"
    ),
    "int8": benchmark(
        int8_forward, int8_params, "INT8"
    )
}

# Preserve the original experimental measurements
output_file = Path(
    f"results/{backend}_extended_performance_reproduced.json"
)

output_file.write_text(
    json.dumps(results, indent=4, default=str)
)

print(json.dumps(results, indent=4, default=str))
