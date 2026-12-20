from pathlib import Path

# Reuse the existing model and calibration setup
source = Path("int8_calibration.py").read_text()
exec(source.split("# Selective recalibration")[0])

assert backend == "gpu"

def profile_model(forward, parameters, label):

    batch = jax.device_put(evaluation[:4])

    compiled = forward.lower(
        parameters, batch
    ).compile()

    # Warm-up before profiling
    for _ in range(3):
        compiled(parameters, batch).block_until_ready()

    trace_dir = f"results/profiles/gpu_{label}"

    print("Profiling:", label)

    with jax.profiler.trace(
        trace_dir,
        create_perfetto_trace=True
    ):

        with jax.profiler.TraceAnnotation("forward_pass"):
            for _ in range(10):
                compiled(
                    parameters, batch
                ).block_until_ready()

        with jax.profiler.TraceAnnotation("host_device_transfer"):
            for i in range(0, 40, 4):
                input_batch = jax.device_put(
                    evaluation[i:i+4]
                )
                output = compiled(parameters, input_batch)
                host_output = np.asarray(
                    jax.device_get(output)
                )

    print("Trace saved:", trace_dir)

profile_model(dense_forward, dense_params, "bf16")
profile_model(int8_forward, int8_params, "int8")

print("Profiling completed.")
