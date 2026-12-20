from pathlib import Path

source = Path("quantization_analysis.py").read_text()
exec(source.split("# BF16 reference")[0])

# Load the validation data
validation = np.load("data/validation.npy")

rules = [
    qwix.QuantizationRule(
        module_path=pattern,
        weight_qtype="int8",
        act_qtype="int8",
        act_static_scale=True,
        act_batch_axes=(0, 1)
    )
]

ptq_model = qwix.quantize_model(
    dense_model, qwix.PtqProvider(rules)
)

template = jax.eval_shape(
    lambda: ptq_model.init(
        jax.random.key(42),
        *inputs(sample),
        deterministic=True,
        return_dict=False
    )
)["params"]

qparams = qwix.quantize_params(
    dense_params, template, stats
)

@jax.jit
def forward(p, ids):
    return ptq_model.apply(
        {"params": p},
        *inputs(ids),
        deterministic=True,
        return_dict=False
    )[0]

cpu = jax.devices("cpu")[0]
gpu = jax.devices("gpu")[0]

cpu_params = jax.device_put(qparams, cpu)
gpu_params = jax.device_put(qparams, gpu)

# Calculate perplexity on the host
def perplexity(logits, ids):
    total = 0.0
    count = 0

    logits = logits[:, :-1, :].reshape(
        -1, logits.shape[-1]
    )

    labels = ids[:, 1:].reshape(-1)

    for i in range(0, len(labels), 64):
        x = logits[i:i+64].astype(np.float32)
        y = labels[i:i+64]

        maximum = np.max(x, axis=-1)
        logsum = maximum + np.log(
            np.sum(
                np.exp(x - maximum[:, None]),
                axis=-1
            )
        )

        total += np.sum(
            logsum - x[np.arange(len(y)), y],
            dtype=np.float64
        )

        count += len(y)

    return float(np.exp(total / count))

results = {}

for label, ids in [
    ("calibration_batch", calibration[:4]),
    ("validation_batch", validation[:4])
]:

    print("\nChecking:", label, flush=True)

    with jax.default_device(gpu):
        gpu_logits = forward(
            gpu_params, jax.device_put(ids, gpu)
        ).block_until_ready()

    with jax.default_device(cpu):
        cpu_logits = forward(
            cpu_params, jax.device_put(ids, cpu)
        ).block_until_ready()

    a = np.asarray(gpu_logits, dtype=np.float32)
    b = np.asarray(cpu_logits, dtype=np.float32)

    error = np.abs(a - b)

    result = {
        "gpu_perplexity": perplexity(a, ids),
        "cpu_perplexity": perplexity(b, ids),
        "logit_mae": float(np.mean(error)),
        "logit_max_error": float(np.max(error)),
        "gpu_finite": bool(np.isfinite(a).all()),
        "cpu_finite": bool(np.isfinite(b).all())
    }

    results[label] = result
    print(json.dumps(result, indent=4))

Path("results/int8_correctness.json").write_text(
    json.dumps(results, indent=4)
)
