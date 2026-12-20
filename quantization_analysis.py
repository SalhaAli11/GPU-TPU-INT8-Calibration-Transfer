import gc

# Reuse the model and verified weight layout
source = Path("int8_calibration.py") if False else None

from pathlib import Path

source = Path("int8_calibration.py").read_text()

setup = source.split(
    "# Quantize attention and MLP projection layers"
)[0]

exec(setup)

# Load the existing GPU calibration statistics
stats = serialization.msgpack_restore(
    Path("results/gpu_gpt2_calibration.msgpack").read_bytes()
)

stats = jax.device_put(stats)

pattern = (
    r"transformer/h/\d+/(attn|mlp)/(c_attn|c_proj|c_fc)"
)

# Use calibration data for diagnostic comparisons
diagnostic_data = calibration

@jax.jit
def loss(logits, ids):
    logits = logits[:, :-1, :].astype(jnp.float32)
    labels = ids[:, 1:]

    log_probs = jax.nn.log_softmax(logits, axis=-1)

    return -jnp.sum(jnp.take_along_axis(
        log_probs, labels[..., None], axis=-1
    ))

def evaluate(forward, p, label):
    total_loss = 0.0
    total_tokens = 0

    print("\nEvaluating:", label, flush=True)

    for i in range(0, len(diagnostic_data), BATCH_SIZE):

        batch = jax.device_put(
            diagnostic_data[i:i + BATCH_SIZE]
        )

        logits = forward(p, batch)

        total_loss += float(loss(logits, batch))
        total_tokens += batch.shape[0] * (batch.shape[1] - 1)

    ppl = float(np.exp(total_loss / total_tokens))

    print("Perplexity:", ppl, flush=True)

    return ppl

results = {}

# BF16 reference
results["bf16"] = evaluate(
    dense_forward, dense_params, "BF16"
)

# Quantization configurations
configs = {
    "weight_only": {
        "weight_qtype": "int8"
    },
    "dynamic_int8": {
        "weight_qtype": "int8",
        "act_qtype": "int8",
        "act_batch_axes": (0, 1)
    },
    "static_int8": {
        "weight_qtype": "int8",
        "act_qtype": "int8",
        "act_static_scale": True,
        "act_batch_axes": (0, 1)
    }
}

for label, settings in configs.items():

    rules = [
        qwix.QuantizationRule(
            module_path=pattern,
            **settings
        )
    ]

    quantized_model = qwix.quantize_model(
        dense_model, qwix.PtqProvider(rules)
    )

    template = jax.eval_shape(
        lambda: quantized_model.init(
            jax.random.key(42),
            *inputs(sample),
            deterministic=True,
            return_dict=False
        )
    )["params"]

    if label == "static_int8":
        qparams = qwix.quantize_params(
            dense_params, template, stats
        )
    else:
        qparams = qwix.quantize_params(
            dense_params, template
        )

    @jax.jit
    def forward(p, ids):
        return quantized_model.apply(
            {"params": p},
            *inputs(ids),
            deterministic=True,
            return_dict=False
        )[0]

    results[label] = evaluate(
        forward, qparams, label
    )

    del qparams, forward, template, quantized_model
    jax.clear_caches()
    gc.collect()

output = {
    "backend": backend,
    "dataset": "FineWeb-Edu calibration subset",
    "sequences": len(diagnostic_data),
    "perplexity": results
}

Path("results/gpu_quantization_analysis.json").write_text(
    json.dumps(output, indent=4)
)

print("\nFinal diagnostic results:")
print(json.dumps(output, indent=4))
