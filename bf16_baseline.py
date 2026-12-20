
import time
import json
import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from transformers import FlaxGPT2LMHeadModel

BATCH_SIZE = 4

Path("results").mkdir(exist_ok=True)

print("Device:", jax.devices()[0])

# Load pretrained GPT-2
model = FlaxGPT2LMHeadModel.from_pretrained(
    "model",
    dtype=jnp.bfloat16

)

params = model.to_bf16(model.params)
params = jax.device_put(params)

evaluation = np.load("data/evaluation.npy")

print("Parameters:", sum(
    p.size for p in jax.tree.leaves(params)
))
print("Evaluation shape:", evaluation.shape)

@jax.jit
def forward(params, input_ids):
    return model(
        input_ids,
        params=params,
        train=False
    ).logits

@jax.jit
def calculate_loss(logits, input_ids):
    logits = logits[:, :-1, :].astype(jnp.float32)
    labels = input_ids[:, 1:]

    log_probs = jax.nn.log_softmax(
        logits, axis=-1
    )

    selected = jnp.take_along_axis(
        log_probs,
        labels[..., None],
        axis=-1
    )

    return -jnp.sum(selected)

# Compile before timing
batch = jax.device_put(
    evaluation[:BATCH_SIZE]
)

start = time.perf_counter()

compiled = forward.lower(
    params, batch
).compile()

compile_time = time.perf_counter() - start

# Save compiled operation information
backend = jax.default_backend()

Path(
    f"results/{backend}_bf16_stablehlo.txt"
).write_text(
    forward.lower(params, batch).as_text()
)

# Warm-up
for _ in range(3):
    compiled(params, batch).block_until_ready()

total_loss = 0.0
total_tokens = 0
latencies = []

# Evaluate WikiText-103
for i in range(0, len(evaluation), BATCH_SIZE):

    batch = jax.device_put(
        evaluation[i:i + BATCH_SIZE]
    )
    batch.block_until_ready()

    start = time.perf_counter()

    logits = compiled(
        params, batch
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

    if i % 40 == 0:
        print("Evaluated sequences:", i + BATCH_SIZE)

ppl = float(np.exp(total_loss / total_tokens))

results = {
    "backend": backend,
    "device": str(jax.devices()[0]),
    "precision": "BF16",
    "perplexity": ppl,
    "evaluated_tokens": total_tokens,
    "compile_time_s": compile_time,
    "mean_latency_ms": float(np.mean(latencies)),
    "median_latency_ms": float(np.median(latencies)),
    "p95_latency_ms": float(np.percentile(latencies, 95))
}

Path(
    f"results/{backend}_bf16.json"
).write_text(
    json.dumps(results, indent=4)
)

print(json.dumps(results, indent=4))
