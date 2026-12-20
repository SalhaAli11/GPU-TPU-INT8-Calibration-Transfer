from pathlib import Path

# Reuse the model setup and evaluation function
source = Path("quantization_analysis.py").read_text()
exec(source.split("# BF16 reference")[0])

from datasets import load_dataset
from transformers import AutoTokenizer

# Prepare separate validation data
tokenizer = AutoTokenizer.from_pretrained("model")

wiki = load_dataset(
    metadata["evaluation_dataset"],
    "wikitext-103-raw-v1",
    split="validation",
    revision=metadata["evaluation_revision"]
)

tokens = tokenizer.encode(
    "\n".join(wiki["text"]),
    add_special_tokens=False
)

diagnostic_data = np.array(
    tokens[:64 * 256],
    dtype=np.int32
).reshape(64, 256)

np.save("data/validation.npy", diagnostic_data)

# BF16 validation reference
baseline = evaluate(
    dense_forward, dense_params, "BF16 validation"
)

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

@jax.jit
def forward(p, ids):
    return ptq_model.apply(
        {"params": p},
        *inputs(ids),
        deterministic=True,
        return_dict=False
    )[0]

raw_stats = flatten_dict(stats)

assert sum(
    path[-1] == "sum_of_absmax"
    for path in raw_stats
) == 48

results = []

# Evaluate different static activation ranges
for multiplier in [1.0, 1.5, 2.0, 3.0, 4.0, 8.0]:

    adjusted = {
        path: (
            value * multiplier
            if path[-1] == "sum_of_absmax"
            else value
        )
        for path, value in raw_stats.items()
    }

    adjusted_stats = unflatten_dict(adjusted)

    qparams = qwix.quantize_params(
        dense_params, template, adjusted_stats
    )

    ppl = evaluate(
        forward,
        qparams,
        f"Static INT8 multiplier {multiplier}"
    )

    results.append({
        "multiplier": multiplier,
        "perplexity": ppl,
        "increase_percent":
            (ppl / baseline - 1) * 100
    })

    del qparams

best = min(results, key=lambda x: x["perplexity"])

output = {
    "dataset": "WikiText-103 validation",
    "sequences": 64,
    "bf16_perplexity": baseline,
    "results": results,
    "best_configuration": best
}

Path("results/gpu_static_range_analysis.json").write_text(
    json.dumps(output, indent=4)
)

print("\nFinal results:")
print(json.dumps(output, indent=4))
