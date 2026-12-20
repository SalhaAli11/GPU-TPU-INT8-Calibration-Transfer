
import json
import hashlib
import numpy as np
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi, snapshot_download

MODEL = "openai-community/gpt2"
CALIBRATION = "HuggingFaceFW/fineweb-edu"
EVALUATION = "Salesforce/wikitext"

SEQ_LEN = 256
N_CAL = 128
BATCH_SIZE = 4
SEED = 42

Path("data").mkdir(exist_ok=True)

# Record exact model and dataset revisions
api = HfApi()

model_rev = api.model_info(MODEL).sha
cal_rev = api.dataset_info(CALIBRATION).sha
eval_rev = api.dataset_info(EVALUATION).sha

# Download pretrained Flax checkpoint
snapshot_download(
    MODEL,
    revision=model_rev,
    local_dir="model",
    allow_patterns=[
        "flax_model.msgpack",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt"
    ]
)

tokenizer = AutoTokenizer.from_pretrained("model")

# FineWeb-Edu calibration subset
print("Preparing calibration data...")

fineweb = load_dataset(
    CALIBRATION,
    name="sample-10BT",
    split="train",
    revision=cal_rev,
    streaming=True
)

fineweb = fineweb.shuffle(
    seed=SEED, buffer_size=1000
)

tokens = []

for row in fineweb:
    tokens.extend(tokenizer.encode(
        row["text"],
        add_special_tokens=False
    ))
    tokens.append(tokenizer.eos_token_id)

    if len(tokens) >= N_CAL * SEQ_LEN:
        break

cal = np.array(
    tokens[:N_CAL * SEQ_LEN],
    dtype=np.int32
).reshape(N_CAL, SEQ_LEN)

# Held-out WikiText-103 test data
print("Preparing evaluation data...")

wiki = load_dataset(
    EVALUATION,
    "wikitext-103-raw-v1",
    split="test",
    revision=eval_rev
)

text = "\n".join(wiki["text"])

tokens = tokenizer.encode(
    text,
    add_special_tokens=False
)

n = len(tokens) // (SEQ_LEN * BATCH_SIZE)
n = n * BATCH_SIZE * SEQ_LEN

evaluation = np.array(
    tokens[:n], dtype=np.int32
).reshape(-1, SEQ_LEN)

np.save("data/calibration.npy", cal)
np.save("data/evaluation.npy", evaluation)

metadata = {
    "model": MODEL,
    "model_revision": model_rev,
    "calibration_dataset": CALIBRATION,
    "calibration_revision": cal_rev,
    "evaluation_dataset": EVALUATION,
    "evaluation_revision": eval_rev,
    "evaluation_split": "test",
    "sequence_length": SEQ_LEN,
    "batch_size": BATCH_SIZE,
    "seed": SEED,
    "calibration_shape": list(cal.shape),
    "evaluation_shape": list(evaluation.shape),
    "calibration_sha256": hashlib.sha256(
        cal.tobytes()
    ).hexdigest(),
    "evaluation_sha256": hashlib.sha256(
        evaluation.tobytes()
    ).hexdigest()
}

Path("data/metadata.json").write_text(
    json.dumps(metadata, indent=4)
)

print("Calibration shape:", cal.shape)
print("Evaluation shape:", evaluation.shape)
print("Calibration tokens:", cal.size)
print("Evaluation tokens:", evaluation.size)
print("Data and model saved.")
