import json
from pathlib import Path
from huggingface_hub import snapshot_download

metadata = json.loads(
    Path("data/metadata.json").read_text()
)

snapshot_download(
    metadata["model"],
    revision=metadata["model_revision"],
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

print("Recorded model revision downloaded.")
