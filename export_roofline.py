import csv
import json
from pathlib import Path

rows = []

for backend in ["gpu", "tpu"]:

    path = Path(
        f"results/roofline/{backend}_roofline.json"
    )

    data = json.loads(path.read_text())

    groups = [
        ("Bandwidth", [data["bandwidth"]]),
        ("Compute reference", data["compute_reference"]),
        ("Projection", data["projections"])
    ]

    for benchmark, records in groups:

        for record in records:

            for i, latency in enumerate(
                record["samples_s"], 1
            ):

                rows.append({
                    "backend": backend,
                    "benchmark": benchmark,
                    "precision": record.get("precision", "FP32"),
                    "projection": record.get("projection", ""),
                    "matrix_size": record.get("matrix_size", ""),
                    "M": record.get("M", ""),
                    "K": record.get("K", ""),
                    "N": record.get("N", ""),
                    "repetition": i,
                    "latency_s": latency
                })

Path("tables").mkdir(exist_ok=True)

with open("tables/roofline_raw.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

assert len(rows) == 260

print(f"Exported {len(rows)} Roofline observations.")
