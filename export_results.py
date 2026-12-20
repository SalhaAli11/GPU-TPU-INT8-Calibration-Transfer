import csv
import json
from pathlib import Path

results = Path("results")
out = Path("tables")
out.mkdir(exist_ok=True)

def load(name):
    return json.loads((results / name).read_text())

def save(name, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

calibration = []
inference = []
extended = []
raw = []

methods = [
    ("Local", 48),
    ("Transfer", 0),
    ("Repair 4", 4),
    ("Repair 12", 12),
    ("Repair 24", 24)
]

# Extract the main GPU and TPU results
for target, source in [
    ("gpu", "tpu"),
    ("tpu", "gpu")
]:

    for method, k in methods:

        if k == 48:
            stem = f"{target}_int8_local"
        else:
            stem = f"{target}_int8_from_{source}"

        if k not in (0, 48):
            stem += f"_repair{k}"

        d = load(stem + ".json")

        assert not d.get("same_device_check", False)

        timing = {
            key: d.get(key, 0.0)
            for key in [
                "transfer_load_s",
                "repair_ranking_s",
                "calibration_init_s",
                "calibration_compile_s",
                "calibration_time_s",
                "quantization_time_s"
            ]
        }

        total = d.get(
            "total_preparation_s",
            sum(timing.values())
        )

        # Calibration cost and prediction quality
        calibration.append(dict(
            target=target,
            method=method,
            source=d["calibration_source"],
            target_projections=d.get(
                "target_calibrated_projections", k
            ),
            target_batches=d["calibration_batches"],
            **timing,
            total_preparation_s=total,
            perplexity=d["int8"]["perplexity"]
        ))

        # BF16 and INT8 inference measurements
        for key, precision in [
            ("bf16_reference", "BF16"),
            ("int8", "INT8")
        ]:

            m = d[key]
            memory = m["compiler_memory_estimate"]

            compiler_total = (
                memory["argument_size_in_bytes"]
                + memory["output_size_in_bytes"]
                + memory["temp_size_in_bytes"]
                - memory["alias_size_in_bytes"]
            )

            inference.append(dict(
                target=target,
                method=method,
                precision=precision,
                perplexity=m["perplexity"],
                evaluated_tokens=m["evaluated_tokens"],
                compile_time_s=m["compile_time_s"],
                mean_ms=m["mean_latency_ms"],
                median_ms=m["median_latency_ms"],
                p95_ms=m["p95_latency_ms"],
                parameter_bytes=m["parameter_bytes"],
                **memory,
                compiler_total_bytes=compiler_total
            ))

            # Raw forward-pass measurements
            samples = load(
                f"{target}_{m['precision']}_latencies.json"
            )

            assert len(samples) == 277

            for i, value in enumerate(samples, 1):

                raw.append(dict(
                    target=target,
                    method=method,
                    precision=precision,
                    benchmark="forward",
                    repetition="",
                    batch=i,
                    latency_ms=value
                ))

    # Transfer-inclusive performance measurements
    d = load(f"{target}_extended_performance.json")

    for precision in ["bf16", "int8"]:

        m = d[precision]

        extended.append(dict(
            target=target,
            method="Transfer",
            precision=precision.upper(),
            batches=m["batches"],
            mean_ms=m["mean_e2e_ms"],
            median_ms=m["median_e2e_ms"],
            p95_ms=m["p95_e2e_ms"],
            process_peak_bytes=m["memory_after"].get(
                "peak_bytes_in_use"
            )
        ))

        assert len(m["raw_latencies_ms"]) == 60

        for i, value in enumerate(m["raw_latencies_ms"]):

            raw.append(dict(
                target=target,
                method="Transfer",
                precision=precision.upper(),
                benchmark="transfer_inclusive",
                repetition=i // 20 + 1,
                batch=i % 20 + 1,
                latency_ms=value
            ))

# Export CSV files
save("calibration_summary.csv", calibration)
save("inference_summary.csv", inference)
save("extended_performance.csv", extended)
save("raw_latency.csv", raw)

# Display the main results
print("Target  Method      Preparation (s)  Perplexity")

for r in calibration:
    print(
        f"{r['target']:6}  "
        f"{r['method']:10}  "
        f"{r['total_preparation_s']:15.3f}  "
        f"{r['perplexity']:10.4f}"
    )

print()
print(f"Exported {len(raw)} raw latency observations.")
print("All tables saved successfully.")
