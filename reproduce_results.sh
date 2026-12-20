#!/usr/bin/env bash

set -e
cd "$(dirname "$0")"

python export_results.py
python export_roofline.py

python plot_preparation_time.py
python plot_perplexity.py
python plot_inference_latency.py
python plot_layer_sensitivity.py
python plot_roofline.py

echo "All tables and figures reproduced successfully."
