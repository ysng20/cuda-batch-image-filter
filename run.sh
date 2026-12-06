#!/usr/bin/env bash
# Builds the project, prepares the data, runs the GPU filters on both
# datasets and creates PNG previews of the results.
set -euo pipefail
cd "$(dirname "$0")"

make build
python3 scripts/get_data.py --num-small 500 --num-large 8 --large-size 1024

# 500 small images: blur + Sobel pipeline, every result checked on the CPU.
./bin/batch_filter --input data/input_small --output data/output_small \
    --filter edges --block 16 --verify --log logs/run_small_edges.txt

# 8 large images: blur + Sobel with a threshold, 32x32 thread blocks.
./bin/batch_filter --input data/input_large --output data/output_large \
    --filter edges --threshold 60 --block 32 --verify \
    --log logs/run_large_edges.txt

python3 scripts/make_preview.py
echo "All done. Logs are in logs/, previews are in docs/."
