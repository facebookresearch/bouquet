#!/usr/bin/env bash
# Run bouquet-eval on all directions across an 8-GPU node.
# Use a full data parallel mode (one model per GPU)
#
# Usage:
#   scripts/run_all_8_gpus.sh <model-name> <output-dir>
#
# Example:
#   scripts/run_all_8_gpus.sh meta-llama/Llama-3.1-8B-Instruct runs/llama-3.1-8b-full

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <model-name> <output-dir>" >&2
  exit 1
fi

MODEL="$1"
OUT="$2"

mkdir -p "$OUT"

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i bouquet-eval run \
    --backend vllm --model "$MODEL" \
    --all --shard $i/8 \
    --output-dir "$OUT" \
    > "$OUT/shard_$i.log" 2>&1 &
done
wait

bouquet-eval aggregate --output-dir "$OUT"
