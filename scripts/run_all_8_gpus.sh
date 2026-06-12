#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Run bouquet-eval on all directions across an 8-GPU node.
# Use a full data parallel mode (one model per GPU)
#
# Usage:
#   scripts/run_all_8_gpus.sh <model-name> <output-dir>
#
# Example:
#   scripts/run_all_8_gpus.sh meta-llama/Llama-3.1-8B-Instruct runs/llama-3.1-8b-full

set -euo pipefail

MODEL="$1"
OUT="$2"

mkdir -p "$OUT"

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i bouquet-eval run \
    --backend vllm --model "$MODEL" \
    --all --shard $i/8 \
    --output-dir "$OUT" \
    2>&1 | sed -u "s/^/[shard $i] /" | tee "$OUT/shard_$i.log" &
done
wait

bouquet-eval aggregate --output-dir "$OUT"
