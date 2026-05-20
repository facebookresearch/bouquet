#!/usr/bin/env bash
# Run bouquet-eval on a large model (e.g. 70B) on an 8-GPU node.
#
# Strategy:
#   1. Translate with a single vLLM instance using tensor-parallel=8
#      (all 8 GPUs cooperate on one model replica).
#   2. Score in a data-parallel way: 8 independent processes, one GPU each,
#      each handling a 1/8 shard of the outputs.
#   3. Aggregate the per-shard score files.
#
# Usage:
#   scripts/run_large_model_tp8_score_dp8.sh <model-name> <output-dir>
#
# Example:
#   scripts/run_large_model_tp8_score_dp8.sh \
#     meta-llama/Llama-3.3-70B-Instruct runs/Llama-3.3-70B-Instruct-full

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <model-name> <output-dir>" >&2
  exit 1
fi

MODEL="$1"
OUT="$2"

mkdir -p "$OUT"

# ---- Step 1: translate (TP=8, single replica spanning all GPUs) ----
bouquet-eval translate --all \
  --backend vllm \
  --model "$MODEL" --tensor-parallel-size 8 \
  --output-dir "$OUT" \
  2>&1 | tee "$OUT/translate.log"

# ---- Step 2: score (DP=8, one shard per GPU) ----
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i bouquet-eval score --all \
    --shard "$i/8" \
    --output-dir "$OUT" \
    > "$OUT/shard_$i.log" 2>&1 &
done
wait

# ---- Step 3: aggregate ----
bouquet-eval aggregate --output-dir "$OUT"
