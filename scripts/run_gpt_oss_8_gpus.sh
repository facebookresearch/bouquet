#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Run bouquet-eval on all directions for an OpenAI GPT-OSS model across an 8-GPU node.
# Uses the Harmony-aware translator so prompts are rendered through OpenAI Harmony
# and only the `final` channel is scored.
#
# Usage:
#   scripts/run_gpt_oss_8_gpus.sh <model-name> <output-dir> [reasoning-level]
#
# Example:
#   scripts/run_gpt_oss_8_gpus.sh openai/gpt-oss-120b runs/gpt-oss-120b-harmony low

set -euo pipefail

MODEL="$1"
OUT="$2"
REASONING="${3:-low}"

mkdir -p "$OUT"

TRANSLATOR_KWARGS=$(printf '{"model":"%s","reasoning_level":"%s","max_tokens":2048}' \
  "$MODEL" "$REASONING")

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i bouquet-eval run \
    --translator bouquet_eval.translators.vllm_harmony:HarmonyVllmTranslator \
    --translator-kwargs "$TRANSLATOR_KWARGS" \
    --all --shard $i/8 \
    --output-dir "$OUT" \
    2>&1 | sed -u "s/^/[shard $i] /" | tee "$OUT/shard_$i.log" &
done
wait

bouquet-eval aggregate --output-dir "$OUT"
