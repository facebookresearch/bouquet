# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shared utilities for bouquet-eval internals."""

from __future__ import annotations


def create_token_budget_batches(
    prompts: list[str],
    tokenizer,
    max_batch_tokens: int,
    max_length: int,
) -> list[list[tuple[int, str, int]]]:
    """Pack prompts into batches respecting ``num_samples * max_len <= budget``.

    Sorts prompts by tokenized length and packs them greedily so that
    ``len(batch) * max(lengths_in_batch) <= max_batch_tokens``. Each returned
    entry is ``(original_index, prompt, length)`` so callers can scatter
    results back to the input order.
    """
    indexed: list[tuple[int, str, int]] = []
    for i, p in enumerate(prompts):
        toks = tokenizer.encode(p, add_special_tokens=True, truncation=False)
        indexed.append((i, p, min(len(toks), max_length)))
    indexed.sort(key=lambda x: x[2])

    batches: list[list[tuple[int, str, int]]] = []
    cur: list[tuple[int, str, int]] = []
    cur_max = 0
    for idx, prompt, length in indexed:
        new_max = max(cur_max, length)
        if cur and (len(cur) + 1) * new_max > max_batch_tokens:
            batches.append(cur)
            cur = []
            new_max = length
        cur.append((idx, prompt, length))
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches
