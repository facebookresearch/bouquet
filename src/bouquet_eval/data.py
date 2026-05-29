# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Loading the BOUQuET benchmark from the HuggingFace Hub.

The dataset (`facebook/bouquet`, config `benchmark_sentence_level`) provides
854 parallel sentences for each of ~1062 language directions. Each row carries
the source/target text plus `src_lang` / `tgt_lang` codes (e.g. ``eng_Latn``).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

DATASET_NAME = "facebook/bouquet"
DEFAULT_CONFIG = "benchmark_sentence_level"
DEFAULT_SPLIT = "test"


@dataclass(frozen=True)
class Pair:
    src_text: str
    tgt_text: str


@lru_cache(maxsize=2)
def _load_full(config: str = DEFAULT_CONFIG, split: str = DEFAULT_SPLIT):
    """Download and cache the full BOUQuET split as a HF Dataset."""
    from datasets import load_dataset  # heavy import, lazy

    return load_dataset(DATASET_NAME, config, split=split)


@lru_cache(maxsize=2)
def _direction_index(
    config: str = DEFAULT_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> dict[tuple[str, str], list[int]]:
    """Build, once, a (src_lang, tgt_lang) -> [row indices] map.

    A single linear pass over the dataset replaces the per-direction
    ``ds.filter`` scan, dropping the cost of a full sweep from
    O(num_directions * num_rows) to O(num_rows).
    """
    ds = _load_full(config=config, split=split)
    src = ds["src_lang"]
    tgt = ds["tgt_lang"]
    idx: dict[tuple[str, str], list[int]] = {}
    for i, (s, t) in enumerate(zip(src, tgt, strict=True)):
        idx.setdefault((s, t), []).append(i)
    return idx


def list_directions(
    config: str = DEFAULT_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> list[tuple[str, str]]:
    """Return the sorted list of (src_lang, tgt_lang) directions in the dataset."""
    return sorted(_direction_index(config=config, split=split).keys())


def load_direction(
    src_lang: str,
    tgt_lang: str,
    limit: int | None = None,
    config: str = DEFAULT_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> list[Pair]:
    """Return the parallel sentences for a single direction.

    Uses the precomputed direction index (built once on first use) and
    ``ds.select(indices)`` to avoid rescanning the full dataset per call.
    Returns up to ``limit`` rows (or all of them when ``limit is None``).
    """
    ds = _load_full(config=config, split=split)
    idx = _direction_index(config=config, split=split)
    indices = idx.get((src_lang, tgt_lang), [])
    if limit is not None:
        indices = indices[:limit]
    if not indices:
        return []
    sub = ds.select(indices)
    return [
        Pair(src_text=s, tgt_text=t) for s, t in zip(sub["src_text"], sub["tgt_text"], strict=True)
    ]


def select_directions(
    src_filter: list[str] | None = None,
    tgt_filter: list[str] | None = None,
    explicit: list[tuple[str, str]] | None = None,
    config: str = DEFAULT_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> Iterator[tuple[str, str]]:
    """Yield directions matching the filters.

    - ``explicit``: if given, just yield those after intersecting with the dataset.
    - Otherwise: yield directions where src is in ``src_filter`` (any if None)
      and tgt is in ``tgt_filter`` (any if None).
    """
    available = set(list_directions(config=config, split=split))
    if explicit is not None:
        for d in explicit:
            if d in available:
                yield d
        return
    src_set = set(src_filter) if src_filter else None
    tgt_set = set(tgt_filter) if tgt_filter else None
    for s, t in sorted(available):
        if src_set is not None and s not in src_set:
            continue
        if tgt_set is not None and t not in tgt_set:
            continue
        yield (s, t)
