# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Loading met-bouquet (human-judged translations) from the HuggingFace Hub.

Uses the ``met_bouquet_xstsrp`` config of ``facebook/bouquet`` (XSTS+R+P
rounds 1+2). Each row carries the machine translation, the human consensus
score, and (when available) a human reference — the three inputs every
meta-evaluation needs.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

DATASET_NAME = "facebook/bouquet"
META_CONFIG = "met_bouquet_xstsrp"
META_CONFIG_R1 = "met_bouquet_xstsrp_r1"
META_CONFIG_R2 = "met_bouquet_xstsrp_r2"
DEFAULT_SPLIT = "test"
HUMAN_SCORE_COL = "consensus_score"


@dataclass
class MetaRow:
    src_lang: str
    tgt_lang: str
    src_text: str
    mt_text: str
    ref_text: str | None
    has_ref: bool
    consensus_score: float
    uniq_id: str
    system: str


@lru_cache(maxsize=4)
def _load_full(config: str = META_CONFIG, split: str = DEFAULT_SPLIT):
    """Download and cache the full met-bouquet split as a HF Dataset."""
    from datasets import load_dataset  # heavy import, lazy

    return load_dataset(DATASET_NAME, config, split=split)


@lru_cache(maxsize=4)
def _direction_index(
    config: str = META_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> dict[tuple[str, str], list[int]]:
    """Build, once, a (src_lang, tgt_lang) -> [row indices] map."""
    ds = _load_full(config=config, split=split)
    src = ds["src_lang"]
    tgt = ds["tgt_lang"]
    idx: dict[tuple[str, str], list[int]] = {}
    for i, (s, t) in enumerate(zip(src, tgt, strict=True)):
        idx.setdefault((s, t), []).append(i)
    return idx


def list_meta_directions(
    config: str = META_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> list[tuple[str, str]]:
    """Return the sorted list of (src_lang, tgt_lang) in met-bouquet."""
    return sorted(_direction_index(config=config, split=split).keys())


def load_meta_rows(
    src_lang: str,
    tgt_lang: str,
    limit: int | None = None,
    config: str = META_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> list[MetaRow]:
    """Return the judged translations for a single direction."""
    ds = _load_full(config=config, split=split)
    idx = _direction_index(config=config, split=split)
    indices = idx.get((src_lang, tgt_lang), [])
    if limit is not None:
        indices = indices[:limit]
    if not indices:
        return []
    return [
        MetaRow(
            src_lang=r["src_lang"],
            tgt_lang=r["tgt_lang"],
            src_text=r["src_text"],
            mt_text=r["mt_text"],
            ref_text=r["ref_text"],
            has_ref=bool(r["has_ref"]),
            consensus_score=float(r[HUMAN_SCORE_COL]),
            uniq_id=r["uniq_id"],
            system=r["system"],
        )
        for r in ds.select(indices)
    ]


def select_meta_directions(
    src_filter: list[str] | None = None,
    tgt_filter: list[str] | None = None,
    explicit: list[tuple[str, str]] | None = None,
    config: str = META_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> Iterator[tuple[str, str]]:
    """Yield met-bouquet directions matching the filters (mirror of
    :func:`bouquet_eval.data.select_directions`)."""
    available = set(list_meta_directions(config=config, split=split))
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
