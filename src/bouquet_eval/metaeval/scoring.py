# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Programmatic metric scoring over met-bouquet — mirror of :mod:`runner`.

Scores one metric over the given directions and writes **one parquet file per
(direction, metric)**, keeping the metric outputs separate so new metrics can
be added (and resumed) independently::

    from bouquet_eval.metaeval import run_metric_scoring

    run_metric_scoring(metric="chrfpp", directions=[("eng_Latn", "deu_Latn")],
                       output_dir="meta_runs/chrfpp/")
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)


def scored_path(output_dir: str | Path, src: str, tgt: str, metric: str) -> Path:
    return Path(output_dir) / f"{src}-{tgt}.{metric}.parquet"


def run_metric_scoring(
    metric: str,
    directions: Iterable[tuple[str, str]],
    output_dir: str | Path,
    limit: int | None = None,
    progress: bool = True,
    with_ref_only: bool = True,
    metric_kwargs: dict | None = None,
) -> list[tuple[str, str]]:
    """Score ``metric`` on met-bouquet directions; write per-direction files.

    Each direction lands in ``<src>-<tgt>.<metric>.parquet`` (atomic write,
    resumable: complete files are skipped). ``with_ref_only`` skips directions
    lacking human references — the OMT paper drops them so reference-based
    and reference-free metrics stay comparable. Reference-based metrics always
    skip such directions. Returns the directions actually scored in this call.

    ``metric`` is a registered name or a ``pkg.module:factory`` plug-in (called
    with ``metric_kwargs``); a plug-in's files are named after its column, and
    a ``<name>.metric.json`` card is written for :func:`metaevaluate`.
    """
    from tqdm.auto import tqdm

    from bouquet_eval.io import atomic_write_parquet, parquet_has_columns
    from bouquet_eval.metaeval import data as meta_data
    from bouquet_eval.metaeval.metrics import resolve_metric, write_card

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name, spec = resolve_metric(metric, metric_kwargs)
    if name != metric:
        write_card(out, name, metric, metric_kwargs, spec)
    metric = name
    required = set(spec.columns)
    require_ref = with_ref_only or spec.needs_ref

    todo: list[tuple[str, str]] = []
    for src, tgt in directions:
        if parquet_has_columns(scored_path(out, src, tgt, metric), required):
            logger.info("[skip] %s-%s.%s (already scored)", src, tgt, metric)
        else:
            todo.append((src, tgt))
    if not todo:
        logger.info("All direction(s) already scored with %s.", metric)
        return []

    import pandas as pd

    iterator = tqdm(todo, desc=f"meta-score {metric}") if progress else todo
    scored: list[tuple[str, str]] = []
    for src, tgt in iterator:
        rows = meta_data.load_meta_rows(src, tgt, limit=limit)
        if not rows:
            logger.warning("[empty] %s-%s -- no rows in met-bouquet", src, tgt)
            continue
        if require_ref and not all(r.has_ref and r.ref_text for r in rows):
            logger.info("[skip] %s-%s (no human reference)", src, tgt)
            continue
        df = pd.DataFrame([r.__dict__ for r in rows])
        df["direction"] = f"{src}-{tgt}"
        scores = spec.score_fn(
            df["src_text"].tolist(),
            df["mt_text"].tolist(),
            df["ref_text"].tolist(),
        )
        for col, vals in scores.items():
            df[col] = vals
        atomic_write_parquet(df, scored_path(out, src, tgt, metric))
        scored.append((src, tgt))
        logger.info("[scored] %s-%s.%s (%d rows)", src, tgt, metric, len(df))
    return scored
