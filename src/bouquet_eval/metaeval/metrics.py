# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Metric registry for meta-evaluation scoring.

Each metric maps to a :class:`MetricSpec`. ``score_fn`` takes
``(translations, references)`` and returns ``{column: scores}``; when
``needs_ref`` is False, references may contain ``None``. Adding a new metric
means adding one entry here (plus its implementation module): its scores land
in their own per-direction files, and :func:`metaevaluate` picks them up by
metric name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple


class MetricSpec(NamedTuple):
    columns: tuple[str, ...]
    score_fn: Callable[[list[str], list[str | None]], dict[str, list[float]]]
    needs_ref: bool


def _score_chrfpp(
    translations: list[str], references: list[str]
) -> dict[str, list[float]]:
    from bouquet_eval.metrics.chrf import score_chrfpp

    return {"chrfpp": score_chrfpp(translations, references)}


METRICS: dict[str, MetricSpec] = {
    "chrfpp": MetricSpec(columns=("chrfpp",), score_fn=_score_chrfpp, needs_ref=True),
}


def get_metric(metric: str) -> MetricSpec:
    if metric not in METRICS:
        raise SystemExit(f"Unknown meta-eval metric: {metric!r}; valid={sorted(METRICS)}.")
    return METRICS[metric]


def score_metric_rows(
    metric: str,
    translations: list[str],
    references: list[str | None],
) -> dict[str, list[float]]:
    """Score rows with ``metric``; returns ``{column: per-row scores}``."""
    return get_metric(metric).score_fn(translations, references)


def metric_columns(metric: str) -> tuple[str, ...]:
    """Output column(s) a metric writes."""
    return get_metric(metric).columns
