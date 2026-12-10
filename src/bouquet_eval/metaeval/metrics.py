# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Metric registry for meta-evaluation scoring.

Each metric maps to a :class:`MetricSpec`. ``score_fn`` takes
``(sources, translations, references)`` and returns ``{column: scores}``;
when ``needs_ref`` is False, references may contain ``None``. Error-style
metrics (e.g. MetricX) set ``higher_is_better=False`` so :func:`metaevaluate`
correlates their negated scores. Adding a new metric means adding one entry
here (plus its implementation module): its scores land in their own
per-direction files, and :func:`metaevaluate` picks them up by metric name.

Metrics can also be plugged in without registering them: pass
``--metric pkg.module:factory`` (and optionally ``--metric-kwargs``), where
``factory(**kwargs)`` returns a single-column :class:`MetricSpec`. See
:mod:`bouquet_eval.metaeval.plugins.xcomet` for an example.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple


class MetricSpec(NamedTuple):
    columns: tuple[str, ...]
    # (sources, translations, references) -> {column: per-row scores}
    score_fn: Callable[[list[str], list[str], list[str | None]], dict[str, list[float]]]
    needs_ref: bool
    higher_is_better: bool = True


def _score_chrfpp(
    sources: list[str], translations: list[str], references: list[str]
) -> dict[str, list[float]]:
    from bouquet_eval.metrics.chrf import score_chrfpp

    return {"chrfpp": score_chrfpp(translations, references)}


@lru_cache(maxsize=1)
def _metricx_scorer():
    from bouquet_eval.metrics.metricx import MetricXConfig, MetricXScorer

    # bf16 variant, as used for the OMT technical report's meta-evaluation.
    return MetricXScorer(MetricXConfig(model_name="google/metricx-24-hybrid-xl-v2p6-bfloat16"))


def _metricx_fn(column: str, use_src: bool, use_ref: bool):
    def score(
        sources: list[str], translations: list[str], references: list[str | None]
    ) -> dict[str, list[float]]:
        scores = _metricx_scorer().score(
            translations,
            sources=sources if use_src else None,
            references=references if use_ref else None,
            progress_bar=False,  # the external loop (directions) already has a progress bar
        )
        return {column: scores}

    return score


def _metricx_spec(column: str, use_src: bool, use_ref: bool) -> MetricSpec:
    return MetricSpec(
        columns=(column,),
        score_fn=_metricx_fn(column, use_src, use_ref),
        needs_ref=use_ref,
        higher_is_better=False,
    )


METRICS: dict[str, MetricSpec] = {
    "chrfpp": MetricSpec(columns=("chrfpp",), score_fn=_score_chrfpp, needs_ref=True),
    "metricx_src": _metricx_spec("metricx_src", use_src=True, use_ref=False),
    "metricx_ref": _metricx_spec("metricx_ref", use_src=False, use_ref=True),
    "metricx_both": _metricx_spec("metricx_both", use_src=True, use_ref=True),
}


def get_metric(metric: str) -> MetricSpec:
    if metric not in METRICS:
        raise SystemExit(f"Unknown meta-eval metric: {metric!r}; valid={sorted(METRICS)}.")
    return METRICS[metric]


@lru_cache(maxsize=8)
def _load_plugin(spec: str, kwargs_json: str) -> MetricSpec:
    from bouquet_eval.translate import _import_attr

    obj = _import_attr(spec)(**json.loads(kwargs_json))
    if not isinstance(obj, MetricSpec) or len(obj.columns) != 1:
        raise TypeError(f"{spec!r} must return a MetricSpec with exactly one column.")
    return obj


def resolve_metric(metric: str, kwargs: dict | None = None) -> tuple[str, MetricSpec]:
    """Return ``(name, spec)`` for a registered name or a ``pkg.module:factory`` plug-in.

    A plug-in factory is called with ``**kwargs`` (once per distinct kwargs) and
    must return a single-column :class:`MetricSpec`; that column is its name.
    """
    if ":" not in metric:
        if kwargs:
            raise SystemExit("--metric-kwargs only applies to plug-in metrics (pkg.module:factory).")
        return metric, get_metric(metric)
    spec = _load_plugin(metric, json.dumps(kwargs or {}, sort_keys=True))
    return spec.columns[0], spec


def card_path(output_dir: str | Path, name: str) -> Path:
    return Path(output_dir) / f"{name}.metric.json"


def write_card(output_dir: str | Path, name: str, metric: str, kwargs: dict | None, spec: MetricSpec) -> None:
    """Record a plug-in's spec so :func:`metaevaluate` works by name, without importing it."""
    card = {
        "metric": metric,
        "kwargs": kwargs or {},
        "column": spec.columns[0],
        "needs_ref": spec.needs_ref,
        "higher_is_better": spec.higher_is_better,
    }
    path = card_path(output_dir, name)
    if path.exists():
        old = json.loads(path.read_text())
        if (old["metric"], old["kwargs"]) != (card["metric"], card["kwargs"]):
            raise SystemExit(
                f"{path} was written by {old['metric']} with kwargs {old['kwargs']}; "
                "use a fresh --output-dir for a different plug-in configuration."
            )
    # Atomic: under --shard, several processes write (and check) the same card at once.
    from bouquet_eval.io import atomic_write_text

    atomic_write_text(json.dumps(card, indent=2) + "\n", path)


def eval_info(name: str, output_dir: str | Path) -> tuple[str, bool]:
    """``(column, higher_is_better)`` from the registry, else from the metric card."""
    if name in METRICS:
        spec = METRICS[name]
        return spec.columns[0], spec.higher_is_better
    path = card_path(output_dir, name)
    if not path.exists():
        raise SystemExit(
            f"Unknown meta-eval metric {name!r}: not registered and no {path.name} in {output_dir}."
        )
    card = json.loads(path.read_text())
    return card["column"], card["higher_is_better"]
