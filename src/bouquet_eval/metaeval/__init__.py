# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Metric meta-evaluation: mirror of translation scoring, but for metrics.

Where the translation pipeline translates BOUQuET then scores translations,
this package scores met-bouquet (human-judged translations) with automatic
metrics, then measures how well each metric tracks human judgment::

    from bouquet_eval.metaeval import run_metric_scoring, metaevaluate

    run_metric_scoring(metric="chrfpp", directions=[("eng_Latn", "deu_Latn")],
                       output_dir="meta_runs/chrfpp/")
    metaevaluate(output_dir="meta_runs/chrfpp/", metric="chrfpp")
"""

from bouquet_eval.metaeval.evaluate import (
    mean_per_direction_spearman,
    metaevaluate,
    per_direction_spearman,
    resource_group,
)
from bouquet_eval.metaeval.scoring import run_metric_scoring

__all__ = [
    "mean_per_direction_spearman",
    "metaevaluate",
    "per_direction_spearman",
    "resource_group",
    "run_metric_scoring",
]
