# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Item-level meta-evaluation: how well an automatic metric tracks humans.

Global-ranking protocol from the OMT paper: per-direction Spearman correlation
between the metric and human XSTS+R+P consensus scores, averaged over
directions (Table 8.5) and over source/target resource groups (Table 8.6).
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Expected ChrF++

# Expected ChrF++ numbers for `meta-reproduce` (OMT paper Tables 8.5/8.6).
# met-bouquet on the Hub has no revisions and was partly re-annotated after the
# paper's freeze, which moved low-low from the paper's 0.389 to 0.397 and, with
# it, the mean from 0.414 to 0.4165. The other groups match the paper.
EXPECTED_MEAN_SPEARMAN = 0.4165
EXPECTED_BY_GROUP = {
    "high-high": 0.418,
    "low-high": 0.430,
    "high-low": 0.424,
    "low-low": 0.397,
}
EXPECTED_N_DIRECTIONS = 144


def _is_high(lang: str) -> bool:
    from bouquet_eval.metaeval.resource_levels import LANG2RESOURCELEVEL

    return LANG2RESOURCELEVEL.get(lang, "3_very_low") == "0_high"


def resource_group(src_lang: str, tgt_lang: str) -> str:
    """Direction resource group: 'high-high', 'low-high', etc."""
    s = "high" if _is_high(src_lang) else "low"
    t = "high" if _is_high(tgt_lang) else "low"
    return f"{s}-{t}"


def per_direction_spearman(df, metric_col="metric", target_col="human", dir_col="direction"):
    """Spearman(metric, human) per direction. Constant inputs yield 0."""
    corrs = df.groupby(dir_col)[[metric_col, target_col]].corr(method="spearman").fillna(0)
    return corrs.loc[(slice(None), target_col), metric_col].droplevel(1)


def mean_per_direction_spearman(df, metric_col="metric", target_col="human") -> float:
    """Mean of per-direction Spearman correlations (Table 8.5)."""
    return float(per_direction_spearman(df, metric_col, target_col).mean())


def metaevaluate(output_dir: str | Path, metric: str):
    """Read ``*.<metric>.parquet`` files; write ``metaeval.csv``.

    The CSV has one row per direction (``direction,n,spearman,group``).
    Prints the overall mean (Table 8.5) and per-group means (Table 8.6).
    Returns the summary frame.

    Every matching file in ``output_dir`` is included, and resume only checks
    for the metric column. Files left over from runs with ``--limit`` or
    ``--no-with-ref-only`` are therefore mixed in silently; use a fresh
    ``output_dir`` per configuration.
    """
    import pandas as pd

    from bouquet_eval.metaeval.data import HUMAN_SCORE_COL
    from bouquet_eval.metaeval.metrics import eval_info

    out = Path(output_dir)
    metric_col, higher_is_better = eval_info(metric, out)
    files = sorted(out.glob(f"*-*.{metric}.parquet"))
    if not files:
        raise SystemExit(f"No .{metric}.parquet files found in {out}.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if not higher_is_better:
        df[metric_col] = -df[metric_col]
    per_dir = per_direction_spearman(
        df, metric_col=metric_col, target_col=HUMAN_SCORE_COL
    )
    first = df.drop_duplicates("direction").set_index("direction")
    groups = {
        d: resource_group(first.loc[d]["src_lang"], first.loc[d]["tgt_lang"])
        for d in per_dir.index
    }
    summary = pd.DataFrame(
        {
            "direction": list(per_dir.index),
            "n": [int((df["direction"] == d).sum()) for d in per_dir.index],
            "spearman": [float(v) for v in per_dir.values],
            "group": [groups[d] for d in per_dir.index],
        }
    ).sort_values("direction")
    summary.to_csv(out / "metaeval.csv", index=False)

    print(f"\n=== Meta-evaluation for {out} (metric={metric}) ===")
    print(f"  Directions: {len(summary)}")
    mean = summary["spearman"].mean()
    print(f"  Mean per-direction Spearman: {mean:.4f}")
    print("  By resource group:")
    for group, sub in summary.groupby("group")["spearman"].mean().items():
        print(f"    {group:>10}: {sub:.4f} (n={int((summary['group'] == group).sum())})")
    return summary
