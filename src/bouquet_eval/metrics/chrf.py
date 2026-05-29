# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""ChrF++ scoring via sacrebleu.

ChrF++ is the standard ChrF (character n-gram F-score) variant with word-order=2,
matching the WMT and BOUQuET conventions.
"""

from __future__ import annotations


def score_chrfpp(translations: list[str], references: list[str]) -> list[float]:
    """Per-sentence ChrF++ scores (one float in [0, 100] per row)."""
    from sacrebleu.metrics import CHRF  # lazy import

    scorer = CHRF(word_order=2)
    return [scorer.sentence_score(mt, [ref]).score for mt, ref in zip(translations, references)]
