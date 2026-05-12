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


def corpus_chrfpp(translations: list[str], references: list[str]) -> float:
    """Corpus-level ChrF++ (a single float in [0, 100])."""
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).corpus_score(translations, [references]).score
