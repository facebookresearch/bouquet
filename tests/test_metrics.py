# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import pytest

from bouquet_eval.metrics.chrf import score_chrfpp


def test_chrf_perfect():
    scores = score_chrfpp(["hello world"], ["hello world"])
    assert len(scores) == 1
    assert scores[0] == pytest.approx(100.0, abs=1e-6)


def test_chrf_zero_for_disjoint():
    scores = score_chrfpp(["abc"], ["xyz"])
    assert scores[0] < 5.0


def test_glotlid_normalize_lang_code():
    from bouquet_eval.metrics.glotlid import _normalize_lang_code

    assert _normalize_lang_code("eng_Latn") == "eng_Latn"
    assert _normalize_lang_code("eng-Latn") == "eng_Latn"
    assert _normalize_lang_code("") == ""


class StubGlotLID:
    def __init__(self, label: str, confidence: float):
        self.labels = [f"__label__{label}"]
        self.confidence = confidence

    def predict(self, texts, k=1):
        return [self.labels] * len(texts), [[self.confidence]] * len(texts)


@pytest.mark.parametrize("code", ["por_Latn", "por_Latn_braz1246", "por-Latn-braz1246"])
def test_glotlid_scores_portuguese_codes_as_por_latn(code):
    from bouquet_eval.metrics.glotlid import score_glotlid

    scores, preds = score_glotlid(StubGlotLID("por_Latn", 0.99), ["Ela está bebendo água."], [code])

    assert scores == [0.99]
    assert preds == ["por_Latn"]


@pytest.mark.slow
def test_glotlid_smoke():
    """Downloads the GlotLID model; only run when explicitly enabled."""
    from bouquet_eval.metrics.glotlid import get_glotlid_model, predict_lang, score_glotlid

    model = get_glotlid_model()
    preds = predict_lang(model, ["Bonjour le monde", "Hello world", "Привет, мир"])
    assert preds[0].startswith("fra")
    assert preds[1].startswith("eng")
    assert preds[2].startswith("rus")
    scores, _ = score_glotlid(
        model,
        ["Bonjour le monde", "Hello world"],
        ["fra_Latn", "eng_Latn"],
    )
    assert scores[0] > 0.5
    assert scores[1] > 0.5
