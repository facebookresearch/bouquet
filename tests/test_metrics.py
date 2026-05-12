import pytest

from bouquet_eval.metrics.chrf import corpus_chrfpp, score_chrfpp


def test_chrf_perfect():
    scores = score_chrfpp(["hello world"], ["hello world"])
    assert len(scores) == 1
    assert scores[0] == pytest.approx(100.0, abs=1e-6)


def test_chrf_zero_for_disjoint():
    scores = score_chrfpp(["abc"], ["xyz"])
    assert scores[0] < 5.0


def test_chrf_corpus_within_range():
    s = corpus_chrfpp(
        ["the cat sat on the mat", "hello world"],
        ["the cat sat on the mat", "hello world!"],
    )
    assert 0.0 <= s <= 100.0
    assert s > 80.0  # near-identical


def test_glotlid_normalize_lang_code():
    from bouquet_eval.metrics.glotlid import _normalize_lang_code

    assert _normalize_lang_code("eng_Latn") == "eng_Latn"
    assert _normalize_lang_code("EN") == "eng"
    assert _normalize_lang_code("en-Latn") == "eng_Latn"
    assert _normalize_lang_code("zh_hans") == "cmn_Hans"
    assert _normalize_lang_code("") == ""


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
