"""GlotLID-based language identification scoring.

We use the GlotLID FastText model from ``cis-lmu/glotlid``. For each
hypothesis text + expected language code, we report:

- ``glotlid_score``: probability that GlotLID assigns the expected language to
  the hypothesis (within the top-k labels; 0 if outside top-k).
- ``glotlid_pred``: the most-likely language label predicted by the model.

A small ``GLOTLID_REMAP`` table aligns BOUQuET/FLORES codes to the GlotLID
label space (e.g. ``cmn_Hans -> cmn_Hani``).
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Tuple


# Hand-curated mapping from BOUQuET/FLORES codes to GlotLID labels.
GLOTLID_REMAP = {
    "tgl_Latn": "fil_Latn",
    "kor_Kore": "kor_Hang",
    "arz_Latn": "arb_Latn",
    "pes_Arab": "fas_Arab",
    "prs_Arab": "fas_Arab",
    "dgo_Deva": "doi_Deva",
    "cmn_Hans": "cmn_Hani",
    "cmn_Hant": "cmn_Hani",
    "wuu_Hans": "wuu_Hani",
    "yue_Hant": "yue_Hani",
}


def _normalize_lang_code(code: str) -> str:
    """Lightweight normalization of an ISO-639-3 + script code.

    Replaces the FAIR-internal ``fairlangs.normalization.normalize_language_code``.
    Handles common aliases and lower-cases the language part / title-cases the script.
    """
    if not code:
        return code
    # Common 2-letter ISO-639-1 to 3-letter ISO-639-3 fallbacks, only for the most frequent ones.
    iso1to3 = {
        "en": "eng", "fr": "fra", "es": "spa", "de": "deu", "it": "ita",
        "pt": "por", "ru": "rus", "zh": "cmn", "ja": "jpn", "ko": "kor",
        "ar": "arb", "hi": "hin", "bn": "ben", "tr": "tur", "nl": "nld",
        "pl": "pol", "uk": "ukr", "vi": "vie", "th": "tha", "fa": "fas",
        "he": "heb", "id": "ind", "ms": "msa", "sw": "swa",
    }
    parts = code.replace("-", "_").split("_", 1)
    lang = parts[0].lower()
    script = parts[1] if len(parts) > 1 else ""
    if len(lang) == 2 and lang in iso1to3:
        lang = iso1to3[lang]
    if script:
        script = script.title()
        return f"{lang}_{script}"
    return lang


@lru_cache(maxsize=1)
def get_glotlid_model():
    """Download (cached) and load the GlotLID FastText model."""
    import fasttext  # lazy
    import huggingface_hub

    path = huggingface_hub.hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin")
    return fasttext.load_model(path)


def predict_lang(model, texts: List[str]) -> List[str]:
    """Top-1 language predictions for each text (without ``__label__`` prefix)."""
    stripped = [t.replace("\n", " ") for t in texts]
    labels, _ = model.predict(stripped)
    return [lab[0][9:] for lab in labels]


def score_glotlid(
    model,
    texts: List[str],
    labels: List[str],
    k: int = 1000,
    adjust_codes: bool = True,
    allowed_mislabels: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[float], List[str]]:
    """Return (probs_for_expected_label, top1_predicted_label) for each row.

    Probabilities outside the top-k labels are treated as 0.
    """
    assert len(texts) == len(labels)
    label_space = {lab[9:] for lab in model.labels}
    stripped = [t.replace("\n", " ") for t in texts]
    pred_labels, pred_confs = model.predict(stripped, k=k)
    scores: list[float] = []
    preds: list[str] = []
    warned: set[str] = set()
    for keys, vals, lab in zip(pred_labels, pred_confs, labels):
        orig = lab
        k2v = dict(zip([k[9:] for k in keys], vals))
        if adjust_codes:
            if lab not in label_space:
                lab = _normalize_lang_code(lab)
            if lab not in label_space:
                lab = GLOTLID_REMAP.get(lab, lab)
        sc = float(k2v.get(lab, 0.0))
        if allowed_mislabels and lab in allowed_mislabels:
            for other in allowed_mislabels[lab]:
                sc += float(k2v.get(other, 0.0))
        if lab not in label_space and orig not in warned:
            warnings.warn(f"Label {orig!r} not in GlotLID label space.")
            warned.add(orig)
        scores.append(sc)
        preds.append(keys[0][9:])
    return scores, preds
