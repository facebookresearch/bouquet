# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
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

# Hand-curated mapping from BOUQuET/FLORES codes to GlotLID labels.
GLOTLID_REMAP = {
    # These are basically different ways to call the same language
    "tgl_Latn": "fil_Latn",
    "kor_Kore": "kor_Hang",
    # Here we map an individual language to its supported macrolanguage
    "arz_Latn": "arb_Latn",
    "pes_Arab": "fas_Arab",
    "prs_Arab": "fas_Arab",
    "dgo_Deva": "doi_Deva",
    # Here we map a dialect to its language (title-cased, as the lookup follows normalization)
    "por_Latn_Braz1246": "por_Latn",
    # Here we merge two scripts into one
    "cmn_Hans": "cmn_Hani",
    "cmn_Hant": "cmn_Hani",
    "wuu_Hans": "wuu_Hani",
    "yue_Hant": "yue_Hani",
}


def _normalize_lang_code(code: str) -> str:
    """Lightweight normalization of an ISO-639-3 + script code."""
    if not code:
        return code
    parts = code.replace("-", "_").split("_", 1)
    lang = parts[0].lower()
    script = parts[1] if len(parts) > 1 else ""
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


def predict_lang(model, texts: list[str]) -> list[str]:
    """Top-1 language predictions for each text (without ``__label__`` prefix)."""
    stripped = [t.replace("\n", " ") for t in texts]
    labels, _ = model.predict(stripped)
    return [lab[0][9:] for lab in labels]


def score_glotlid(
    model,
    texts: list[str],
    labels: list[str],
    k: int = 100,
    adjust_codes: bool = True,
    allowed_mislabels: dict[str, list[str]] | None = None,
) -> tuple[list[float], list[str]]:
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
