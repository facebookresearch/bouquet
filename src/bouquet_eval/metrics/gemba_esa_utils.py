# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Prompt builders, annotation parsers, and metadata helpers for GEMBA-ESA.

The prompts transcribe Appendix E of the WMT26 findings paper (Lavie et al.,
2026). The organisers' templates use ASCII quotes; curly span quotes remain an
optional ablation. Stage 1 identifies major/minor translation errors, and stage
2 scores the evaluated translation from 0 to 100 using those annotations.
"""

from __future__ import annotations

import re

SYSTEM_PROMPT = "Your task is to identify machine translation errors and assess the quality of the translation."

DOMAIN_REQUIREMENTS = {
    "news": "The source segment is from a news article. The translation should use a formal register consistent with journalistic standards and preserve the source HTML formatting.",
    "factchecking": "The source segment is from a news article. The translation should use a formal register consistent with journalistic standards and preserve the source HTML formatting.",
    "speech": "The source segment is a transcript of spoken content from a video. The translation should preserve the speaker\u2019s flow and colloquial style. It should omit non-linguistic sounds, such as laughter, groans, and hesitation sounds, while retaining interjections. Interrupted words should be completed when they can be inferred from context; otherwise, they should be omitted. Foreign words should remain unchanged. Each sentence should be placed on a separate line.",
    "social": "The source segment is user-generated content from a social media platform. Source spelling mistakes should not be reproduced. Meaningful expressiveness, such as capitalization or elongation, should be reproduced naturally in the target language. URLs and user handles should be copied unchanged, while hashtags should be translated when appropriate. Source punctuation should be followed as closely as possible, with additional punctuation only when needed to prevent serious loss of comprehension. The translation should use an informal style, like close friends talking, even if this changes the original tone, and preserve the source HTML formatting.",
    "software": "The source segment contains software data from a JSON. Only JSON content or values should be translated; keys and placeholders should be copied unchanged. The translation should contain only valid JSON content matching the input format.",
    "edu": "The source segment consists of biology, chemistry, and geography exercises from an educational web portal for children aged 9\u201316. The translation should be suitable for this educational context and age range, and preserve the source HTML formatting.",
    "general": "The translation should be accurate and fluent.",
}

REF_LABELS = {
    "native": "Human reference translation",
    "human": "Human reference translation",
    "postedit": "Post-edited reference translation",
    "pseudo": "High-quality machine translation reference",
}

# Publication names used by WMT26 reporting.
LANG_NAMES = {
    "eng_Latn": "English",
    "ces_Latn": "Czech",
    "deu_Latn": "German",
    "ukr_Cyrl": "Ukrainian",
    "vie_Latn": "Vietnamese",
    "arz_Arab": "Egyptian Arabic",
    "bel_Cyrl": "Belarusian",
    "ekk_Latn": "Estonian",
    "hye_Armn": "Armenian",
    "ind_Latn": "Indonesian",
    "isl_Latn": "Icelandic",
    "kaz_Cyrl": "Kazakh",
    "lij_Latn": "Ligurian",
    "lld_Latn": "Ladin",
    "rus_Cyrl": "Russian",
    "sme_Latn": "Northern Sami",
    "tha_Thai": "Thai",
    "zho_Hans": "Chinese (Simplified)",
    "zho_Hant_TW": "Chinese (Traditional, Taiwan)",
    "zho_Hans_CN": "Chinese (Simplified)",
    "jpn_Jpan": "Japanese",
    "arb_Arab": "Arabic",
    "ell_Grek": "Greek",
    "hin_Deva": "Hindi",
    "kor_Hang": "Korean",
    "zho_CN": "Chinese (Simplified)",
    "zho_TW": "Chinese (Traditional, Taiwan)",
}

ALLOWED_CATEGORIES = {
    "accuracy/addition",
    "accuracy/mistranslation",
    "accuracy/omission",
    "accuracy/untranslated text",
    "fluency/character encoding",
    "fluency/grammar",
    "fluency/inconsistency",
    "fluency/punctuation",
    "fluency/register",
    "fluency/spelling",
    "style/awkward",
    "terminology/inappropriate for context",
    "terminology/inconsistent use",
    "non-translation",
    "other",
    "no-error",
}

SEPARATOR = "_###_"
NAMED_CHALLENGE_SETS = ("GAMBITP", "FECE", "QEbreak", "AGGREE", "LIGATUR")
REFQUALITY_SETS = ("RefQuality-PD", "RefQuality-PE")


def domain_from_item_id(item_id: str) -> str | None:
    """Domain per wmt26_mteval/ids.py: official field4, RefQuality field4, else None."""
    parts = item_id.split(SEPARATOR)
    if len(parts) != 6:
        raise ValueError(
            f"item_id must have 6 fields separated by {SEPARATOR!r}: {item_id!r}"
        )
    collection, _src, _tgt, field4, doc_id, _last = parts
    if collection == "official":
        return field4
    if field4 in NAMED_CHALLENGE_SETS:
        return None
    prefix = doc_id.split("_", 1)[0]
    if prefix in REFQUALITY_SETS:
        return field4
    return None


def domain_requirement(domain: str | None) -> str:
    if domain is None:
        return DOMAIN_REQUIREMENTS["general"]
    return DOMAIN_REQUIREMENTS.get(domain, DOMAIN_REQUIREMENTS["general"])


def ref_type_of(ref: dict | None) -> str:
    """Map a test-set ref cell to native/postedit/pseudo/none/unknown (ids.py)."""
    if ref is None:
        return "none"
    orig = ref.get("type")
    if orig is None or orig == "undefined":
        return "none" if ref.get("text") is None else "unknown"
    return {"human": "native", "postedit": "postedit", "pseudo": "pseudo"}.get(
        orig, "unknown"
    )


def _ref_block(ref_text: str | None, ref_type: str, use_ref: bool) -> str:
    if not use_ref or not ref_text:
        return ""
    label = REF_LABELS.get(ref_type)
    if label is None:
        return ""
    return f"{label}:\n```{ref_text}```\n"


def build_stage1_user(
    src_name: str,
    tgt_name: str,
    src_text: str,
    hyp_text: str,
    ref_text: str | None,
    ref_type: str,
    use_ref: bool,
    domain_req: str,
    span_quote: str = "ascii",
) -> str:
    q = '"' if span_quote == "ascii" else "\u201c"
    q_close = '"' if span_quote == "ascii" else "\u201d"
    if use_ref and ref_text and ref_type in REF_LABELS:
        basis = "Based on the source segment, machine translation, and reference translation surrounded by triple backticks, identify error types in the translation and classify them."
        ref = _ref_block(ref_text, ref_type, True)
    else:
        basis = "Based on the source segment and machine translation surrounded by triple backticks, identify error types in the translation and classify them."
        ref = ""
    return (
        f"{src_name} source:\n```{src_text}```\n"
        f"{tgt_name} translation:\n```{hyp_text}```\n"
        f"{ref}"
        f"{basis} The categories of errors are: accuracy (addition, mistranslation, omission, untranslated text), fluency (character encoding, grammar, inconsistency, punctuation, register, spelling), style (awkward), terminology (inappropriate for context, inconsistent use), non-translation, other, or no-error.\n"
        "Each error is classified as one of two categories: major or minor. Major errors disrupt the flow and make the understandability of the text difficult or impossible. Minor errors are errors that do not disrupt the flow significantly, and what the text is trying to say is still understandable.\n"
        "Return only the annotations in this format:\n"
        "Major:\n"
        f"category/subcategory - {q}error span{q_close}\n"
        "Minor:\n"
        f"category/subcategory - {q}error span{q_close}\n"
        "Use one error per line and write no-error when a section is empty. Quote spans from the translation; for omissions, quote the omitted source span.\n"
        f"Domain requirements: {domain_req}"
    )


def build_stage2_user(
    src_name: str,
    tgt_name: str,
    src_text: str,
    hyp_text: str,
    ref_text: str | None,
    ref_type: str,
    use_ref: bool,
    domain_req: str,
    error_spans: str,
) -> str:
    ref = _ref_block(ref_text, ref_type, use_ref)
    return (
        f"Given the translation from {src_name} to {tgt_name} and the annotated error spans, assign a score on a continuous scale from 0 to 100. "
        'The scale has the following reference points: 0="No meaning preserved", 33="Some meaning preserved", 66="Most meaning preserved and few grammar mistakes", up to 100="Perfect meaning and grammar".\n'
        f"Domain requirements: {domain_req}\n"
        "Score the following translation:\n"
        f"{src_name} source:\n```{src_text}```\n"
        f"{tgt_name} translation:\n```{hyp_text}```\n"
        f"{ref}"
        "Annotated error spans:\n"
        f"```{error_spans}```\n"
        'Respond with ONLY a valid JSON object and nothing else: {"score": N}\n'
        "where N is an integer from 0 to 100."
    )


_NO_ERROR = {"no-error", "no error", "none", "no errors", "n/a", "-"}

_LINE_RE = re.compile(
    r"^(?P<cat>[A-Za-z][A-Za-z /_-]*?)\s*-\s*"
    r"(?:[\u201c\"\u2018'](?P<span_q>.+?)[\u201d\"\u2019']|(?P<span_u>.+?))\s*$"
)
# Quoted-span prefix: the model often appends an explanation after the
# quoted span, e.g. `category - "span" (should be "...")`. The full
# _LINE_RE requires end-of-line after the closing quote, so those
# lines were dropped as unmatched. This prefix form extracts the
# first quoted span and ignores the rest of the line.
_QUOTED_RE = re.compile(
    r"^(?P<cat>[A-Za-z][A-Za-z /_-]*?)\s*-\s*"
    r"[\u201c\"\u2018'](?P<span>.*?)[\u201d\"\u2019']"
)
_SECTION_RE = re.compile(r"^\s*\*{0,2}(major|minor)\s*:?\*{0,2}\s*$", re.IGNORECASE)


def _normalise_category(raw: str) -> str:
    cat = re.sub(r"\s+", " ", raw.strip().lower())
    cat = cat.replace(" / ", "/").replace(" - ", "-")
    if cat in ALLOWED_CATEGORIES:
        return cat
    # Common model variants: bare subcategory, "accuracy - mistranslation".
    for allowed in ALLOWED_CATEGORIES:
        if cat == allowed.split("/", 1)[-1]:
            return allowed
    return cat


def _find_span(span: str, text: str) -> tuple[int, int] | None:
    idx = text.find(span)
    if idx >= 0:
        return idx, idx + len(span)
    folded = text.casefold().find(span.casefold())
    if folded >= 0:
        return folded, folded + len(span)
    norm_text = re.sub(r"\s+", " ", text)
    norm_span = re.sub(r"\s+", " ", span)
    idx = norm_text.find(norm_span)
    if idx >= 0:
        return idx, idx + len(norm_span)
    return None


def parse_stage1(raw_text: str, hyp_text: str, src_text: str) -> dict:
    """Parse raw Stage 1 output into published-format spans.

    Returns {"errors": [...], "omission": severity|None, "unmatched": [...]}.
    Spans are matched by first occurrence in the translation; a span
    found only in the source under an omission category becomes the
    omission severity (most severe wins). Trailing explanations after
    a quoted span are ignored. An empty quoted span under
    non-translation becomes the omission severity. Duplicate
    (start, end, severity, category) spans are dropped.
    """
    errors: list[dict] = []
    seen: set[tuple] = set()
    omission: str | None = None
    omission_span: str | None = None
    unmatched: list[dict] = []
    severity: str | None = None
    for line in raw_text.splitlines():
        stripped = line.strip().strip("*").strip()
        m = _SECTION_RE.match(stripped)
        if m:
            severity = m.group(1).lower()
            continue
        if not stripped or severity is None:
            continue
        if stripped.lower().rstrip(".") in _NO_ERROR:
            continue
        qm = _QUOTED_RE.match(stripped)
        if qm:
            span = qm.group("span").strip()
            category = _normalise_category(qm.group("cat"))
            if span == "":
                if category == "non-translation":
                    if omission != "major":
                        omission = severity
                        omission_span = span
                else:
                    unmatched.append(
                        {"severity": severity, "category": category, "span": span}
                    )
                continue
            if span.lower().rstrip(".") in _NO_ERROR:
                continue
        else:
            m = _LINE_RE.match(stripped)
            if not m:
                unmatched.append({"severity": severity, "line": line})
                continue
            span = (m.group("span_q") or m.group("span_u") or "").strip()
            if not span or span.lower().rstrip(".") in _NO_ERROR:
                continue
            category = _normalise_category(m.group("cat"))
        loc = _find_span(span, hyp_text)
        if loc is None and span.endswith(")"):
            stripped_span = re.sub(r"\s*\(.*\)\s*$", "", span).strip()
            if stripped_span and stripped_span != span:
                span = stripped_span
                loc = _find_span(span, hyp_text)
        if loc is not None:
            key = (loc[0], loc[1], severity, category)
            if key not in seen:
                seen.add(key)
                errors.append(
                    {
                        "start": loc[0],
                        "end": loc[1],
                        "severity": severity,
                        "category": category,
                        "span": span,
                    }
                )
            continue
        if category == "accuracy/omission" or _find_span(span, src_text) is not None:
            if omission != "major":
                omission = severity
                omission_span = span
            continue
        unmatched.append({"severity": severity, "category": category, "span": span})
    return {
        "errors": errors,
        "omission": omission,
        "omission_span": omission_span,
        "unmatched": unmatched,
    }


def normalise_error_spans(parsed: dict) -> str:
    """Re-serialise parsed spans in the Stage 1 format (ablation variant)."""
    lines = ["Major:"]
    majors = [e for e in parsed["errors"] if e["severity"] == "major"]
    minors = [e for e in parsed["errors"] if e["severity"] == "minor"]
    if parsed.get("omission") == "major" and parsed.get("omission_span"):
        majors.append(
            {"category": "accuracy/omission", "span": parsed["omission_span"]}
        )
    if parsed.get("omission") == "minor" and parsed.get("omission_span"):
        minors.append(
            {"category": "accuracy/omission", "span": parsed["omission_span"]}
        )
    lines += [f"{e['category']} - \"{e['span']}\"" for e in majors] or ["no-error"]
    lines.append("Minor:")
    lines += [f"{e['category']} - \"{e['span']}\"" for e in minors] or ["no-error"]
    return "\n".join(lines)


def parse_stage2(raw_text: str) -> float | None:
    """Extract the integer score from a Stage 2 completion, or None."""
    if raw_text is None:
        return None
    m = re.search(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)', raw_text)
    if not m:
        m = re.search(r"(-?\d+(?:\.\d+)?)", raw_text)
        if not m:
            return None
    try:
        value = float(m.group(1))
    except ValueError:
        return None
    return max(0.0, min(100.0, value))


def conversion_score(parsed: dict, translation_length: int) -> float:
    """Task 1 -> Task 2 conversion (tasks conversion.py), for reference."""
    major = sum(1 for e in parsed["errors"] if e["severity"] == "major")
    minor = sum(1 for e in parsed["errors"] if e["severity"] == "minor")
    if parsed.get("omission") == "major":
        major += 1
    elif parsed.get("omission") == "minor":
        minor += 1
    whole = any(
        e["severity"] == "major"
        and e["start"] == 0
        and e["end"] == translation_length - 1
        for e in parsed["errors"]
    )
    empty = translation_length == 0 and major == 1 and minor == 0
    if whole or empty:
        return 0.0
    return max(0.0, 100.0 - 10 * major - 2.5 * minor)


def stage2_sampling(stage2_thinking: bool) -> tuple[float, float | None, int, bool]:
    """Stage 2 decoding: spec is greedy/64/thinking-off.

    The thinking variant is a NON-PROTOCOL ablation mirroring Stage 1
    thinking decoding (0.6/0.95/8192). A 1024-token budget is not
    enough: the model spends it all reasoning and returns empty
    content; 8192 lets the reasoning close and the JSON appear.
    """
    return (0.6, 0.95, 8192, True) if stage2_thinking else (0.0, None, 64, False)
