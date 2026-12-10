# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Two-stage GEMBA-ESA judge over an OpenAI-compatible Chat Completions endpoint.

Ported from OMT's ``omt.eval.gemba_esa``; prompts and parsing are kept separate
from endpoint transport. Each stage uses a fresh system/user conversation.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from typing import Any
from urllib.parse import urlsplit

from bouquet_eval.metrics.gemba_esa_utils import (
    LANG_NAMES,
    REF_LABELS,
    SYSTEM_PROMPT,
    build_stage1_user,
    build_stage2_user,
    conversion_score,
    domain_requirement,
    normalise_error_spans,
    parse_stage1,
    parse_stage2,
    ref_type_of,
    stage2_sampling,
)
from bouquet_eval.prompt import lang_name

DEFAULT_MODEL = "google/gemma-4-31B-it"
SCORE_COLUMNS = ("score_gemba_esa", "score_gemba_esa_conversion")
OUTPUT_COLUMNS = (
    *SCORE_COLUMNS,
    "gemba_esa_p1",
    "gemba_esa_p2",
    "gemba_esa_errors",
    "gemba_esa_omission",
    "gemba_esa_unmatched",
    "gemba_esa_error_spans",
    "gemba_esa_domain",
    "gemba_esa_ref_type",
    "gemba_esa_use_ref",
)


@dataclass(frozen=True)
class GembaESAConfig:
    base_url: str
    model: str = DEFAULT_MODEL
    api_key_env: str = "OPENAI_API_KEY"
    concurrency: int = 16
    max_tokens: int = 8192  # stage 1 only
    use_ref: bool = True
    thinking: bool = False
    vllm_chat_template: bool = False
    stage2_thinking: bool = False  # non-protocol ablation
    span_quote: str = "ascii"
    error_spans: str = "raw"

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("GEMBA-ESA needs an HTTP(S) base URL, typically ending in /v1.")
        if url.username is not None or url.password is not None or url.query or url.fragment:
            raise ValueError(
                "GEMBA-ESA base URL must not contain credentials, a query, or a fragment."
            )
        if not self.model.strip() or not self.api_key_env.strip():
            raise ValueError(
                "GEMBA-ESA model and API-key environment variable names cannot be empty."
            )
        if self.concurrency < 1 or self.max_tokens < 1:
            raise ValueError("GEMBA-ESA concurrency and stage 1 max tokens must be positive.")
        if self.span_quote not in {"ascii", "curly"}:
            raise ValueError("span_quote must be ascii or curly.")
        if self.error_spans not in {"raw", "normalized"}:
            raise ValueError("error_spans must be raw or normalized.")


class GembaESAScorer:
    """Score BOUQuET-style rows, preserving order and returning per-row diagnostics.

    Required keys: ``src_lang``, ``tgt_lang``, ``src_text``, and ``mt_text``.
    Optional keys: ``ref_text`` (plain text or a WMT reference cell), ``ref_type``,
    ``domain`` (also accepted in ``dataset_metadata``), and paragraph context
    ``src_par_text`` / ``mt_par_text``. An empty translation is scored as-is.
    """

    def __init__(self, config: GembaESAConfig) -> None:
        self.config = config

    def _conversation(
        self,
        client: Any,
        prompt: str,
        temperature: float,
        top_p: float | None,
        max_tokens: int,
        thinking: bool,
    ) -> str:
        kwargs: dict[str, Any] = {}
        if top_p is not None:
            kwargs["top_p"] = top_p
        if self.config.vllm_chat_template or self.config.thinking or self.config.stage2_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking}}
        result = client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        if not result.choices:
            raise RuntimeError("GEMBA-ESA endpoint returned no chat completion choices.")
        return result.choices[0].message.content or ""

    def _score_row(self, client: Any, row: Mapping[str, Any]) -> dict[str, Any]:
        config = self.config
        src_text, hyp_text = row["src_text"], row["mt_text"]
        if not isinstance(src_text, str) or not isinstance(hyp_text, str):
            raise ValueError("GEMBA-ESA requires string source and translation text.")
        src_code, tgt_code = row["src_lang"], row["tgt_lang"]
        src_name = LANG_NAMES.get(src_code) or lang_name(src_code)
        tgt_name = LANG_NAMES.get(tgt_code) or lang_name(tgt_code)
        if not src_name or not tgt_name:
            raise ValueError("GEMBA-ESA requires source and target language codes.")

        ref = row.get("ref_text") if config.use_ref else None
        if isinstance(ref, dict):
            ref_text, ref_type = ref.get("text"), ref_type_of(ref)
        else:
            ref_text, ref_type = ref, "native"
        if isinstance(row.get("ref_type"), str):
            ref_type = row["ref_type"]
        if not isinstance(ref_text, str) or not ref_text:
            ref_text, ref_type = None, "none"
        use_ref = ref_text is not None and ref_type in REF_LABELS

        domain = row.get("domain")
        metadata = row.get("dataset_metadata")
        if not isinstance(domain, str) or not domain:
            domain = metadata.get("domain") if isinstance(metadata, dict) else None
        if not isinstance(domain, str) or not domain:
            domain = None
        context = dict(
            src_name=src_name,
            tgt_name=tgt_name,
            src_text=src_text,
            hyp_text=hyp_text,
            ref_text=ref_text,
            ref_type=ref_type,
            use_ref=use_ref,
            domain_req=domain_requirement(domain),
        )
        paragraphs = []
        for column, label in (
            ("src_par_text", f"{src_name} source paragraph"),
            ("mt_par_text", f"{tgt_name} translation paragraph"),
        ):
            if isinstance(row.get(column), str) and row[column]:
                paragraphs.append(f"{label} (context only):\n```{row[column]}```\n")
        prefix = ""
        if paragraphs:
            prefix = (
                "The following paragraphs provide context for the segments to evaluate.\n"
                + "".join(paragraphs)
                + "\nEvaluate only the following source and translation segments, not the "
                "whole paragraphs. Quote error spans only from these segments.\n\n"
            )

        raw1 = self._conversation(
            client,
            prefix + build_stage1_user(**context, span_quote=config.span_quote),
            0.6 if config.thinking else 0.0,
            0.95 if config.thinking else 1.0,
            config.max_tokens,
            config.thinking,
        )
        parsed = parse_stage1(raw1, hyp_text, src_text)
        spans = (
            normalise_error_spans(parsed) if config.error_spans == "normalized" else raw1.strip()
        )
        raw2 = self._conversation(
            client,
            prefix + build_stage2_user(**context, error_spans=spans),
            *stage2_sampling(config.stage2_thinking),
        )
        return {
            "score_gemba_esa": parse_stage2(raw2),
            "score_gemba_esa_conversion": conversion_score(parsed, len(hyp_text)),
            "gemba_esa_p1": raw1,
            "gemba_esa_p2": raw2,
            "gemba_esa_errors": [
                {key: error[key] for key in ("start", "end", "severity", "category")}
                for error in parsed["errors"]
            ],
            "gemba_esa_omission": parsed["omission"],
            "gemba_esa_unmatched": parsed["unmatched"],
            "gemba_esa_error_spans": spans,
            "gemba_esa_domain": domain,
            "gemba_esa_ref_type": ref_type,
            "gemba_esa_use_ref": use_ref,
        }

    def score(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        progress_bar: bool = False,
        total: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return one ordered result per row. Transport errors abort the batch."""
        from openai import OpenAI
        from tqdm.auto import tqdm

        cfg = self.config
        inputs = iter(rows)
        batch = list(islice(inputs, cfg.concurrency))
        if not batch:
            return []
        results = []
        with (
            OpenAI(
                base_url=cfg.base_url,
                api_key=os.environ.get(cfg.api_key_env) or "EMPTY",
                timeout=120.0,
            ) as client,
            ThreadPoolExecutor(max_workers=cfg.concurrency) as pool,
            tqdm(total=total, desc="gemba-esa", disable=not progress_bar) as progress,
        ):
            while batch:
                for result in pool.map(lambda row: self._score_row(client, row), batch):
                    results.append(result)
                    progress.update(1)
                batch = list(islice(inputs, cfg.concurrency))
        return results
