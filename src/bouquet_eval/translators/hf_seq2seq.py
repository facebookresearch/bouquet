# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Hugging Face ``transformers`` encoder-decoder adapters.

Three opt-in adapters for translating BOUQuET with seq2seq models that don't
fit either built-in backend (``vllm`` chat, ``openai`` chat):

- :class:`NLLBTranslator` -- ``facebook/nllb-200-*``: sets ``tokenizer.src_lang``
  and forces the target language via ``forced_bos_token_id`` at decoding time.
- :class:`MadladTranslator` -- ``google/madlad400-*-mt``: prepends a ``<2xx>``
  target-language token to the source text; source language is not needed.
- :class:`AyaTranslator` -- ``CohereForAI/aya-101``: an instruction-following
  mT5-XXL; the rendered ``PromptFn`` text *is* the input, no language signaling
  beyond what the prompt template already says.

How (src_lang, tgt_lang) reaches the translator
-----------------------------------------------
``bouquet_eval.Translator.translate(prompts)`` only sees rendered strings, so
NLLB and MADLAD need their matching ``PromptFn`` (:func:`nllb_prompt`,
:func:`madlad_prompt`) which encode the language pair as a JSON blob the
translator decodes back. Aya works with the default prompt fn unchanged.

CLI examples::

    # NLLB-200 3.3B
    bouquet-eval run \\
        --translator bouquet_eval.translators.hf_seq2seq:NLLBTranslator \\
        --translator-kwargs '{"model":"facebook/nllb-200-3.3B"}' \\
        --prompt-fn bouquet_eval.translators.hf_seq2seq:nllb_prompt \\
        --all --output-dir runs/nllb-200-3.3B/

    # MADLAD-400 3B
    bouquet-eval run \\
        --translator bouquet_eval.translators.hf_seq2seq:MadladTranslator \\
        --translator-kwargs '{"model":"google/madlad400-3b-mt","num_beams":5}' \\
        --prompt-fn bouquet_eval.translators.hf_seq2seq:madlad_prompt \\
        --all --output-dir runs/madlad400-3b-mt/

    # Aya-101 (default prompt fn)
    bouquet-eval run \\
        --translator bouquet_eval.translators.hf_seq2seq:AyaTranslator \\
        --translator-kwargs '{"model":"CohereForAI/aya-101","num_beams":4}' \\
        --all --output-dir runs/aya-101/

Language-code mapping
---------------------
``_BOUQUET_TO_NLLB`` and ``_BOUQUET_TO_MADLAD`` are intentionally **stubs** at
this point: only a handful of common languages are listed. Fill them in before
publishing leaderboard numbers. Unmapped codes fall through unchanged, which
will produce empty translations (or garbage) for languages a given model
doesn't actually support -- the GlotLID metric in scoring will surface this.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any

from ..utils import create_token_budget_batches

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Language-code mappings (STUBS -- extend before publishing numbers).
# ---------------------------------------------------------------------------

# BOUQuET uses FLORES-200-style codes. NLLB-200 uses the same convention almost
# verbatim, so the default behaviour is "pass through unchanged" and only the
# divergences need to live in this table.

# MADLAD-400 uses short BCP-47-style codes prefixed with ``<2`` ... ``>``, with
# no script tags (e.g. ``<2zh>`` for Mandarin in both scripts). The model card
# at https://huggingface.co/google/madlad400-3b-mt lists the full set.


def _map(code: str, table: dict[str, str]) -> str:
    """Translate a BOUQuET code through a mapping table, falling back to the raw code."""
    mapped = table.get(code, code)
    if mapped == code and table:
        # Only log when the table is populated, to avoid spamming during the
        # initial "all stubs" phase.
        logger.debug("No mapping for %r; passing through unchanged.", code)
    return mapped


# ---------------------------------------------------------------------------
# Prompt fns (CLI: --prompt-fn bouquet_eval.translators.hf_seq2seq:<name>)
# ---------------------------------------------------------------------------


def nllb_prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
    """Carry (src, tgt, text) through to :class:`NLLBTranslator` as a JSON blob."""
    return json.dumps(
        {
            "src": _map(src_lang, _BOUQUET_TO_NLLB),
            "tgt": _map(tgt_lang, _BOUQUET_TO_NLLB),
            "text": src_text,
        },
        ensure_ascii=False,
    )


def madlad_prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
    """Carry (tgt, text) through to :class:`MadladTranslator` as a JSON blob.

    Source language is omitted: MADLAD-400 is many-to-many and only needs the
    target signal.
    """
    del src_lang  # MADLAD doesn't need it.
    return json.dumps(
        {"tgt": _map(tgt_lang, _BOUQUET_TO_MADLAD), "text": src_text},
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------


_DTYPES = {
    "auto": None,
    "bfloat16": "bfloat16",
    "float16": "float16",
    "float32": "float32",
    "half": "float16",
    "float": "float32",
}


class _HFSeq2SeqBase:
    """Common plumbing for HF ``AutoModelForSeq2SeqLM`` translators.

    Subclasses only need to override :meth:`_prepare_batch` which receives a
    list of rendered prompts and must return ``(encoder_inputs, generate_extra)``
    where ``encoder_inputs`` is a list of source strings ready to be tokenized
    and ``generate_extra`` is a dict of extra kwargs forwarded to
    :meth:`~transformers.PreTrainedModel.generate` (e.g. ``forced_bos_token_id``).

    Determinism: greedy decoding by default (``num_beams=1, do_sample=False``).
    Pass ``num_beams=5`` for the standard NLLB/MADLAD setting.
    """

    def __init__(
        self,
        model: str,
        *,
        tokenizer: str | None = None,
        device: str = "cuda",
        device_map: str | None = None,
        dtype: str = "bfloat16",
        max_batch_tokens: int = 16 * 1024,
        max_new_tokens: int = 512,
        max_input_length: int = 1024,
        num_beams: int = 1,
        do_sample: bool = False,
        trust_remote_code: bool = True,
        extra_model_kwargs: dict | None = None,
        extra_generate_kwargs: dict | None = None,
    ) -> None:
        import torch  # lazy
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # lazy

        torch_dtype = None
        if dtype in _DTYPES and _DTYPES[dtype] is not None:
            torch_dtype = getattr(torch, _DTYPES[dtype])
        self._torch = torch

        load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        if extra_model_kwargs:
            load_kwargs.update(extra_model_kwargs)

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer or model, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, **load_kwargs)
        if device_map is None:
            self.model = self.model.to(device)
        self.model.eval()

        self.device = device if device_map is None else next(self.model.parameters()).device
        self.max_batch_tokens = int(max_batch_tokens)
        self.max_new_tokens = int(max_new_tokens)
        self.max_input_length = int(max_input_length)
        self.num_beams = int(num_beams)
        self.do_sample = bool(do_sample)
        self.extra_generate_kwargs = dict(extra_generate_kwargs or {})

    # --- to be overridden ----------------------------------------------------

    def _prepare_batch(self, prompts: list[str]) -> tuple[list[str], dict[str, Any]]:
        """Return ``(source_texts, generate_extra)`` for a single batch.

        ``source_texts`` is what's tokenized and fed to the encoder.
        ``generate_extra`` is merged into ``model.generate(...)`` kwargs.

        Subclasses are expected to additionally mutate ``self.tokenizer.src_lang``
        if their tokenizer needs it (NLLB) before returning.
        """
        raise NotImplementedError

    def _post_decode(self, decoded: list[str]) -> list[str]:
        """Hook for post-processing decoded strings. Default: strip whitespace."""
        return [s.strip() for s in decoded]

    # --- main entry point ----------------------------------------------------

    def translate(self, prompts: list[str]) -> list[str]:
        """Tokenize, run :meth:`generate`, decode. Returns one string per prompt."""
        out: list[str] = [""] * len(prompts)
        groups = self._group_indices(prompts)
        with self._torch.inference_mode():
            for group_indices in groups:
                group_prompts = [prompts[i] for i in group_indices]
                batches = create_token_budget_batches(
                    group_prompts,
                    self.tokenizer,
                    self.max_batch_tokens,
                    self.max_input_length,
                )
                for batch in batches:
                    chunk = [group_indices[it[0]] for it in batch]
                    batch_prompts = [it[1] for it in batch]
                    source_texts, generate_extra = self._prepare_batch(batch_prompts)
                    enc = self.tokenizer(
                        source_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.max_input_length,
                    ).to(self.device)
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": self.max_new_tokens,
                        "num_beams": self.num_beams,
                        "do_sample": self.do_sample,
                    }
                    gen_kwargs.update(self.extra_generate_kwargs)
                    gen_kwargs.update(generate_extra)
                    gen = self.model.generate(**enc, **gen_kwargs)
                    decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
                    for idx, text in zip(chunk, self._post_decode(decoded)):
                        out[idx] = text
        return out

    def _group_indices(self, prompts: list[str]) -> list[list[int]]:
        """Return a partition of ``range(len(prompts))`` into batchable groups.

        Default: a single group containing all indices. NLLB overrides to
        group by (src, tgt) because mutating ``tokenizer.src_lang`` is global.
        """
        return [list(range(len(prompts)))]


# ---------------------------------------------------------------------------
# NLLB-200
# ---------------------------------------------------------------------------


class NLLBTranslator(_HFSeq2SeqBase):
    """Adapter for ``facebook/nllb-200-*`` models.

    Pair with :func:`nllb_prompt`. Each prompt string is a JSON object
    ``{"src": "<NLLB lang code>", "tgt": "<NLLB lang code>", "text": "..."}``.
    """

    def __init__(self, model: str = "facebook/nllb-200-3.3B", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        # Cache (tgt code -> token id) so we don't hit ``convert_tokens_to_ids``
        # per batch.
        self._tgt_token_cache: dict[str, int] = {}

    def _tgt_token_id(self, tgt: str) -> int:
        if tgt not in self._tgt_token_cache:
            self._tgt_token_cache[tgt] = self.tokenizer.convert_tokens_to_ids(tgt)
        return self._tgt_token_cache[tgt]

    def _group_indices(self, prompts: list[str]) -> list[list[int]]:
        # Group by (src, tgt) so we mutate tokenizer.src_lang at most once per
        # group and reuse the same forced_bos_token_id within each batch.
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, p in enumerate(prompts):
            row = json.loads(p)
            groups[(row["src"], row["tgt"])].append(i)
        # Stable order: keys sorted for reproducibility.
        return [groups[k] for k in sorted(groups)]

    def _prepare_batch(self, prompts: list[str]) -> tuple[list[str], dict[str, Any]]:
        rows = [json.loads(p) for p in prompts]
        srcs = {r["src"] for r in rows}
        tgts = {r["tgt"] for r in rows}
        # _group_indices guarantees a single (src, tgt) per batch.
        assert len(srcs) == 1 and len(tgts) == 1, (
            f"NLLB batch must be homogeneous in src/tgt; got srcs={srcs}, tgts={tgts}."
        )
        src = next(iter(srcs))
        tgt = next(iter(tgts))
        self.tokenizer.src_lang = src
        return [r["text"] for r in rows], {"forced_bos_token_id": self._tgt_token_id(tgt)}


# ---------------------------------------------------------------------------
# MADLAD-400
# ---------------------------------------------------------------------------


class MadladTranslator(_HFSeq2SeqBase):
    """Adapter for ``google/madlad400-*-mt`` models.

    Pair with :func:`madlad_prompt`. Each prompt is a JSON object
    ``{"tgt": "<short code>", "text": "..."}``. The encoder input is built as
    ``"<2{tgt}> {text}"``.
    """

    def __init__(self, model: str = "google/madlad400-10b-mt", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def _prepare_batch(self, prompts: list[str]) -> tuple[list[str], dict[str, Any]]:
        rows = [json.loads(p) for p in prompts]
        source_texts = [f"<2{r['tgt']}> {r['text']}" for r in rows]
        return source_texts, {}


# ---------------------------------------------------------------------------
# Aya-101
# ---------------------------------------------------------------------------


class AyaTranslator(_HFSeq2SeqBase):
    """Adapter for ``CohereForAI/aya-101`` (mT5-XXL instruction-tuned).

    Aya consumes the prompt verbatim -- no language tokens, no forced BOS. Use
    with the default :func:`bouquet_eval.prompt.build_prompt` (or any custom
    ``PromptFn`` that renders an instruction-style string).

    At bf16 the 13B-parameter model needs ~26 GB; consider
    ``device_map="auto"`` for multi-GPU shards.
    """

    def __init__(self, model: str = "CohereForAI/aya-101", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def _prepare_batch(self, prompts: list[str]) -> tuple[list[str], dict[str, Any]]:
        return list(prompts), {}


_BOUQUET_TO_NLLB: dict[str, str] = {
    # closely related language varieties (sibling language or script change)
    "arz_Latn": "arz_Arab",
    "ben_Latn": "ben_Beng",
    "cmn_Hans": "zho_Hans",
    "cmn_Hant": "zho_Hant",
    "ekk_Latn": "est_Latn",
    "fuc_Latn": "fuv_Latn",
    "gax_Latn": "gaz_Latn",
    "gug_Latn": "grn_Latn",
    "hin_Latn": "hin_Deva",
    "kor_Kore": "kor_Hang",
    "krt_Latn": "knc_Latn",
    "kwy_Latn": "kon_Latn",
    "min_Arab": "min_Latn",
    "por_Latn_braz1246": "por_Latn",
    "quh_Latn": "quy_Latn",
    "quz_Latn": "quy_Latn",
    "sat_Olck": "sat_Beng",
    "sro_Latn": "srd_Latn",
    "tam_Latn": "tam_Taml",
    "tel_Latn": "tel_Telu",
    "urd_Latn": "urd_Arab",
    "wuu_Hans": "zho_Hans",
    # Different languages, but at least same family
    "aar_Latn": "gaz_Latn",
    "abl_Latn": "ind_Latn",
    "aiq_Arab": "prs_Arab",
    "ami_Latn": "ind_Latn",
    "ane_Latn": "fij_Latn",
    "bas_Latn": "nya_Latn",
    "bba_Latn": "kbp_Latn",
    "bft_Arab": "bod_Tibt",
    "bhb_Deva": "hin_Deva",
    "bre_Latn": "cym_Latn",
    "brh_Arab": "tel_Telu",
    "brx_Deva": "kac_Latn",
    "bsh_Arab": "hin_Deva",
    "chv_Cyrl": "tur_Latn",
    "cja_Arab": "ace_Arab",
    "ckl_Latn": "hau_Latn",
    "daq_Deva": "tel_Telu",
    "dgo_Deva": "kas_Deva",
    "diq_Latn": "kmr_Latn",
    "div_Thaa": "sin_Sinh",
    "dua_Latn": "nya_Latn",
    "enb_Latn": "luo_Latn",
    "eto_Latn": "nya_Latn",
    "ewo_Latn": "nya_Latn",
    "fry_Latn": "eng_Latn",
    "gil_Latn": "fij_Latn",
    "gkp_Latn": "bam_Latn",
    "gom_Deva": "mar_Deva",
    "guz_Latn": "kin_Latn",
    "heh_Latn": "swh_Latn",
    "irk_Latn": "gaz_Latn",
    "jmc_Latn": "swh_Latn",
    "kaa_Cyrl": "kaz_Cyrl",
    "kai_Latn": "hau_Latn",
    "khw_Arab": "hin_Deva",
    "kls_Arab": "hin_Deva",
    "kru_Deva": "tel_Telu",
    "ksf_Latn": "nya_Latn",
    "ktu_Latn": "kon_Latn",
    "kuj_Latn": "kin_Latn",
    "kxp_Arab": "guj_Gujr",
    "maf_Latn": "hau_Latn",
    "mas_Latn": "luo_Latn",
    "mey_Latn": "ary_Arab",
    "mtq_Latn": "vie_Latn",
    "pcm_Latn": "eng_Latn",
    "rob_Latn": "bug_Latn",
    "roh_Latn": "fra_Latn",
    "sgc_Latn": "luo_Latn",
    "skr_Arab": "pan_Guru",
    "sme_Latn": "hun_Latn",
    "tsg_Latn": "ceb_Latn",
    "tui_Latn": "sag_Latn",
    "ven_Latn": "zul_Latn",
    "vmw_Latn": "nya_Latn",
    "ydg_Arab": "pes_Arab",
    "zne_Latn": "sag_Latn",
    # Language "isolates" (w.r.t NLLB-200), match by regional proximity
    "agr_Latn": "quy_Latn",
    "arh_Latn": "pap_Latn",
    "arn_Latn": "grn_Latn",
    "ayz_Latn": "ceb_Latn",
    "azm_Latn": "hat_Latn",
    "azz_Latn": "hat_Latn",
    "bsk_Arab": "kas_Deva",
    "cak_Latn": "hat_Latn",
    "che_Cyrl": "kat_Geor",
    "chr_Cher": "hat_Latn",
    "crk_Cans": "hat_Latn",
    "crk_Latn": "hat_Latn",
    "cux_Latn": "hat_Latn",
    "djc_Latn": "sag_Latn",
    "dje_Latn": "mos_Latn",
    "dtm_Latn": "taq_Latn",
    "dts_Latn": "taq_Latn",
    "enl_Latn": "grn_Latn",
    "fia_Copt": "arz_Arab",
    "fvr_Latn": "dik_Latn",
    "guc_Latn": "pap_Latn",
    "gxx_Latn": "dyu_Latn",
    "hve_Latn": "hat_Latn",
    "ijc_Latn": "ibo_Latn",
    "jnj_Latn": "gaz_Latn",
    "kal_Latn": "isl_Latn",
    "kek_Latn": "hat_Latn",
    "khq_Latn": "taq_Latn",
    "knw_Latn": "tsn_Latn",
    "led_Latn": "lug_Latn",
    "lgg_Latn": "lug_Latn",
    "lir_Latn": "dyu_Latn",
    "loa_Latn": "ceb_Latn",
    "loh_Latn": "nus_Latn",
    "mam_Latn": "hat_Latn",
    "mie_Latn": "hat_Latn",
    "miq_Latn": "hat_Latn",
    "mzl_Latn": "hat_Latn",
    "naq_Latn": "tsn_Latn",
    "nhe_Latn": "hat_Latn",
    "nlv_Latn": "hat_Latn",
    "pbs_Latn": "hat_Latn",
    "quc_Latn": "hat_Latn",
    "sba_Latn": "knc_Arab",
    "sif_Latn": "dyu_Latn",
    "tda_Latn": "hau_Latn",
    "toc_Latn": "hat_Latn",
    "tpl_Latn": "hat_Latn",
    "tsz_Latn": "hat_Latn",
    "tzh_Latn": "hat_Latn",
    "wlv_Latn": "grn_Latn",
    "xuu_Latn": "sna_Latn",
    "yua_Latn": "hat_Latn",
    "zai_Latn": "hat_Latn",
}

_BOUQUET_TO_MADLAD: dict[str, str] = {
    # Same language, different code format
    "afr_Latn": "af",
    "agr_Latn": "agr",
    "amh_Ethi": "am",
    "arn_Latn": "arn",
    "arz_Arab": "arz",
    "arz_Latn": "arz",
    "asm_Beng": "as",
    "bak_Cyrl": "ba",
    "bam_Latn": "bm",
    "bas_Latn": "bas",
    "bel_Cyrl": "be",
    "ben_Beng": "bn",
    "ben_Latn": "bn_Latn",
    "bho_Deva": "bho",
    "bod_Tibt": "bo",
    "bos_Latn": "bs",
    "bre_Latn": "br",
    "brx_Deva": "brx",
    "bul_Cyrl": "bg",
    "cak_Latn": "cak",
    "cat_Latn": "ca",
    "ceb_Latn": "ceb",
    "ces_Latn": "cs",
    "che_Cyrl": "ce",
    "chr_Cher": "chr",
    "chv_Cyrl": "cv",
    "ckb_Arab": "ckb",
    "cym_Latn": "cy",
    "dan_Latn": "da",
    "deu_Latn": "de",
    "div_Thaa": "dv",
    "dje_Latn": "dje",
    "dzo_Tibt": "dz",
    "ell_Grek": "el",
    "eng_Latn": "en",
    "eus_Latn": "eu",
    "fao_Latn": "fo",
    "fin_Latn": "fi",
    "fra_Latn": "fr",
    "fry_Latn": "fy",
    "fuv_Latn": "fuv",
    "gla_Latn": "gd",
    "gle_Latn": "ga",
    "glg_Latn": "gl",
    "gom_Deva": "gom",
    "guc_Latn": "guc",
    "guj_Gujr": "gu",
    "hat_Latn": "ht",
    "hau_Latn": "ha",
    "heb_Hebr": "he",
    "hin_Deva": "hi",
    "hin_Latn": "hi_Latn",
    "hne_Deva": "hne",
    "hrv_Latn": "hr",
    "hun_Latn": "hu",
    "hye_Armn": "hy",
    "ibo_Latn": "ig",
    "ilo_Latn": "ilo",
    "ind_Latn": "id",
    "isl_Latn": "is",
    "ita_Latn": "it",
    "jav_Latn": "jv",
    "jpn_Jpan": "ja",
    "kaa_Cyrl": "kaa",
    "kac_Latn": "kac",
    "kal_Latn": "kl",
    "kan_Knda": "kn",
    "kat_Geor": "ka",
    "kaz_Cyrl": "kk",
    "kek_Latn": "kek",
    "khm_Khmr": "km",
    "kin_Latn": "rw",
    "kir_Cyrl": "ky",
    "kmb_Latn": "kmb",
    "kor_Kore": "ko",
    "ktu_Latn": "ktu",
    "lao_Laoo": "lo",
    "lij_Latn": "lij",
    "lim_Latn": "li",
    "lin_Latn": "ln",
    "lit_Latn": "lt",
    "lug_Latn": "lg",
    "mai_Deva": "mai",
    "mal_Mlym": "ml",
    "mam_Latn": "mam",
    "mar_Deva": "mr",
    "mas_Latn": "mas",
    "min_Arab": "min",
    "miq_Latn": "miq",
    "mkd_Cyrl": "mk",
    "mlt_Latn": "mt",
    "mri_Latn": "mi",
    "mya_Mymr": "my",
    "nhe_Latn": "nhe",
    "nld_Latn": "nl",
    "nno_Latn": "nn",
    "nso_Latn": "nso",
    "nus_Latn": "nus",
    "nya_Latn": "ny",
    "pan_Guru": "pa",
    "pol_Latn": "pl",
    "por_Latn_braz1246": "pt",
    "quc_Latn": "quc",
    "quh_Latn": "quh",
    "roh_Latn": "rm",
    "ron_Latn": "ro",
    "rus_Cyrl": "ru",
    "sat_Olck": "sat_Latn",
    "scn_Latn": "scn",
    "shn_Mymr": "shn",
    "sin_Sinh": "si",
    "skr_Arab": "skr",
    "slk_Latn": "sk",
    "slv_Latn": "sl",
    "sme_Latn": "se",
    "sna_Latn": "sn",
    "snd_Arab": "sd",
    "som_Latn": "so",
    "sot_Latn": "st",
    "spa_Latn": "es",
    "srp_Cyrl": "sr",
    "ssw_Latn": "ss",
    "sun_Latn": "su",
    "swe_Latn": "sv",
    "szl_Latn": "szl",
    "tam_Latn": "ta_Latn",
    "tam_Taml": "ta",
    "taq_Latn": "taq",
    "tat_Cyrl": "tt",
    "tel_Latn": "te_Latn",
    "tel_Telu": "te",
    "tgk_Cyrl": "tg",
    "tgl_Latn": "fil",
    "tha_Thai": "th",
    "tir_Ethi": "ti",
    "tsg_Latn": "tsg",
    "tsn_Latn": "tn",
    "tso_Latn": "ts",
    "tur_Latn": "tr",
    "tzh_Latn": "tzh",
    "tzm_Tfng": "tzm",
    "uig_Arab": "ug",
    "ukr_Cyrl": "uk",
    "urd_Arab": "ur",
    "urd_Latn": "ur",
    "ven_Latn": "ve",
    "vie_Latn": "vi",
    "war_Latn": "war",
    "wol_Latn": "wo",
    "wuu_Hans": "wuu",
    "xho_Latn": "xh",
    "yor_Latn": "yo",
    "yua_Latn": "yua",
    "zne_Latn": "zne",
    "zul_Latn": "zu",
    # A similar language (same macrolanguage)
    "als_Latn": "sq",
    "apc_Arab": "ar",
    "ayr_Latn": "ay",
    "azb_Arab": "az",
    "azj_Latn": "az",
    "cmn_Hans": "zh",
    "cmn_Hant": "zh_Hant",
    "crk_Cans": "cr_Latn",
    "crk_Latn": "cr_Latn",
    "dgo_Deva": "doi",
    "dik_Latn": "din",
    "diq_Latn": "zza",
    "ekk_Latn": "et",
    "enb_Latn": "niq",
    "fuc_Latn": "ff",
    "gax_Latn": "om",
    "gaz_Latn": "om",
    "gug_Latn": "gn",
    "khk_Cyrl": "mn",
    "kmr_Latn": "ku",
    "knc_Arab": "kr_Arab",
    "krt_Latn": "kr",
    "kwy_Latn": "kg",
    "lvs_Latn": "lv",
    "npi_Deva": "ne",
    "ory_Orya": "or",
    "pbt_Arab": "ps",
    "pes_Arab": "fa",
    "plt_Latn": "mg",
    "quz_Latn": "qu",
    "sgc_Latn": "niq",
    "sro_Latn": "sc",
    "swh_Latn": "sw",
    "twi_Latn": "ak",
    "uzn_Latn": "uz",
    "ydd_Hebr": "yi",
    "yue_Hant": "zh_Hant",
    "zai_Latn": "zap",
    "zsm_Latn": "ms",
    # A related language
    "aar_Latn": "om",
    "abl_Latn": "id",
    "aiq_Arab": "fa",
    "ami_Latn": "id",
    "ane_Latn": "fj",
    "arh_Latn": "gym",
    "azm_Latn": "amu",
    "azz_Latn": "nhe",
    "bba_Latn": "kbp",
    "bft_Arab": "bo",
    "bhb_Deva": "raj",
    "brh_Arab": "te",
    "bsh_Arab": "hi",
    "cja_Arab": "ace_Arab",
    "cjk_Latn": "kj",
    "ckl_Latn": "ha",
    "cux_Latn": "amu",
    "daq_Deva": "te",
    "dua_Latn": "bum",
    "eto_Latn": "bum",
    "ewo_Latn": "bum",
    "gil_Latn": "mh",
    "gkp_Latn": "bm",
    "guz_Latn": "rw",
    "heh_Latn": "sw",
    "irk_Latn": "om",
    "jmc_Latn": "sw",
    "jnj_Latn": "wal",
    "kai_Latn": "ha",
    "kam_Latn": "sw",
    "kea_Latn": "pap",
    "khq_Latn": "dje",
    "khw_Arab": "hi",
    "kls_Arab": "hi",
    "kru_Deva": "te",
    "ksf_Latn": "bum",
    "kuj_Latn": "rw",
    "kxp_Arab": "gu",
    "led_Latn": "gvl",
    "lgg_Latn": "gvl",
    "lir_Latn": "ho",
    "luo_Latn": "adh",
    "maf_Latn": "ha",
    "mey_Latn": "ar",
    "mie_Latn": "amu",
    "mos_Latn": "bim",
    "mtq_Latn": "vi",
    "nlv_Latn": "nhe",
    "pbs_Latn": "maz",
    "pcm_Latn": "kri",
    "rob_Latn": "sda",
    "sba_Latn": "gvl",
    "tda_Latn": "dje",
    "tpi_Latn": "pis",
    "tpl_Latn": "maz",
    "tui_Latn": "sg",
    "umb_Latn": "kj",
    "vmw_Latn": "mgh",
    "ydg_Arab": "fa",
    # unrelated language, best effort (regional proximity)
    "ayz_Latn": "ms",
    "bsk_Arab": "ks",
    "djc_Latn": "ar",
    "dtm_Latn": "taq",
    "dts_Latn": "taq",
    "enl_Latn": "gn",
    "fia_Copt": "ar",
    "fvr_Latn": "din",
    "gxx_Latn": "bci",
    "hve_Latn": "zap",
    "ijc_Latn": "iso",
    "knw_Latn": "kj",
    "loa_Latn": "sxn",
    "loh_Latn": "laj",
    "mzl_Latn": "zap",
    "naq_Latn": "tn",
    "sif_Latn": "dyu",
    "toc_Latn": "nhe",
    "tsz_Latn": "maz",
    "wlv_Latn": "qu",
    "xuu_Latn": "dov",
}
