# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""vLLM translator for GPT-OSS models using OpenAI Harmony chat encoding.

GPT-OSS (``openai/gpt-oss-{20,120}b``) uses Harmony as its native chat format:
the prompt is rendered through ``openai_harmony.HarmonyEncoding`` (which inserts
``<|start|>``/``<|channel|>``/``<|message|>`` special tokens) and the model
emits multiple channels (``analysis`` for chain-of-thought, ``commentary``,
``final`` for the user-facing answer). Standard tokenizer decoding strips the
special tokens, leaving the bare channel literals ("analysis", "assistantfinal")
glued together with the analysis text and the final answer — which corrupts
``mt_text`` and breaks scoring.

This translator handles all three Harmony specifics:

1. **Prompt encoding** — builds a ``Conversation`` with optional system
   (``model_identity``, ``reasoning_effort``) and the user turn, then renders
   via ``enc.render_conversation_for_completion(..., Role.ASSISTANT)`` to get
   the exact token IDs the model expects.
2. **Sampling stop tokens** — passes ``enc.stop_tokens_for_assistant_actions()``
   to ``SamplingParams.stop_token_ids`` so generation halts at the end of an
   assistant turn rather than only on the tokenizer EOS.
3. **Output parsing** — feeds the raw generated token IDs to
   ``enc.parse_messages_from_completion_tokens(..., role=Role.ASSISTANT)`` and
   returns only the ``final``-channel text.

Use from the CLI via the ``--translator`` extension point::

    bouquet-eval run \\
        --translator bouquet_eval.translators.vllm_harmony:HarmonyVllmTranslator \\
        --translator-kwargs '{"model":"openai/gpt-oss-120b","reasoning_level":"low"}' \\
        --all --output-dir runs/gpt-oss-120b/

Requires the ``openai`` extra (``pip install bouquet-eval[openai]``) for the
``openai-harmony`` dependency.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import time
from typing import Any

from bouquet_eval.translate import TranslationResult, seed_everything

logger = logging.getLogger(__name__)


_REASONING_EFFORTS = {"low", "medium", "high"}


class HarmonyVllmTranslator:
    """Single-node, in-process vLLM translator for GPT-OSS with Harmony I/O.

    Mirrors :class:`bouquet_eval.translate.VllmChatTranslator` in its
    constructor shape and vLLM init behaviour (nvcc detection, seed handling,
    deterministic kwargs, retry-on-transient-failure), but swaps the chat
    template + raw-text decoding for Harmony-based encode/decode.

    Args:
        model: HuggingFace repo id, e.g. ``"openai/gpt-oss-120b"``.
        reasoning_level: One of ``"low"``, ``"medium"``, ``"high"`` — written
            into the Harmony system message's ``reasoning_effort`` field.
            Defaults to ``"low"`` for MT (translation doesn't need deep CoT,
            and higher levels burn the ``max_tokens`` budget on analysis).
        harmony_encoding_name: Encoding identifier; only ``"HarmonyGptOss"``
            exists today.
        max_tokens: Output token cap. Defaults to 2048: GPT-OSS at any
            reasoning level emits a non-trivial analysis channel before the
            final answer, so the 1024 default of the chat translator is too
            tight even at ``low`` and would truncate ``final``.
        system_prompt: Sets ``SystemContent.model_identity``. Empty by default;
            the Harmony default identity already instructs the model to behave
            as a helpful assistant.
        deterministic: Same trade-offs as the chat translator — disables
            prefix caching, CUDA graphs, chunked prefill, and the custom NCCL
            all-reduce in exchange for run-to-run reproducibility.
        extra_llm_args: Forwarded verbatim to ``vllm.LLM(...)``; wins over the
            defaults this class sets.
    """

    def __init__(
        self,
        model: str,
        tokenizer: str | None = None,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        gpu_memory_utilization: float = 0.9,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        system_prompt: str = "",
        reasoning_level: str = "low",
        harmony_encoding_name: str = "HarmonyGptOss",
        n_retries: int = 3,
        initial_backoff: float = 10.0,
        deterministic: bool = False,
        extra_llm_args: dict | None = None,
    ) -> None:
        if not shutil.which("nvcc"):
            if "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ:
                logger.warning("nvcc not found; disabling FlashInfer sampler")
                os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            if "VLLM_USE_DEEP_GEMM" not in os.environ:
                logger.warning("nvcc not found; disabling DeepGEMM kernels")
                os.environ["VLLM_USE_DEEP_GEMM"] = "0"

        from openai_harmony import HarmonyEncodingName, load_harmony_encoding
        from vllm import LLM, SamplingParams

        seed_everything(seed)

        self._SamplingParams = SamplingParams
        self.system_prompt = system_prompt

        level = (reasoning_level or "").lower()
        if level and level not in _REASONING_EFFORTS:
            raise ValueError(
                f"reasoning_level must be one of {sorted(_REASONING_EFFORTS)} or empty, "
                f"got {reasoning_level!r}."
            )
        self.reasoning_level = level

        self.harmony_enc = load_harmony_encoding(HarmonyEncodingName(harmony_encoding_name))
        self._stop_token_ids = list(self.harmony_enc.stop_tokens_for_assistant_actions())

        if dtype not in {"auto", "half", "float16", "bfloat16", "float", "float32"}:
            dtype = "auto"
        kwargs: dict[str, Any] = dict(
            tokenizer=tokenizer,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            seed=int(seed),
        )
        if deterministic:
            kwargs.setdefault("enable_prefix_caching", False)
            kwargs.setdefault("enforce_eager", True)
            kwargs.setdefault("enable_chunked_prefill", False)
            kwargs.setdefault("disable_custom_all_reduce", True)
        if extra_llm_args:
            kwargs.update(extra_llm_args)

        for attempt in range(n_retries + 1):
            try:
                self.llm = LLM(model=model, **kwargs)
                break
            except (OSError, FileNotFoundError, RuntimeError) as e:
                msg = str(e)
                transient = (
                    "Stale file handle" in msg
                    or "triton_cache" in msg
                    or "Engine core initialization failed" in msg
                )
                if attempt >= n_retries or not transient:
                    raise
                logger.warning(
                    "vLLM init failed (attempt %d/%d), retrying: %s",
                    attempt + 1,
                    n_retries,
                    msg[:300],
                )
                time.sleep(initial_backoff * (0.5 + random.random()) * 2 ** (1 + attempt))

        # Tokenizer is used only as a fallback if Harmony parsing fails.
        self._tokenizer = self.llm.get_tokenizer()

        self.sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop_token_ids=self._stop_token_ids,
        )

    def _encode(self, prompt: str) -> list[int]:
        from openai_harmony import (
            Conversation,
            Message,
            ReasoningEffort,
            Role,
            SystemContent,
        )

        sys_content = SystemContent.new()
        if self.system_prompt:
            sys_content = sys_content.with_model_identity(self.system_prompt)
        if self.reasoning_level:
            sys_content = sys_content.with_reasoning_effort(
                ReasoningEffort[self.reasoning_level.upper()]
            )
        msgs = [
            Message.from_role_and_content(Role.SYSTEM, sys_content),
            Message.from_role_and_content(Role.USER, prompt),
        ]
        convo = Conversation.from_messages(msgs)
        return self.harmony_enc.render_conversation_for_completion(convo, Role.ASSISTANT)

    def _decode_one(self, token_ids: list[int]) -> tuple[str, str]:
        """Return ``(final_text, analysis_text)`` for one assistant completion.

        ``analysis_text`` is the concatenation of all ``analysis``-channel
        message contents — i.e. the model's chain-of-thought. Empty when the
        model produced no analysis (e.g. at very low reasoning effort) or when
        Harmony parsing fell back to raw decoding.
        """
        from openai_harmony import Role

        try:
            entries = self.harmony_enc.parse_messages_from_completion_tokens(
                list(token_ids), role=Role.ASSISTANT
            )
        except Exception:
            return (
                self._tokenizer.decode(list(token_ids), skip_special_tokens=True).strip(),
                "",
            )

        final_entries = [e for e in entries if getattr(e, "channel", "") == "final"]
        analysis_entries = [e for e in entries if getattr(e, "channel", "") == "analysis"]

        if not final_entries and not analysis_entries:
            return (
                self._tokenizer.decode(list(token_ids), skip_special_tokens=True).strip(),
                "",
            )

        # If there's no final channel, the analysis text is the best we have for mt_text.
        if not final_entries:
            analysis_text = self._extract_text(analysis_entries)
            return analysis_text, analysis_text

        return self._extract_text(final_entries), self._extract_text(analysis_entries)

    @staticmethod
    def _extract_text(entries: list) -> str:
        texts: list[str] = []
        for entry in entries:
            content = getattr(entry, "content", None)
            if not content:
                continue
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for piece in content:
                    text = getattr(piece, "text", None)
                    if text:
                        texts.append(text)
        return "\n".join(texts).strip()

    def translate(self, prompts: list[str]) -> list[TranslationResult]:
        """Translate ``prompts`` and attach Harmony's analysis text as ``reasoning``.

        Returns one :class:`TranslationResult` per prompt. The runner merges
        ``metadata`` into the JSONL row, so the resulting file gains a
        ``reasoning`` column alongside ``mt_text``.
        """
        token_id_batches = [self._encode(p) for p in prompts]
        requests = [{"prompt_token_ids": ids} for ids in token_id_batches]
        outputs = self.llm.generate(
            requests,
            sampling_params=self.sampling_params,
            use_tqdm=False,
        )
        results: list[TranslationResult] = []
        for o in outputs:
            final_text, analysis_text = self._decode_one(list(o.outputs[0].token_ids))
            results.append(TranslationResult(text=final_text, metadata={"reasoning": analysis_text}))
        return results
