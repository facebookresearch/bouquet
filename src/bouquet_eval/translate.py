# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Translation backends: vLLM (offline) and OpenAI-compatible HTTP.

Both backends expose the same minimal interface
``translate(prompts) -> list[str]``, captured by the :class:`Translator`
Protocol below. There is no abstract base class — duck typing keeps the surface
tiny and lets users plug in their own translator without subclassing anything.

Translators that want to attach per-row metadata (e.g. chain-of-thought, tool
calls) may instead return ``list[TranslationResult]``; the runner merges each
result's ``metadata`` dict into the JSONL row alongside ``mt_text``.

Custom translators are loaded from the CLI via ``--translator pkg.mod:Name``
which calls :func:`load_translator_from_spec`.
"""

from __future__ import annotations

import importlib
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    """Best-effort: seed Python / numpy / torch RNGs and ``PYTHONHASHSEED``."""
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        # CPU-only seeding. Do NOT call torch.cuda.* here: any CUDA call in
        # the parent process initializes the CUDA context and then vLLM's
        # forked EngineCore subprocess crashes with "Cannot re-initialize
        # CUDA in forked subprocess". vLLM seeds its GPU workers itself via
        # LLM(seed=...) and SamplingParams(seed=...).
        torch.manual_seed(seed)
    except ImportError:
        pass


@dataclass
class TranslationResult:
    """One translated row, optionally with extra columns to emit alongside ``mt_text``.

    Translators that only produce a translation can keep returning bare strings
    from :meth:`Translator.translate`. Translators that also want to surface
    per-row signals (e.g. Harmony's analysis-channel chain-of-thought, tool
    calls, log-probs) return :class:`TranslationResult` instead; the runner
    merges each result's ``metadata`` into the output JSONL row.
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Translator(Protocol):
    """Public extension point: any object with this method works as a translator.

    Implementations must:

    - Accept a list of prompt strings (the rendered user message for each row).
    - Return a list of the same length and order. Each element is either a
      translation string or a :class:`TranslationResult` carrying the
      translation plus a per-row metadata dict.

    System prompts, sampling parameters, parallelism, etc. are the
    implementation's concern. ``bouquet-eval`` only ever calls ``translate``.
    """

    def translate(
        self, prompts: list[str]
    ) -> list[str] | list[TranslationResult]:  # pragma: no cover - protocol
        ...


def _import_attr(spec: str) -> Any:
    """Import ``package.module:Name`` and return the named attribute (uncalled)."""
    if ":" not in spec:
        raise ValueError(f"Spec must be 'package.module:Name', got {spec!r}.")
    module_path, name = spec.split(":", 1)
    return getattr(importlib.import_module(module_path), name)


def load_translator_from_spec(spec: str, kwargs: dict[str, Any] | None = None) -> Translator:
    """Import ``pkg.module:Name`` and call it with ``**kwargs``.

    The named attribute may be a class or any callable; it must return an object
    that satisfies the :class:`Translator` Protocol. Raises ``ValueError`` if the
    spec is malformed and the standard ``ImportError`` / ``AttributeError`` if
    the module or attribute can't be found.
    """
    factory = _import_attr(spec)
    obj = factory(**(kwargs or {}))
    if not hasattr(obj, "translate"):
        raise TypeError(f"Object returned by {spec!r} has no .translate(prompts) method.")
    return obj


class VllmChatTranslator:
    """Single-node, in-process vLLM chat translator (greedy by default).

    Determinism: we always forward ``seed`` to ``LLM(...)`` (not only to
    ``SamplingParams``) and call :func:`seed_everything`. With
    ``deterministic=True`` we additionally turn off prefix caching, CUDA
    graphs, chunked prefill and the custom NCCL all-reduce — see the
    deterministic block below for the rationale per flag. Override or
    extend any of these via ``extra_llm_args``.
    """

    def __init__(
        self,
        model: str,
        tokenizer: str | None = None,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        gpu_memory_utilization: float = 0.9,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        system_prompt: str = "",
        n_retries: int = 3,
        initial_backoff: float = 10.0,
        deterministic: bool = False,
        extra_llm_args: dict | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> None:
        # Disable JIT-compiled backends if nvcc is not available — FlashInfer
        # and DeepGEMM require the CUDA toolkit to compile kernels at runtime.
        # vLLM gracefully falls back to PyTorch/Triton paths.
        import shutil

        if not shutil.which("nvcc"):
            if "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ:
                logger.warning("nvcc not found; disabling FlashInfer sampler")
                os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            if "VLLM_USE_DEEP_GEMM" not in os.environ:
                logger.warning("nvcc not found; disabling DeepGEMM kernels")
                os.environ["VLLM_USE_DEEP_GEMM"] = "0"

        from vllm import LLM, SamplingParams  # heavy import, lazy

        # Seed Python/numpy/torch up-front, before vLLM does any kernel
        # compilation / weight initialization that might consume RNG state.
        seed_everything(seed)

        self._SamplingParams = SamplingParams
        self.system_prompt = system_prompt
        # Forwarded verbatim to ``LLM.chat(...)`` -> ``apply_chat_template``.
        # Use this to flip model-specific template switches, e.g. Qwen3's
        # ``{"enable_thinking": False}`` to disable reasoning output.
        self.chat_template_kwargs = chat_template_kwargs
        if dtype not in {"auto", "half", "float16", "bfloat16", "float", "float32"}:
            dtype = "auto"
        kwargs: dict[str, Any] = dict(
            tokenizer=tokenizer,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            # Forward the seed to the engine itself (lm-eval does the same in
            # lm_eval/models/vllm_causallms.py). SamplingParams.seed alone does
            # not cover engine-level RNG.
            seed=int(seed),
        )
        if deterministic:
            # Trade throughput for run-to-run reproducibility under greedy
            # decoding. (``disable_async_output_proc`` was a V0-only flag and
            # is rejected by EngineArgs in the V1 engine used in vLLM 0.20.x.)
            kwargs.setdefault(
                "enable_prefix_caching", False
            )  # cached vs recomputed prefix attention
            kwargs.setdefault("enforce_eager", True)  # skip CUDA-graph capture/replay
            kwargs.setdefault("enable_chunked_prefill", False)  # fixed attention reduction order
            kwargs.setdefault(
                "disable_custom_all_reduce", True
            )  # TP>1: deterministic NCCL all-reduce
        if extra_llm_args:
            kwargs.update(extra_llm_args)

        # Retry init to mitigate transient triton/HF-cache races.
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

        self.sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def translate(self, prompts: list[str]) -> list[str]:
        conversations = []
        for p in prompts:
            msgs: list[dict] = []
            if self.system_prompt:
                msgs.append({"role": "system", "content": self.system_prompt})
            msgs.append({"role": "user", "content": p})
            conversations.append(msgs)
        chat_kwargs: dict[str, Any] = {
            "sampling_params": self.sampling_params,
            "use_tqdm": False,
        }
        if self.chat_template_kwargs:
            chat_kwargs["chat_template_kwargs"] = self.chat_template_kwargs
        outputs = self.llm.chat(conversations, **chat_kwargs)
        return [o.outputs[0].text.strip() for o in outputs]


class OpenAIChatTranslator:
    """Translates via any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        system_prompt: str = "",
        concurrency: int = 16,
        max_retries: int = 5,
        timeout: float = 120.0,
    ) -> None:
        from openai import OpenAI  # lazy import

        if api_key is None:
            api_key = os.environ.get(api_key_env, "EMPTY")
        self.client = OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries
        )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.system_prompt = system_prompt
        self.concurrency = concurrency

    def _one(self, prompt: str) -> str:
        msgs: list[dict] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": prompt})
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=msgs,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=self.seed,
        )
        return (resp.choices[0].message.content or "").strip()

    def translate(self, prompts: list[str]) -> list[str]:
        out: list[str | None] = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as pool:
            futures = {pool.submit(self._one, p): i for i, p in enumerate(prompts)}
            for fut in as_completed(futures):
                i = futures[fut]
                out[i] = fut.result()
        return [o or "" for o in out]


def make_translator(backend: str, system_prompt: str = "", **kwargs) -> Any:
    """Construct a translator by backend name."""
    if backend == "vllm":
        return VllmChatTranslator(system_prompt=system_prompt, **kwargs)
    if backend == "openai":
        return OpenAIChatTranslator(system_prompt=system_prompt, **kwargs)
    raise ValueError(f"Unknown backend {backend!r}; expected 'vllm' or 'openai'.")
