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

    Reasoning models: set ``reasoning_parser`` to any vLLM parser name (e.g.
    ``"qwen3"``, ``"muse_glimmer"``; see
    ``ReasoningParserManager.list_registered()``). :meth:`translate` then returns
    :class:`TranslationResult` with the chain-of-thought in
    ``metadata["reasoning"]`` and only the answer in ``text``; ``skip_special_tokens``
    is forced off so framing-token parsers (Harmony/ATEM) work. Tune the reasoning
    budget via ``chat_template_kwargs`` (e.g. ``{"reasoning_strength": "low"}``).
    Left unset, behaviour is unchanged (plain strings, default decoding).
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
        reasoning_parser: str | None = None,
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

        # Tokenizer feeds the reasoning parser and the decode fallback.
        self._tokenizer = self.llm.get_tokenizer()

        # Optional reasoning parser, loaded from vLLM's registry so any
        # registered parser works without model-specific code.
        self._reasoning_parser = None
        self._parser_request = None
        skip_special_tokens = True
        if reasoning_parser is not None:
            from vllm.reasoning import ReasoningParserManager

            try:
                parser_cls = ReasoningParserManager.get_reasoning_parser(reasoning_parser)
            except KeyError as exc:
                raise ValueError(
                    f"Unknown vLLM reasoning parser {reasoning_parser!r}. Available: "
                    f"{ReasoningParserManager.list_registered()}"
                ) from exc
            self._reasoning_parser = parser_cls(self._tokenizer)
            self._parser_request = self._make_parser_request()
            # Framing-token parsers (Harmony/ATEM) need the special tokens kept.
            skip_special_tokens = False

        self.sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            skip_special_tokens=skip_special_tokens,
        )

    def _make_parser_request(self) -> Any:
        """A minimal ``ChatCompletionRequest`` for the parser (most ignore it)."""
        for module_path in (
            "vllm.entrypoints.openai.chat_completion.protocol",
            "vllm.entrypoints.openai.protocol",
        ):
            try:
                mod = importlib.import_module(module_path)
                return mod.ChatCompletionRequest(model="offline", messages=[])
            except Exception:  # pragma: no cover - defensive across vLLM versions
                continue
        logger.warning("Could not build a ChatCompletionRequest; parser gets request=None.")
        return None

    def _split_reasoning(self, text: str) -> tuple[str, str]:
        """Return ``(answer, reasoning)``, falling back to the raw text on failure
        or empty content (e.g. truncation) so answers are never dropped."""
        assert self._reasoning_parser is not None
        try:
            reasoning, content = self._reasoning_parser.extract_reasoning(
                text, self._parser_request
            )
        except Exception as exc:
            logger.warning("reasoning parser failed: %s", exc)
            return text, ""
        return (content or text).strip(), (reasoning or "").strip()

    def translate(self, prompts: list[str]) -> list[str] | list[TranslationResult]:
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
        if self._reasoning_parser is None:
            return [o.outputs[0].text.strip() for o in outputs]
        results: list[TranslationResult] = []
        for o in outputs:
            final_text, reasoning_text = self._split_reasoning(o.outputs[0].text)
            results.append(
                TranslationResult(text=final_text, metadata={"reasoning": reasoning_text})
            )
        return results


class OpenAIChatTranslator:
    """Translates via any OpenAI-compatible /v1/chat/completions endpoint.

    Set ``api="responses"`` to call /v1/responses instead. There the system
    prompt is sent as ``instructions`` and ``max_tokens`` as
    ``max_output_tokens``. The Responses API has no ``seed`` parameter, so
    ``seed`` is not sent (pass it via ``extra_body`` if your server accepts it).

    ``show_progress`` enables a request-level bar for each ``translate`` call.
    It defaults to false to avoid duplicating the runner's progress display.

    ``max_initial_failures`` sends the first prompts of each batch one at a
    time until one returns a non-empty translation, and raises if all of them
    fail, so a misconfigured model or endpoint aborts before the whole batch is
    submitted at full concurrency. Startup prompts that failed before the first
    success are resubmitted with the rest of the batch. None disables the check.
    """

    APIS = ("chat_completions", "responses")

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
        extra_body: dict | None = None,
        show_progress: bool = False,
        api: str = "chat_completions",
        max_initial_failures: int | None = 3,
    ) -> None:
        from openai import OpenAI  # lazy import

        if api not in self.APIS:
            raise ValueError(f"Unknown api {api!r}; expected one of {self.APIS}.")
        if max_initial_failures is not None and (
            isinstance(max_initial_failures, bool)
            or not isinstance(max_initial_failures, int)
            or max_initial_failures < 1
        ):
            raise ValueError("max_initial_failures must be a positive integer or None.")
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
        self.extra_body = extra_body
        self.show_progress = show_progress
        self.api = api
        self.max_initial_failures = max_initial_failures

    def _one(self, prompt: str) -> str:
        if self.api == "responses":
            return self._one_responses(prompt)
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
            extra_body=self.extra_body,
        )
        return (resp.choices[0].message.content or "").strip()

    def _one_responses(self, prompt: str) -> str:
        kwargs: dict[str, Any] = {}
        if self.system_prompt:
            kwargs["instructions"] = self.system_prompt
        resp = self.client.responses.create(
            model=self.model,
            input=prompt,
            max_output_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            extra_body=self.extra_body,
            **kwargs,
        )
        return (resp.output_text or "").strip()

    def _startup_check(self, prompts: list[str], out: list[str | None], progress: Any) -> list[int]:
        """Translate the first prompts sequentially until one succeeds.

        Stores the successful translation in ``out`` and returns the indices
        still to translate (including the failed startup prompts). Raises if
        every startup request fails or returns an empty translation.
        """
        assert self.max_initial_failures is not None
        errors: list[Exception] = []
        for i, prompt in enumerate(prompts[: self.max_initial_failures]):
            try:
                text = self._one(prompt)
                if not text:
                    raise ValueError("OpenAI API returned an empty translation during startup.")
            except Exception as error:
                logger.warning("Startup request %d failed: %s: %s", i, type(error).__name__, error)
                errors.append(error)
                continue
            out[i] = text
            progress.update(1)
            return [j for j in range(len(prompts)) if j != i]
        first_error = errors[0]
        raise RuntimeError(
            f"OpenAI API startup failed for model {self.model!r}: all {len(errors)} initial "
            f"requests failed. Aborting batch of {len(prompts)} prompts before full concurrency. "
            f"First failure: {type(first_error).__name__}: {first_error}. Check the model and "
            "request settings; set max_initial_failures=None to disable the startup check."
        ) from first_error

    def translate(self, prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        from tqdm.auto import tqdm

        out: list[str | None] = [None] * len(prompts)
        with tqdm(total=len(prompts), desc="requests", disable=not self.show_progress) as progress:
            pending = list(range(len(prompts)))
            if self.max_initial_failures is not None:
                pending = self._startup_check(prompts, out, progress)
            with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as pool:
                futures = {pool.submit(self._one, prompts[i]): i for i in pending}
                for fut in as_completed(futures):
                    try:
                        out[futures[fut]] = fut.result()
                    finally:
                        progress.update(1)
        return [o or "" for o in out]


def make_translator(backend: str, system_prompt: str = "", **kwargs) -> Any:
    """Construct a translator by backend name."""
    if backend == "vllm":
        return VllmChatTranslator(system_prompt=system_prompt, **kwargs)
    if backend == "openai":
        return OpenAIChatTranslator(system_prompt=system_prompt, **kwargs)
    raise ValueError(f"Unknown backend {backend!r}; expected 'vllm' or 'openai'.")
