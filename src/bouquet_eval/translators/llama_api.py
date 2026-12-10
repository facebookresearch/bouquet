# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Self-contained native Llama API engine and opt-in translation adapter.

Install the ``llama`` extra and load the translator with
``--translator bouquet_eval.translators.llama_api:LlamaApiTranslator``.
API dependencies are imported only when constructing an engine. No internal
packages are required. A sequential startup check aborts entirely failing
batches before full concurrency. Later failures produce empty strings with a
warning, preserving input order and batch length.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def get_api_key() -> str:
    """Read LLAMA_API_KEY, falling back to the user's Llama API key file."""
    key = os.environ.get("LLAMA_API_KEY")
    if key is None:
        key_file = Path.home() / ".llama_api_key"
        if key_file.is_file():
            key = key_file.read_text(encoding="utf-8")
    if key is None or not key.strip():
        raise ValueError(
            "Llama API key not found or empty. Set LLAMA_API_KEY or create "
            "the .llama_api_key file in your home directory."
        )
    return key.strip()


@dataclass
class LlamaApiConfig:
    """Native API settings; None omits a sampling parameter from the request.

    ``max_retries`` is the total attempt budget, including the initial request.
    ``timeout`` bounds each conversation's generation and retry backoff after
    it acquires a concurrency slot; waiting for a slot does not count against it.
    ``max_initial_failures`` limits sequential startup checks before full
    concurrency; None disables the check.
    """

    model_name: str
    temperature: float | None = 0.0
    top_k: int | None = 0
    top_p: float | None = None
    max_tokens: int | None = 4096
    timeout: float = 3600.0
    max_retries: int = 10
    max_concurrency: int = 10
    show_progress: bool = True
    max_initial_failures: int | None = 3

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("concurrency must be at least 1.")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1 (the initial attempt).")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive.")
        if self.max_initial_failures is not None and (
            isinstance(self.max_initial_failures, bool)
            or not isinstance(self.max_initial_failures, int)
            or self.max_initial_failures < 1
        ):
            raise ValueError("max_initial_failures must be a positive integer or None.")


class LlamaApiEngine:
    """Run chat conversations with bounded concurrency and transient retries.

    The async method and synchronous wrapper both return one response string
    per conversation after a successful startup check. An entirely failing
    startup raises; later request failures become empty strings with a warning.
    Configuration, missing keys, and client initialization errors also propagate.
    """

    def __init__(self, config: LlamaApiConfig) -> None:
        try:
            import httpcore
            from llama_api_client import (
                APIConnectionError,
                APITimeoutError,
                AsyncLlamaAPIClient,
                InternalServerError,
                RateLimitError,
            )
            from tenacity import (
                before_sleep_log,
                retry,
                retry_if_exception_type,
                stop_after_attempt,
                wait_random_exponential,
            )
        except ModuleNotFoundError as exc:
            raise ImportError(
                "The native Llama API backend requires the llama extra; "
                "install 'bouquet-eval[llama]'. "
                f"Missing module: {exc.name!r}."
            ) from exc

        self.config = config
        self.api_key = get_api_key()
        self._client_class = AsyncLlamaAPIClient
        self._completion_with_retry = retry(
            retry=retry_if_exception_type(
                (
                    RateLimitError,
                    APITimeoutError,
                    APIConnectionError,
                    InternalServerError,
                    httpcore.ReadError,
                    httpcore.ReadTimeout,
                )
            ),
            stop=stop_after_attempt(config.max_retries),
            wait=wait_random_exponential(multiplier=1, max=60),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )(self._create_completion)

    async def _create_completion(self, client: Any, conversation: list[dict[str, str]]) -> Any:
        sampling = {
            "temperature": self.config.temperature,
            "top_k": self.config.top_k,
            "top_p": self.config.top_p,
            "max_completion_tokens": self.config.max_tokens,
        }
        return await client.chat.completions.create(
            model=self.config.model_name,
            messages=conversation,
            **{name: value for name, value in sampling.items() if value is not None},
        )

    async def _run_single(
        self,
        client: Any,
        semaphore: asyncio.Semaphore,
        conversation: list[dict[str, str]],
        progress: Any,
    ) -> str:
        async with semaphore:
            try:
                response = await asyncio.wait_for(
                    self._completion_with_retry(client, conversation), self.config.timeout
                )
                content = response.completion_message.content
                text = content if isinstance(content, str) else getattr(content, "text", None)
                if not isinstance(text, str):
                    raise ValueError("Llama API response did not contain text.")
                return text
            finally:
                progress.update(1)

    async def run_async(self, conversations: list[list[dict[str, str]]]) -> list[str]:
        """Generate all responses, keeping the client open until requests finish."""
        if not conversations:
            return []

        from tqdm.auto import tqdm

        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        # Tenacity owns the retry budget; disable the SDK's additional retries.
        async with self._client_class(
            api_key=self.api_key, timeout=self.config.timeout, max_retries=0
        ) as client:
            with tqdm(total=len(conversations), disable=not self.config.show_progress) as progress:
                results = []
                if self.config.max_initial_failures is not None:
                    # Validate real inputs before submitting the concurrent suffix.
                    for conversation in conversations[: self.config.max_initial_failures]:
                        try:
                            text = await self._run_single(client, semaphore, conversation, progress)
                            if not text.strip():
                                raise ValueError(
                                    "Llama API returned an empty translation during startup."
                                )
                        except Exception as error:
                            results.append(error)
                        else:
                            results.append(text)
                            break
                    else:
                        first_error = results[0]
                        raise RuntimeError(
                            f"Llama API startup failed for model {self.config.model_name!r}: "
                            f"all {len(results)} initial requests failed. Aborting batch of "
                            f"{len(conversations)} conversations before full concurrency. "
                            f"First failure: {type(first_error).__name__}: {first_error}. "
                            "Check the model and request settings; set max_initial_failures=None "
                            "to disable the startup check."
                        ) from first_error
                results.extend(
                    await asyncio.gather(
                        *(
                            self._run_single(client, semaphore, conversation, progress)
                            for conversation in conversations[len(results) :]
                        ),
                        return_exceptions=True,
                    )
                )

        failures = [
            (index, result) for index, result in enumerate(results) if isinstance(result, Exception)
        ]
        if failures:
            index, error = failures[0]
            logger.warning(
                "%d/%d conversations failed; replacing with empty strings. "
                "First failure at index %d: %s",
                len(failures),
                len(conversations),
                index,
                error,
            )
        return [result if isinstance(result, str) else "" for result in results]

    def run(self, conversations: list[list[dict[str, str]]]) -> list[str]:
        """Synchronous generation, including inside a notebook's event loop."""
        if not conversations:
            return []
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.run_async(conversations))

        import nest_asyncio

        nest_asyncio.apply(loop)
        return loop.run_until_complete(self.run_async(conversations))


class LlamaApiTranslator:
    """Adapt rendered bouquet prompts to the native Llama API engine.

    Pass settings through ``--translator-kwargs``; built-in backend flags are
    not forwarded to custom translators. The engine's per-batch progress bar
    is disabled by default because bouquet has its own progress bar.
    """

    def __init__(
        self,
        model: str,
        system_prompt: str = "",
        temperature: float | None = 0.0,
        top_p: float | None = None,
        top_k: int | None = 0,
        max_tokens: int | None = 4096,
        concurrency: int = 10,
        max_retries: int = 10,
        timeout: float = 3600.0,
        show_progress: bool = False,
        max_initial_failures: int | None = 3,
    ) -> None:
        config = LlamaApiConfig(
            model_name=model,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            max_concurrency=concurrency,
            max_retries=max_retries,
            timeout=timeout,
            show_progress=show_progress,
            max_initial_failures=max_initial_failures,
        )
        self.system_prompt = system_prompt
        self._engine = LlamaApiEngine(config)

    def translate(self, prompts: list[str]) -> list[str]:
        """Return one stripped translation per prompt, in input order."""
        if not prompts:
            return []

        conversations = []
        for prompt in prompts:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            conversations.append(messages)

        return [text.strip() for text in self._engine.run(conversations)]


def _optional_float(value: str) -> float | None:
    return None if value.lower() in {"none", "null"} else float(value)


def _optional_int(value: str) -> int | None:
    return None if value.lower() in {"none", "null"} else int(value)


def main(argv: list[str] | None = None) -> int:
    """Smoke-test a model/parameter combination with one translation request."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Smoke-test a native Llama API model by translating one sentence."
    )
    parser.add_argument("--model", required=True, help="Native Llama API model ID.")
    parser.add_argument("--text", default="Hello, how are you?", help="Sentence to translate.")
    parser.add_argument("--src-lang", default="eng_Latn", help="Source language code or name.")
    parser.add_argument("--tgt-lang", default="fra_Latn", help="Target language code or name.")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--temperature", type=_optional_float, default=0.0)
    parser.add_argument("--top-p", type=_optional_float, default=None)
    parser.add_argument("--top-k", type=_optional_int, default=0)
    parser.add_argument("--max-tokens", type=_optional_int, default=4096)
    parser.add_argument("--max-retries", type=int, default=1, help="Total attempts (default: 1).")
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Timeout in seconds (default: 60)."
    )
    parser.add_argument(
        "--max-initial-failures",
        type=_optional_int,
        default=3,
        help="Abort after this many failed startup inputs; none disables the check (default: 3).",
    )
    parser.epilog = "Use 'none' or 'null' for sampling settings to omit them from the API request."
    args = parser.parse_args(argv)
    if not args.text.strip():
        parser.error("--text must contain a non-empty sentence.")

    from bouquet_eval.prompt import build_prompt

    try:
        translator = LlamaApiTranslator(
            model=args.model,
            system_prompt=args.system_prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            max_retries=args.max_retries,
            timeout=args.timeout,
            concurrency=1,
            show_progress=False,
            max_initial_failures=args.max_initial_failures,
        )
        translation = translator.translate([build_prompt(args.src_lang, args.tgt_lang, args.text)])[
            0
        ]
    except Exception as exc:
        print(f"Llama API smoke test failed: {exc}", file=sys.stderr)
        return 1
    if not translation:
        print("Llama API smoke test returned an empty translation.", file=sys.stderr)
        return 1
    print(translation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
