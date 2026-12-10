# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Public translation runner — drives a :class:`Translator` over BOUQuET directions.

Programmatic users can build their own translator and call :func:`run_translation`
directly, bypassing the CLI entirely::

    from bouquet_eval import run_translation, Translator
    from bouquet_eval.data import select_directions

    class MyTranslator:
        def translate(self, prompts: list[str]) -> list[str]:
            ...  # bare strings, or list[TranslationResult] for extra columns

    run_translation(
        translator=MyTranslator(),
        directions=select_directions(src_filter=["eng_Latn"]),
        output_dir="runs/mine/",
    )

The same atomic-write + resume guarantees as the CLI apply: an interrupted run
never leaves a partial output file, and a re-run skips directions whose JSONL is
already complete.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from bouquet_eval.data import DEFAULT_CONFIG

if TYPE_CHECKING:
    from bouquet_eval.datasets import DatasetAdapter
    from bouquet_eval.prompt import PromptFn
    from bouquet_eval.translate import Translator

logger = logging.getLogger(__name__)


def adapter_translation_complete(path, pairs, src, tgt, dataset: DatasetAdapter) -> bool:
    """Strict resume validation for external data; adding new directions is safe."""
    from bouquet_eval.data import SAMPLED_CONFIGS
    from bouquet_eval.io import is_complete, read_jsonl

    if not is_complete(path):
        return False
    rows = read_jsonl(path)
    identity = dataset.metadata()
    valid = len(rows) == len(pairs)
    if valid:
        for row, pair in zip(rows, pairs, strict=True):
            expected = {
                "src_lang": src,
                "tgt_lang": tgt,
                "src_text": pair.src_text,
                "ref_text": pair.tgt_text,
                "uniq_id": pair.uniq_id,
                "dataset_id": identity["name"],
                "dataset_split": identity["split"],
            }
            # Older full-benchmark adapter outputs predate config provenance.
            if identity.get("config") in SAMPLED_CONFIGS or "dataset_config" in row:
                expected["dataset_config"] = identity.get("config")
            if any(row.get(k) != v for k, v in expected.items()):
                valid = False
                break
    if not valid:
        raise ValueError(
            f"Existing translations at {path} do not match the dataset/split/limit. "
            "Use a separate output directory; outputs were not overwritten."
        )
    return True


def run_translation(
    translator: Translator,
    directions: Iterable[tuple[str, str]],
    output_dir: str | Path,
    limit: int | None = None,
    progress: bool = True,
    prompt_fn: PromptFn | None = None,
    config: str = DEFAULT_CONFIG,
    dataset: DatasetAdapter | None = None,
    batch_directions: bool = False,
) -> list[tuple[str, str]]:
    """Translate the given directions and write per-direction JSONL files.

    ``config`` selects the full or sampled BOUQuET benchmark configuration.
    ``batch_directions`` pools unfinished directions into one translator call;
    backends still control actual inference batches and concurrency. Direction
    files are checkpointed only after that call returns successfully.
    Each source text is translated intact. Use separate output directories for
    different configs; resume identifies existing output by direction only.

    Resumable: directions whose output file already passes :func:`is_complete`
    are skipped without ever calling the translator. Returns the list of
    directions that were actually translated in this call (not the skipped ones).

    ``prompt_fn`` overrides the default zero-shot prompt builder. It must be
    callable as ``fn(src_lang, tgt_lang, src_text) -> str``. See
    :data:`bouquet_eval.prompt.PromptFn` and
    :func:`bouquet_eval.prompt.load_prompt_fn_from_spec` for details.
    """
    from tqdm.auto import tqdm

    from bouquet_eval.data import load_direction
    from bouquet_eval.io import direction_path, is_complete, write_jsonl
    from bouquet_eval.prompt import build_prompts
    from bouquet_eval.translate import TranslationResult

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_directions = list(directions)

    todo: list[tuple[str, str]] = []
    for src, tgt in all_directions:
        path = direction_path(out, src, tgt)
        complete = (
            adapter_translation_complete(
                path, dataset.load_direction(src, tgt, limit=limit), src, tgt, dataset
            )
            if dataset is not None
            else is_complete(path)
        )
        if complete:
            logger.info("[skip] %s-%s (already done)", src, tgt)
        else:
            todo.append((src, tgt))

    if not todo:
        logger.info("All %d direction(s) already complete.", len(all_directions))
        return []

    batches = [todo] if batch_directions else [[direction] for direction in todo]
    iterator = (
        tqdm(batches, desc="batches" if batch_directions else "directions") if progress else batches
    )
    translated: list[tuple[str, str]] = []
    identity = dataset.metadata() if dataset is not None else None
    for batch in iterator:
        pending = []
        prompts = []
        for src, tgt in batch:
            pairs = (
                dataset.load_direction(src, tgt, limit=limit)
                if dataset is not None
                else load_direction(src, tgt, limit=limit, config=config)
            )
            if not pairs:
                logger.warning("[empty] %s-%s -- no rows in dataset", src, tgt)
                continue
            pending.append((src, tgt, pairs))
            prompts.extend(
                build_prompts(src, tgt, [p.src_text for p in pairs], prompt_fn=prompt_fn)
            )
        if not prompts:
            continue
        # Translators return either bare strings or TranslationResult instances;
        # the latter lets backends attach per-row metadata (e.g. Harmony's
        # analysis-channel reasoning) that we merge into the JSONL row.
        raw = translator.translate(prompts)
        if len(raw) != len(prompts):
            raise RuntimeError(
                f"Translator returned {len(raw)} outputs for "
                f"{len(prompts)} prompts across {len(pending)} direction(s)."
            )
        results = [
            r if isinstance(r, TranslationResult) else TranslationResult(text=r) for r in raw
        ]
        offset = 0
        for src, tgt, pairs in pending:
            direction_results = results[offset : offset + len(pairs)]
            offset += len(pairs)
            rows = []
            for pair, result in zip(pairs, direction_results, strict=True):
                row = {
                    "src_lang": src,
                    "tgt_lang": tgt,
                    "src_text": pair.src_text,
                    "ref_text": pair.tgt_text,
                    "mt_text": result.text,
                }
                if pair.uniq_id is not None:
                    row["uniq_id"] = pair.uniq_id
                if identity is not None:
                    row["dataset_id"] = identity["name"]
                    row["dataset_split"] = identity["split"]
                    if identity.get("config") is not None:
                        row["dataset_config"] = identity["config"]
                if pair.metadata:
                    row["dataset_metadata"] = dict(pair.metadata)
                # Empty dicts serialize as empty structs, which pyarrow cannot persist.
                if result.metadata:
                    row["metadata"] = dict(result.metadata)
                rows.append(row)
            write_jsonl(direction_path(out, src, tgt), rows)
            translated.append((src, tgt))
            logger.info("[done] %s-%s (%d rows)", src, tgt, len(rows))

    return translated
