# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Command-line entry point for ``bouquet-eval``.

Four subcommands:

  translate  - run translations for one or more directions, write JSONL files
  score      - score existing JSONL files, write per-direction scored parquets
  aggregate  - concatenate per-direction scored parquets into final outputs
  run        - translate, then score, then (when unsharded) aggregate

All heavy imports (vllm, torch, transformers, sacrebleu, datasets) are deferred
into the subcommand handlers so ``bouquet-eval --help`` works on a CPU-only,
minimal-deps install.

Parallelism model
-----------------
The CLI does no process spawning of its own. To use multiple GPUs (one node or
many), shell out N processes pinned via ``CUDA_VISIBLE_DEVICES`` and pass each
a disjoint ``--shard I/N``::

    for i in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$i bouquet-eval run \\
        --backend vllm --model meta-llama/Llama-3.1-8B-Instruct \\
        --all --shard $i/8 --output-dir runs/me/ &
    done; wait
    bouquet-eval aggregate --output-dir runs/me/

Atomic per-direction writes guarantee that concurrent shard processes never
collide; resume is at the direction level for both translate and score.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

from bouquet_eval.metrics.gemba_esa import DEFAULT_MODEL as DEFAULT_GEMBA_ESA_MODEL
from bouquet_eval.metrics.gemba_esa import OUTPUT_COLUMNS as GEMBA_ESA_COLUMNS
from bouquet_eval.metrics.gemba_esa import SCORE_COLUMNS as GEMBA_ESA_SCORE_COLUMNS
from bouquet_eval.metrics.gemba_esa import GembaESAConfig, GembaESAScorer

logger = logging.getLogger("bouquet_eval")


# ---------------------------- arg parsing --------------------------------- #


def _add_direction_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--src-lang",
        action="append",
        default=None,
        help="Source language code (BOUQuET ISO_Script, e.g. eng_Latn). Repeatable.",
    )
    p.add_argument(
        "--tgt-lang", action="append", default=None, help="Target language code. Repeatable."
    )
    p.add_argument(
        "--directions",
        default=None,
        help="Comma-separated explicit list of src-tgt pairs, e.g. eng_Latn-fra_Latn,eng_Latn-deu_Latn.",
    )
    p.add_argument(
        "--all", action="store_true", help="Run every direction available in the dataset (~1062)."
    )


def _add_meta_score_args(p: argparse.ArgumentParser) -> None:
    """Metric options shared by meta-score and meta-run."""
    p.add_argument(
        "--metric",
        default="chrfpp",
        help="Registered metric (default: chrfpp) or a plug-in 'package.module:factory' "
        "returning a single-column MetricSpec.",
    )
    p.add_argument(
        "--metric-kwargs",
        default=None,
        help="JSON object of kwargs for a plug-in metric factory.",
    )
    p.add_argument(
        "--with-ref-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip directions without human references (the OMT paper drops them).",
    )
    p.add_argument("--limit", type=int, default=None, help="Max rows per direction (default: all).")


def _add_shard_arg(p: argparse.ArgumentParser) -> None:
    """``--shard I/N`` is shared by translate, score and run.

    Defined in its own helper so the ``run`` subcommand (which composes
    translate + score arg groups) doesn't double-register it.
    """
    p.add_argument(
        "--shard",
        default=None,
        help="Process only shard I of N after resolving directions, formatted as "
        "'I/N' (e.g. '0/8'). The user is responsible for spawning N processes "
        "(typically via a shell loop with CUDA_VISIBLE_DEVICES) and for calling "
        "`bouquet-eval aggregate` once they all finish.",
    )


def _add_translate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", choices=["bouquet", "parquet"], default="bouquet")
    p.add_argument("--dataset-path", help="Local Parquet file or dataset directory.")
    p.add_argument("--dataset-split", help="Explicit split (required for local Parquet).")
    p.add_argument("--dataset-name", help="Versioned dataset name recorded in outputs.")
    from bouquet_eval.data import BENCHMARK_CONFIG_LEVELS

    p.add_argument(
        "--dataset-config",
        choices=tuple(BENCHMARK_CONFIG_LEVELS),
        help="BOUQuET benchmark config; defaults to the full benchmark at --level.",
    )
    p.add_argument(
        "--batch-directions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Translate unfinished directions together (default: enabled for micro/mini, "
        "disabled for full benchmarks). Backends manage inference batching/concurrency.",
    )
    p.add_argument(
        "--bidirectional", action="store_true", help="Also translate reversed local pairs."
    )
    p.add_argument("--languages-file", help="UTF-8 allow-list: one exact language code per line.")
    p.add_argument(
        "--level",
        choices=["sentence", "paragraph"],
        default=None,
        help="Translation unit (default: sentence). Use a separate output directory for each level.",
    )
    p.add_argument(
        "--backend",
        choices=["vllm", "openai"],
        default=None,
        help="Built-in backend. Required unless --translator is given.",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Model name (HF repo for vllm, model id for openai). Required unless --translator is given.",
    )
    p.add_argument(
        "--translator",
        default=None,
        help="Custom translator spec 'package.module:Name'. Overrides --backend.",
    )
    p.add_argument(
        "--translator-kwargs",
        default=None,
        help="JSON dict of kwargs passed to the custom translator factory.",
    )
    p.add_argument(
        "--prompt-fn",
        default=None,
        help="Custom prompt-function spec 'package.module:Name'. "
        "Overrides the default zero-shot prompt builder.",
    )
    p.add_argument(
        "--prompt-kwargs",
        default=None,
        help="JSON dict of kwargs passed to the custom prompt-fn factory "
        "(if the named attribute is a factory rather than a plain function).",
    )
    p.add_argument("--system-prompt", default="", help="Optional system prompt.")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max translation units per direction (default: all).",
    )
    # vllm-specific
    p.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="vLLM tensor parallelism. Use only when the model doesn't fit on a "
        "single GPU; otherwise prefer data parallelism via the shell loop + --shard.",
    )
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="vLLM max sequence length (prompt + generation). BOUQuET sentences "
        "are short, so we cap this well below the model's native context: "
        "e.g. gemma-3-27b-it advertises 131K, which forces vLLM to reserve a "
        "huge KV cache and OOMs on a single GPU. Pass a larger value to use "
        "the model's full advertised context.",
    )
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--tokenizer", default=None)
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="vLLM: disable prefix caching, CUDA graphs, chunked prefill and "
        "the custom NCCL all-reduce for tighter run-to-run reproducibility (slower).",
    )
    p.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="vLLM: forward {'enable_thinking': bool} as chat_template_kwargs. "
        "Default False to suppress <think>...</think> output from Qwen3-style "
        "models (which would otherwise eat the --max-tokens budget and leak "
        "the chain-of-thought into the scored mt_text). Pass --enable-thinking "
        "to re-enable reasoning. Silently ignored by templates that don't "
        "reference this variable.",
    )
    # openai-specific
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--concurrency", type=int, default=16)


def _add_score_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--metrics",
        default="chrf,metricx,glotlid",
        help="Comma-separated subset of {chrf,metricx,glotlid,gemba-esa}.",
    )
    p.add_argument("--metricx-model", default="google/metricx-24-hybrid-xl-v2p6")
    p.add_argument("--metricx-device", default="cuda")
    p.add_argument("--metricx-qe", action="store_true", help="Use QE mode (no references).")
    p.add_argument("--gemba-esa-base-url", help="OpenAI-compatible judge base URL (e.g. .../v1).")
    p.add_argument("--gemba-esa-model", default=DEFAULT_GEMBA_ESA_MODEL)
    p.add_argument("--gemba-esa-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--gemba-esa-concurrency", type=int, default=16)
    p.add_argument("--gemba-esa-max-tokens", type=int, default=8192, help="Stage 1 token budget.")
    p.add_argument(
        "--gemba-esa-use-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include available references (default: enabled).",
    )
    p.add_argument(
        "--gemba-esa-thinking", action="store_true", help="Enable thinking in stage 1 (vLLM)."
    )
    p.add_argument(
        "--gemba-esa-vllm-chat-template",
        action="store_true",
        help="Explicitly send enable_thinking to the judge's vLLM chat template.",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bouquet-eval", description="Reproduce BOUQuET MT benchmark numbers."
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_t = sub.add_parser("translate", help="Generate translations and write per-direction JSONL.")
    sp_t.add_argument("--output-dir", required=True)
    _add_direction_args(sp_t)
    _add_translate_args(sp_t)
    _add_shard_arg(sp_t)

    sp_s = sub.add_parser(
        "score",
        help="Score existing translation JSONL files; writes per-direction parquets.",
    )
    sp_s.add_argument("--output-dir", required=True)
    _add_direction_args(sp_s)
    _add_score_args(sp_s)
    _add_shard_arg(sp_s)

    sp_a = sub.add_parser(
        "aggregate",
        help="Concatenate per-direction scored parquets into scores.csv + scored_rows.parquet.",
    )
    sp_a.add_argument("--output-dir", required=True)

    sp_r = sub.add_parser(
        "run",
        help="Translate, then score, then aggregate (the aggregate step is "
        "skipped when --shard is set; the user runs it once at the end).",
    )
    sp_r.add_argument("--output-dir", required=True)
    _add_direction_args(sp_r)
    _add_translate_args(sp_r)
    _add_score_args(sp_r)
    _add_shard_arg(sp_r)

    sp_ms = sub.add_parser(
        "meta-score",
        help="Score met-bouquet rows with one metric; writes one "
        "<src>-<tgt>.<metric>.parquet per direction.",
    )
    sp_ms.add_argument("--output-dir", required=True)
    _add_meta_score_args(sp_ms)
    _add_direction_args(sp_ms)
    _add_shard_arg(sp_ms)

    sp_me = sub.add_parser(
        "metaevaluate",
        help="Correlate metric scores with human scores; writes metaeval.csv.",
    )
    sp_me.add_argument("--output-dir", required=True)
    sp_me.add_argument(
        "--metric",
        default="chrfpp",
        help="Which scored files to evaluate: a registered metric or a plug-in's column name.",
    )

    sp_mr = sub.add_parser(
        "meta-run",
        help="Meta-score, then metaevaluate (metaevaluation is skipped when "
        "--shard is set; run it once at the end).",
    )
    sp_mr.add_argument("--output-dir", required=True)
    _add_meta_score_args(sp_mr)
    _add_direction_args(sp_mr)
    _add_shard_arg(sp_mr)

    sp_mp = sub.add_parser(
        "meta-reproduce",
        help="Reproduce the OMT paper Tables 8.5/8.6 (ChrF++ on met-bouquet test).",
    )
    sp_mp.add_argument("--output-dir", default="meta_runs/omt-paper")
    sp_mp.add_argument(
        "--tolerance",
        type=float,
        default=0.005,
        help="Accepted abs deviation from the expected numbers.",
    )

    return p


# ---------------------------- helpers ------------------------------------- #


def _parse_shard(spec: str) -> tuple[int, int]:
    """Parse ``"I/N"`` into ``(i, n)`` with ``0 <= i < n`` and ``n >= 1``."""
    try:
        i_str, n_str = spec.split("/", 1)
        i, n = int(i_str), int(n_str)
    except (ValueError, AttributeError) as e:
        raise SystemExit(f"--shard must be of the form 'I/N' (e.g. '0/8'), got {spec!r}.") from e
    if n < 1 or not (0 <= i < n):
        raise SystemExit(f"--shard 'I/N' must satisfy 1 <= N and 0 <= I < N, got {spec!r}.")
    return i, n


def _apply_shard(items: list, shard: str | None) -> list:
    if not shard:
        return items
    i, n = _parse_shard(shard)
    sliced = items[i::n]
    logger.info("--shard %s -> %d of %d item(s) for this worker.", shard, len(sliced), len(items))
    return sliced


def _resolve_translation_settings(args) -> str:
    """Resolve config, effective level, and automatic direction batching once."""
    if hasattr(args, "_translation_config"):
        return args._translation_config
    from bouquet_eval.data import BENCHMARK_CONFIG_LEVELS, SAMPLED_CONFIGS, config_for_level

    config = getattr(args, "dataset_config", None)
    level = getattr(args, "level", None)
    if config:
        if getattr(args, "dataset", "bouquet") != "bouquet":
            raise SystemExit("--dataset-config requires --dataset bouquet.")
        expected_level = BENCHMARK_CONFIG_LEVELS[config]
        if level is not None and level != expected_level:
            raise SystemExit(f"--level {level} conflicts with --dataset-config {config}.")
        level = expected_level
    else:
        level = level or "sentence"
        config = config_for_level(level)
    args.level = level
    if getattr(args, "batch_directions", None) is None:
        args.batch_directions = (
            getattr(args, "dataset", "bouquet") == "bouquet" and config in SAMPLED_CONFIGS
        )
    args._translation_config = config
    return config


def _build_dataset(args):
    """Resolve the dataset once; keep the legacy default loader path unchanged."""
    config = _resolve_translation_settings(args)
    if hasattr(args, "_dataset_adapter"):
        return args._dataset_adapter
    from bouquet_eval.datasets import BouquetDataset, ParquetDataset

    kind = getattr(args, "dataset", "bouquet")
    if kind == "bouquet":
        if any(getattr(args, k, None) for k in ("dataset_path", "bidirectional", "languages_file")):
            raise SystemExit(
                "--dataset-path/--bidirectional/--languages-file require --dataset parquet."
            )
        split = getattr(args, "dataset_split", None)
        adapter = (
            BouquetDataset(config=config, **({"split": split} if split else {}))
            if split or getattr(args, "dataset_config", None)
            else None
        )
    else:
        if getattr(args, "level", "sentence") != "sentence":
            raise SystemExit("The local Parquet adapter supports sentence-level data only.")
        if not getattr(args, "dataset_path", None) or not getattr(args, "dataset_split", None):
            raise SystemExit("--dataset parquet requires --dataset-path and --dataset-split.")
        languages = None
        if getattr(args, "languages_file", None):
            languages = [
                line.split("#", 1)[0].strip()
                for line in Path(args.languages_file).read_text().splitlines()
            ]
            languages = [line for line in languages if line]
        adapter = ParquetDataset(
            args.dataset_path,
            split=args.dataset_split,
            bidirectional=args.bidirectional,
            languages=languages,
            name=getattr(args, "dataset_name", None),
        )
    args._dataset_adapter = adapter
    return adapter


def _resolve_directions_for_translate(args) -> list[tuple[str, str]]:
    """Translate uses the selected dataset's direction index."""
    from bouquet_eval.data import select_directions
    from bouquet_eval.datasets import select_adapter_directions

    adapter = _build_dataset(args)
    if adapter is not None:
        return _resolve_selected_directions(args, partial(select_adapter_directions, adapter))
    config = _resolve_translation_settings(args)
    return _resolve_selected_directions(args, partial(select_directions, config=config))


def _resolve_selected_directions(args, select_fn) -> list[tuple[str, str]]:
    """Apply the direction CLI args to ``select_fn`` (a ``select_*directions``)."""
    if args.directions:
        explicit = []
        for tok in args.directions.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" not in tok:
                raise SystemExit(f"Bad direction {tok!r}; expected SRC-TGT.")
            s, t = tok.split("-", 1)
            explicit.append((s, t))
        directions = list(select_fn(explicit=explicit))
        found = set(directions)
        missing = [f"{s}-{t}" for s, t in explicit if (s, t) not in found]
        if missing:
            logger.warning("Ignoring direction(s) not in the dataset: %s", ", ".join(missing))
    else:
        if not args.all and not args.src_lang and not args.tgt_lang:
            raise SystemExit("Specify --all, --directions, --src-lang, or --tgt-lang.")
        directions = list(select_fn(src_filter=args.src_lang, tgt_filter=args.tgt_lang))
    return _apply_shard(directions, getattr(args, "shard", None))


def _resolve_directions_for_score(args, output_dir: Path) -> list[tuple[str, str]]:
    """Score uses the JSONL files already on disk as the source of truth.

    If the user passed direction filters, intersect with what's on disk so that
    e.g. ``--src-lang eng_Latn`` works just like during translation.
    """
    on_disk: list[tuple[str, str]] = []
    for f in sorted(output_dir.glob("*-*.jsonl")):
        stem = f.stem
        if "-" not in stem:
            continue
        s, t = stem.split("-", 1)
        on_disk.append((s, t))
    if not on_disk:
        raise SystemExit(f"No translation JSONL files found in {output_dir}.")

    if args.directions:
        wanted = set()
        for tok in args.directions.split(","):
            tok = tok.strip()
            if tok and "-" in tok:
                s, t = tok.split("-", 1)
                wanted.add((s, t))
        directions = [d for d in on_disk if d in wanted]
    elif args.src_lang or args.tgt_lang:
        src_set = set(args.src_lang) if args.src_lang else None
        tgt_set = set(args.tgt_lang) if args.tgt_lang else None
        directions = [
            (s, t)
            for s, t in on_disk
            if (src_set is None or s in src_set) and (tgt_set is None or t in tgt_set)
        ]
    else:
        directions = on_disk

    return _apply_shard(directions, getattr(args, "shard", None))


def _parse_kwargs_arg(raw: str | None, flag: str) -> dict | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"{flag} is not valid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise SystemExit(f"{flag} must be a JSON object.")
    return parsed


def _build_translator(args):
    """Construct a translator from CLI args."""
    if args.translator:
        from bouquet_eval.translate import load_translator_from_spec

        kwargs = _parse_kwargs_arg(args.translator_kwargs, "--translator-kwargs") or {}
        return load_translator_from_spec(args.translator, kwargs)

    if not args.backend or not args.model:
        raise SystemExit("Either --translator, or both --backend and --model, must be provided.")

    from bouquet_eval.translate import make_translator

    common = dict(
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )
    if args.backend == "vllm":
        return make_translator(
            "vllm",
            system_prompt=args.system_prompt,
            tokenizer=args.tokenizer,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            deterministic=args.deterministic,
            chat_template_kwargs={"enable_thinking": bool(args.enable_thinking)},
            **common,
        )
    return make_translator(
        "openai",
        system_prompt=args.system_prompt,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        concurrency=args.concurrency,
        **common,
    )


def _build_prompt_fn(args):
    if not args.prompt_fn:
        return None
    from bouquet_eval.prompt import load_prompt_fn_from_spec

    kwargs = _parse_kwargs_arg(args.prompt_kwargs, "--prompt-kwargs")
    return load_prompt_fn_from_spec(args.prompt_fn, kwargs)


def _write_manifest(
    args,
    output_dir: Path,
    directions: list[tuple[str, str]],
    phase: str,
) -> None:
    """Append a phase-specific manifest entry to ``output_dir/manifest.json``.

    ``phase`` is one of ``"translate"`` / ``"score"`` / ``"meta-score"`` /
    ``"metaevaluate"``. Each call appends a new
    entry rather than overwriting, so a re-run / shard / resume preserves the
    full history of every translate and score invocation that produced the
    outputs in ``output_dir`` -- which is what a leaderboard reviewer needs to
    reproduce the numbers.

    Shared fields (in every entry): ``phase``, ``bouquet_eval_version``,
    ``argv``, ``shard``, ``num_directions``.
    Translate-only fields: backend/model/translator + sampling + prompt + dataset.
    Score-only fields: metrics, MetricX options, and GEMBA-ESA config when selected.
    """
    if phase not in ("translate", "score", "meta-score", "metaevaluate"):
        raise ValueError(f"Unknown manifest phase {phase!r}.")

    from bouquet_eval import __version__

    entry: dict = {
        "phase": phase,
        "bouquet_eval_version": __version__,
        "argv": sys.argv,
        "shard": getattr(args, "shard", None),
        "num_directions": len(directions),
    }

    if phase == "translate":
        from bouquet_eval.data import DATASET_NAME, DEFAULT_SPLIT
        from bouquet_eval.prompt import USER_TEMPLATE

        parsed_translator_kwargs = None
        if getattr(args, "translator_kwargs", None):
            try:
                parsed_translator_kwargs = json.loads(args.translator_kwargs)
            except json.JSONDecodeError:
                parsed_translator_kwargs = args.translator_kwargs
        parsed_prompt_kwargs = None
        if getattr(args, "prompt_kwargs", None):
            try:
                parsed_prompt_kwargs = json.loads(args.prompt_kwargs)
            except json.JSONDecodeError:
                parsed_prompt_kwargs = args.prompt_kwargs

        entry.update(
            {
                "batch_directions": bool(getattr(args, "batch_directions", False)),
                "dataset_config_explicit": bool(getattr(args, "dataset_config", None)),
                "backend": getattr(args, "backend", None),
                "model": getattr(args, "model", None),
                "translator": getattr(args, "translator", None),
                "translator_kwargs": parsed_translator_kwargs,
                "system_prompt": getattr(args, "system_prompt", ""),
                "sampling": {
                    "max_tokens": getattr(args, "max_tokens", None),
                    "temperature": getattr(args, "temperature", None),
                    "top_p": getattr(args, "top_p", None),
                    "seed": getattr(args, "seed", None),
                },
                "prompt_fn": getattr(args, "prompt_fn", None),
                "prompt_kwargs": parsed_prompt_kwargs,
                "tensor_parallel_size": getattr(args, "tensor_parallel_size", 1),
                "enable_thinking": getattr(args, "enable_thinking", None),
                "prompt_template": None if getattr(args, "prompt_fn", None) else USER_TEMPLATE,
                "dataset": {
                    "name": DATASET_NAME,
                    "config": _resolve_translation_settings(args),
                    "level": getattr(args, "level", "sentence"),
                    "split": DEFAULT_SPLIT,
                    "limit": getattr(args, "limit", None),
                },
            }
        )
    elif phase == "meta-score":
        from bouquet_eval.metaeval.data import DATASET_NAME, META_CONFIG

        entry.update(
            {
                "metric": getattr(args, "metric", None),
                "metric_kwargs": _parse_kwargs_arg(
                    getattr(args, "metric_kwargs", None), "--metric-kwargs"
                ),
                "with_ref_only": bool(getattr(args, "with_ref_only", True)),
                "dataset": {"name": DATASET_NAME, "config": META_CONFIG, "split": "test"},
            }
        )
    elif phase == "metaevaluate":
        entry.update({"metric": getattr(args, "metric", None)})
    else:  # phase == "score"
        metrics = [m.strip() for m in getattr(args, "metrics", "").split(",") if m.strip()]
        uses_metricx = "metricx" in metrics
        entry.update(
            {
                "metrics": metrics,
                "metricx_model": getattr(args, "metricx_model", None) if uses_metricx else None,
                "metricx_device": getattr(args, "metricx_device", None) if uses_metricx else None,
                "metricx_qe": bool(getattr(args, "metricx_qe", False)) if uses_metricx else None,
            }
        )
        if gemba_config := getattr(args, "_gemba_esa_config", None):
            entry["gemba_esa"] = asdict(gemba_config)

    if phase == "translate" and getattr(args, "_dataset_adapter", None) is not None:
        entry["dataset"] = args._dataset_adapter.metadata() | {
            "level": getattr(args, "level", "sentence"),
            "limit": getattr(args, "limit", None),
        }
    from bouquet_eval.io import append_json_history

    append_json_history(
        output_dir / "manifest.json",
        entry,
        validate=(
            partial(_validate_translation_history, args, output_dir)
            if phase == "translate"
            else None
        ),
    )


# ---------------------------- subcommands --------------------------------- #


def _validate_translation_history(args, output_dir: Path, history: list[dict]) -> None:
    """Protect explicit/sampled configs without changing ordinary legacy resume."""
    from bouquet_eval.data import DATASET_NAME, DEFAULT_SPLIT, SAMPLED_CONFIGS

    translations = [entry for entry in history if entry.get("phase") == "translate"]
    previous = [entry.get("dataset", {}) for entry in translations]
    guarded = getattr(args, "dataset_config", None) or any(
        entry.get("dataset_config_explicit")
        or entry.get("dataset", {}).get("config") in SAMPLED_CONFIGS
        for entry in translations
    )
    if not guarded:
        return
    adapter = _build_dataset(args)
    identity = (
        adapter.metadata()
        if adapter is not None
        else {
            "name": DATASET_NAME,
            "config": _resolve_translation_settings(args),
            "split": DEFAULT_SPLIT,
        }
    ) | {"limit": getattr(args, "limit", None)}
    fields = ("name", "config", "split", "limit")
    if any(any(old.get(key) != identity.get(key) for key in fields) for old in previous):
        raise ValueError(
            f"Existing run at {output_dir} has a different dataset/config/split/limit. "
            "Use a separate output directory; outputs were not overwritten."
        )
    if not previous and any(
        any(output_dir.glob(pattern))
        for pattern in ("*-*.jsonl", "*-*.scored.parquet", "scores.csv", "scored_rows.parquet")
    ):
        raise ValueError(
            f"Cannot establish the dataset identity of existing outputs at {output_dir}. "
            "Use a separate output directory; outputs were not overwritten."
        )


def _do_translate(args) -> list[tuple[str, str]]:
    from bouquet_eval.io import direction_path, is_complete
    from bouquet_eval.runner import run_translation

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _resolve_translation_settings(args)
    manifest = output_dir / "manifest.json"
    history = json.loads(manifest.read_text()) if manifest.exists() else []
    _validate_translation_history(
        args, output_dir, history if isinstance(history, list) else [history]
    )
    directions = _resolve_directions_for_translate(args)
    logger.info("Resolved %d direction(s).", len(directions))

    adapter = _build_dataset(args)
    if adapter is None:
        todo = [(s, t) for s, t in directions if not is_complete(direction_path(output_dir, s, t))]
    else:
        from bouquet_eval.runner import adapter_translation_complete

        todo = [
            (s, t)
            for s, t in directions
            if not adapter_translation_complete(
                direction_path(output_dir, s, t),
                adapter.load_direction(s, t, limit=args.limit),
                s,
                t,
                adapter,
            )
        ]
    if not todo:
        logger.info("All directions already complete.")
        return directions

    # Claim/validate the config under the manifest lock before constructing the model.
    _write_manifest(args, output_dir, directions, phase="translate")
    translator = _build_translator(args)
    prompt_fn = _build_prompt_fn(args)
    run_translation(
        translator=translator,
        directions=todo,
        output_dir=output_dir,
        limit=args.limit,
        prompt_fn=prompt_fn,
        config=config,
        dataset=adapter,
        batch_directions=args.batch_directions,
    )
    return directions


# Names of every per-row metric column we know how to produce.
_METRIC_COLS: dict[str, tuple[str, ...]] = {
    "chrf": ("chrfpp",),
    "glotlid": ("glotlid_score", "glotlid_pred"),
    "metricx": ("metricx",),
    "gemba-esa": GEMBA_ESA_COLUMNS,
}


def _configure_gemba_esa(args) -> GembaESAConfig | None:
    if "gemba-esa" not in {m.strip() for m in args.metrics.split(",")}:
        return None
    if not args.gemba_esa_base_url:
        raise SystemExit("--metrics gemba-esa requires --gemba-esa-base-url.")
    try:
        return GembaESAConfig(
            base_url=args.gemba_esa_base_url,
            model=args.gemba_esa_model,
            api_key_env=args.gemba_esa_api_key_env,
            concurrency=args.gemba_esa_concurrency,
            max_tokens=args.gemba_esa_max_tokens,
            use_ref=args.gemba_esa_use_ref,
            thinking=args.gemba_esa_thinking,
            vllm_chat_template=args.gemba_esa_vllm_chat_template,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _restore_metric_columns(rows, previous, path: Path) -> None:
    """Carry forward existing metrics that this invocation did not recompute."""
    import pandas as pd

    columns = [
        c for metric_cols in _METRIC_COLS.values() for c in metric_cols
        if c in previous and c not in rows
    ]
    if not columns:
        return
    identity = ["src_lang", "tgt_lang", "src_text", "mt_text", "ref_text", "uniq_id"]
    try:
        pd.testing.assert_frame_equal(
            rows.reindex(columns=identity),
            previous.reindex(columns=identity),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as exc:
        raise SystemExit(
            f"Cannot reuse scores from {path}: input rows changed. Use a separate output directory."
        ) from exc
    rows[columns] = previous[columns]


def _scored_path(output_dir: Path, src: str, tgt: str) -> Path:
    return output_dir / f"{src}-{tgt}.scored.parquet"


def _do_score(args, directions: list[tuple[str, str]] | None = None) -> None:
    import pandas as pd

    from bouquet_eval.io import (
        atomic_write_parquet,
        direction_path,
        parquet_has_columns,
        read_jsonl,
    )

    output_dir = Path(args.output_dir)
    metrics = {m.strip() for m in args.metrics.split(",") if m.strip()}
    valid = set(_METRIC_COLS.keys())
    bad = metrics - valid
    if bad:
        raise SystemExit(f"Unknown metrics: {sorted(bad)}; valid={sorted(valid)}.")
    args._gemba_esa_config = _configure_gemba_esa(args)

    if directions is None:
        directions = _resolve_directions_for_score(args, output_dir)
    # else: directions were passed in by `run`, which already applied --shard via
    # _do_translate. Re-sharding here would double-filter and score only 1/N^2
    # of the catalog (see test_run_with_shard_scores_exactly_its_shard).

    required_cols: set[str] = set()
    for m in metrics:
        required_cols.update(_METRIC_COLS[m])

    # Resume at the per-direction level: skip directions whose .scored.parquet
    # already contains every requested metric column.
    todo: list[tuple[str, str]] = []
    for s, t in directions:
        if parquet_has_columns(_scored_path(output_dir, s, t), required_cols):
            logger.info("[skip] %s-%s (already scored with %s)", s, t, sorted(required_cols))
        else:
            todo.append((s, t))
    if not todo:
        logger.info("All %d direction(s) already scored.", len(directions))
        _maybe_auto_aggregate(args, output_dir)
        return

    # Load all rows from the to-do directions into one df so we can run each
    # metric model once over the union (best GPU utilization for MetricX).
    rows: list[dict] = []
    for s, t in todo:
        p = direction_path(output_dir, s, t)
        if not p.exists():
            logger.warning("[score] missing %s, skipping", p)
            continue
        for r in read_jsonl(p):
            r["__direction"] = f"{s}-{t}"
            rows.append(r)
    if not rows:
        raise SystemExit("No rows to score (translation JSONL files missing for to-do directions).")

    # Record what scoring config produced these per-direction parquets, so a
    # leaderboard reviewer can verify the numbers came from the metric model
    # / metric set they expect.
    _write_manifest(args, output_dir, todo, phase="score")

    df = pd.DataFrame(rows)
    logger.info(
        "Scoring %d row(s) across %d direction(s) with metrics=%s",
        len(df),
        df["__direction"].nunique(),
        sorted(metrics),
    )

    if "chrf" in metrics:
        from bouquet_eval.metrics.chrf import score_chrfpp

        df["chrfpp"] = score_chrfpp(df["mt_text"].tolist(), df["ref_text"].tolist())

    if "glotlid" in metrics:
        from bouquet_eval.metrics.glotlid import get_glotlid_model, score_glotlid

        model = get_glotlid_model()
        scores, preds = score_glotlid(model, df["mt_text"].tolist(), df["tgt_lang"].tolist())
        df["glotlid_score"] = scores
        df["glotlid_pred"] = preds

    if "metricx" in metrics:
        from bouquet_eval.metrics.metricx import MetricXConfig, MetricXScorer

        cfg = MetricXConfig(
            model_name=args.metricx_model,
            device=args.metricx_device,
            qe=True if args.metricx_qe else None,
        )
        logger.info("Scoring with MetricX configured as %s", cfg)
        scorer = MetricXScorer(cfg)
        df["metricx"] = scorer.score(
            df["mt_text"].tolist(),
            sources=df["src_text"].tolist(),
            references=None if args.metricx_qe else df["ref_text"].tolist(),
            progress_bar=True,
        )

    # The remote judge checkpoints each direction as it completes. Preserve
    # existing scores when adding a metric to a previously scored directory.
    gemba = GembaESAScorer(args._gemba_esa_config) if args._gemba_esa_config else None
    for direction, sub in df.groupby("__direction", sort=False):
        s, t = direction.split("-", 1)
        out_path = _scored_path(output_dir, s, t)
        sub = sub.drop(columns="__direction").reset_index(drop=True)
        if parquet_has_columns(out_path, set()):
            _restore_metric_columns(sub, pd.read_parquet(out_path), out_path)
        if gemba is not None and not set(GEMBA_ESA_COLUMNS).issubset(sub.columns):
            judged = pd.DataFrame.from_records(
                gemba.score(sub.to_dict(orient="records"), progress_bar=True, total=len(sub)),
                columns=GEMBA_ESA_COLUMNS,
            ).astype(dict.fromkeys(GEMBA_ESA_SCORE_COLUMNS, "float64"))
            sub[list(GEMBA_ESA_COLUMNS)] = judged
        atomic_write_parquet(sub, out_path)
        logger.info("[scored] %s-%s -> %s (%d rows)", s, t, out_path, len(sub))

    _maybe_auto_aggregate(args, output_dir)


def _maybe_auto_aggregate(args, output_dir: Path) -> None:
    """Aggregate at the end of an unsharded score (single-process convenience)."""
    if getattr(args, "shard", None):
        return
    _do_aggregate_from_dir(output_dir)


def _do_aggregate(args) -> None:
    _do_aggregate_from_dir(Path(args.output_dir))


def _do_aggregate_from_dir(output_dir: Path) -> None:
    """Concatenate per-direction ``*.scored.parquet`` files into the final outputs."""
    import pandas as pd

    print(f"\n=== Aggregation for {output_dir}")

    files = sorted(output_dir.glob("*-*.scored.parquet"))
    if not files:
        raise SystemExit(f"No per-direction scored parquets found in {output_dir}.")

    parts = [pd.read_parquet(f) for f in files]
    df = pd.concat(parts, ignore_index=True)

    # Composite metric: glotlid_score * rescaled metricx, where the rescaling
    # y = 1 - sqrt(x / 25) maps a perfect MetricX of 0 to 1 and the worst
    # MetricX of 25 to 0, while compressing the high-error tail (reduces
    # skewness). Result is in [0, 1] and rewards both correct language ID
    # and high translation quality.
    if "glotlid_score" in df.columns and "metricx" in df.columns:
        import numpy as np

        mx = df["metricx"].clip(lower=0.0, upper=25.0)
        df["glotlid_x_metricx"] = df["glotlid_score"] * (1.0 - np.sqrt(mx / 25.0))

    metric_cols = [
        c
        for c in ("chrfpp", "metricx", "glotlid_score", "glotlid_x_metricx", *GEMBA_ESA_SCORE_COLUMNS)
        if c in df.columns
    ]
    # ``n`` (rows per direction) distinguishes full-dataset runs from
    # downsampled / --limit runs whose means are otherwise indistinguishable.
    grouped = df.groupby(["src_lang", "tgt_lang"])
    summary = grouped.size().rename("n").to_frame()
    if metric_cols:
        summary = summary.join(grouped[metric_cols].mean())
    summary = summary.reset_index()
    out_csv = output_dir / "scores.csv"
    summary.to_csv(out_csv, index=False)
    logger.info("Wrote per-direction scores to %s", out_csv)

    print(f"  Total rows: {len(df)}")
    print(f"  Directions: {len(summary)}")

    full_parquet = output_dir / "scored_rows.parquet"
    df.to_parquet(full_parquet, index=False)
    logger.info("Wrote per-row scores to %s", full_parquet)

    if metric_cols:
        agg = df[metric_cols].mean()
        print("\n=== Aggregate (mean over all rows) ===")
        for k, v in agg.items():
            print(f"  {k:>16}: {v:.4f}")


def _resolve_meta_directions(args) -> list[tuple[str, str]]:
    """Meta-score uses met-bouquet's direction index as the source of truth."""
    from bouquet_eval.metaeval.data import select_meta_directions

    return _resolve_selected_directions(args, select_meta_directions)


def _do_meta_score(args, directions: list[tuple[str, str]] | None = None) -> str:
    """Score ``args.metric``; returns the metric name its files are stored under."""
    from bouquet_eval.metaeval.metrics import resolve_metric
    from bouquet_eval.metaeval.scoring import run_metric_scoring

    metric_kwargs = _parse_kwargs_arg(getattr(args, "metric_kwargs", None), "--metric-kwargs")
    name, _ = resolve_metric(args.metric, metric_kwargs)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if directions is None:
        directions = _resolve_meta_directions(args)
    logger.info("Resolved %d met-bouquet direction(s).", len(directions))
    _write_manifest(args, output_dir, directions, phase="meta-score")
    run_metric_scoring(
        metric=args.metric,
        directions=directions,
        output_dir=output_dir,
        limit=getattr(args, "limit", None),
        with_ref_only=bool(getattr(args, "with_ref_only", True)),
        metric_kwargs=metric_kwargs,
    )
    return name


def _do_metaevaluate(args, metric: str | None = None) -> None:
    from bouquet_eval.metaeval.evaluate import metaevaluate

    output_dir = Path(args.output_dir)
    _write_manifest(args, output_dir, [], phase="metaevaluate")
    metaevaluate(output_dir=output_dir, metric=metric or args.metric)


def _do_meta_reproduce(args) -> int:
    """Score ChrF++ on the full met-bouquet test set and check Tables 8.5/8.6."""
    from bouquet_eval.metaeval.data import select_meta_directions
    from bouquet_eval.metaeval.evaluate import (
        EXPECTED_BY_GROUP,
        EXPECTED_MEAN_SPEARMAN,
        EXPECTED_N_DIRECTIONS,
        metaevaluate,
    )
    from bouquet_eval.metaeval.scoring import run_metric_scoring

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args.metric = "chrfpp"  # so the manifest records what was scored
    directions = list(select_meta_directions())
    logger.info("Resolved %d met-bouquet direction(s).", len(directions))
    _write_manifest(args, output_dir, directions, phase="meta-score")
    run_metric_scoring(
        metric="chrfpp", directions=directions, output_dir=output_dir, with_ref_only=True
    )
    _write_manifest(args, output_dir, directions, phase="metaevaluate")
    summary = metaevaluate(output_dir=output_dir, metric="chrfpp")

    tol = args.tolerance
    failures: list[str] = []
    mean = summary["spearman"].mean()
    print(f"\nTable 8.5 mean Spearman: {mean:.4f} (expected {EXPECTED_MEAN_SPEARMAN})")
    if abs(mean - EXPECTED_MEAN_SPEARMAN) > tol:
        failures.append(f"mean {mean:.4f} vs {EXPECTED_MEAN_SPEARMAN}")
    print("Table 8.6 by group:")
    by_group = summary.groupby("group")["spearman"].mean()
    for group, expected in EXPECTED_BY_GROUP.items():
        got = by_group.get(group, float("nan"))
        flag = "" if abs(got - expected) <= tol else "  <-- OUTSIDE TOLERANCE"
        print(f"  {group:>10}: {got:.4f} (expected {expected}){flag}")
        if abs(got - expected) > tol:
            failures.append(f"{group} {got:.4f} vs {expected}")
    if len(summary) != EXPECTED_N_DIRECTIONS:
        failures.append(f"{len(summary)} directions vs {EXPECTED_N_DIRECTIONS}")
    if failures:
        print("\nREPRODUCTION MISMATCH:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nAll expected numbers reproduced within tolerance.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Seed Python/numpy/torch RNGs at process start so any custom translator or
    # prompt-fn that touches randomness inherits a stable seed. vLLM is
    # additionally seeded via its own LLM/SamplingParams.seed.
    seed = getattr(args, "seed", None)
    if seed is not None:
        from bouquet_eval.translate import seed_everything

        seed_everything(int(seed))
    if args.cmd == "translate":
        _do_translate(args)
    elif args.cmd == "score":
        _do_score(args)
    elif args.cmd == "aggregate":
        _do_aggregate(args)
    elif args.cmd == "run":
        _configure_gemba_esa(args)  # Fail on a missing/invalid judge config before translation.
        directions = _do_translate(args)
        _do_score(args, directions=directions)
    elif args.cmd == "meta-score":
        _do_meta_score(args)
    elif args.cmd == "metaevaluate":
        _do_metaevaluate(args)
    elif args.cmd == "meta-run":
        name = _do_meta_score(args)
        if not getattr(args, "shard", None):
            _do_metaevaluate(args, metric=name)
    elif args.cmd == "meta-reproduce":
        return _do_meta_reproduce(args)
    else:
        raise SystemExit(f"Unknown command {args.cmd!r}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
