"""Command-line entry point for ``bouquet-eval``.

Three subcommands:

  translate  - run translations for one or more directions, write JSONL files
  score      - score existing JSONL files with ChrF++, MetricX, GlotLID
  run        - translate then score in a single process

All heavy imports (vllm, torch, transformers, sacrebleu, datasets) are deferred
into the subcommand handlers so ``bouquet-eval --help`` works on a CPU-only,
minimal-deps install.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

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


def _add_translate_args(p: argparse.ArgumentParser) -> None:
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
        "--limit", type=int, default=None, help="Max sentences per direction (default: all 854)."
    )
    # vllm-specific
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--tokenizer", default=None)
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="vLLM: disable prefix caching, CUDA graphs, chunked prefill and "
        "the custom NCCL all-reduce for tighter run-to-run reproducibility (slower).",
    )
    # openai-specific
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--concurrency", type=int, default=16)


def _add_score_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--metrics",
        default="chrf,metricx,glotlid",
        help="Comma-separated subset of {chrf,metricx,glotlid}.",
    )
    p.add_argument("--metricx-model", default="google/metricx-24-hybrid-xl-v2p6")
    p.add_argument("--metricx-device", default="cuda")
    p.add_argument("--metricx-qe", action="store_true", help="Use QE mode (no references).")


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

    sp_s = sub.add_parser("score", help="Score existing translation JSONL files.")
    sp_s.add_argument("--output-dir", required=True)
    _add_score_args(sp_s)

    sp_r = sub.add_parser("run", help="Translate, then score, in one process.")
    sp_r.add_argument("--output-dir", required=True)
    _add_direction_args(sp_r)
    _add_translate_args(sp_r)
    _add_score_args(sp_r)

    return p


# ---------------------------- helpers ------------------------------------- #


def _resolve_directions(args) -> list[tuple[str, str]]:
    from bouquet_eval.data import select_directions

    explicit = None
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
        return list(select_directions(explicit=explicit))
    if not args.all and not args.src_lang and not args.tgt_lang:
        raise SystemExit("Specify --all, --directions, --src-lang, or --tgt-lang.")
    return list(select_directions(src_filter=args.src_lang, tgt_filter=args.tgt_lang))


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
    """Construct a translator from CLI args.

    If ``--translator`` is given, that wins and ``--backend`` / ``--model`` are
    ignored. Otherwise both ``--backend`` and ``--model`` are required.
    """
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
    """Return a custom prompt fn from --prompt-fn / --prompt-kwargs, or None."""
    if not args.prompt_fn:
        return None
    from bouquet_eval.prompt import load_prompt_fn_from_spec

    kwargs = _parse_kwargs_arg(args.prompt_kwargs, "--prompt-kwargs")
    return load_prompt_fn_from_spec(args.prompt_fn, kwargs)


def _write_manifest(args, output_dir: Path, directions: list[tuple[str, str]]) -> None:
    """Persist the run configuration so leaderboard reviewers can verify it.

    Merges with any existing manifest (so resumed runs append rather than
    silently overwrite). Never crashes the run on failure -- best-effort.
    """
    from bouquet_eval import __version__
    from bouquet_eval.data import DATASET_NAME, DEFAULT_CONFIG, DEFAULT_SPLIT
    from bouquet_eval.prompt import USER_TEMPLATE

    parsed_translator_kwargs = None
    if args.translator_kwargs:
        try:
            parsed_translator_kwargs = json.loads(args.translator_kwargs)
        except json.JSONDecodeError:
            parsed_translator_kwargs = args.translator_kwargs  # keep raw on parse failure
    parsed_prompt_kwargs = None
    if args.prompt_kwargs:
        try:
            parsed_prompt_kwargs = json.loads(args.prompt_kwargs)
        except json.JSONDecodeError:
            parsed_prompt_kwargs = args.prompt_kwargs

    entry = {
        "bouquet_eval_version": __version__,
        "argv": sys.argv,
        "backend": args.backend,
        "model": args.model,
        "translator": args.translator,
        "translator_kwargs": parsed_translator_kwargs,
        "system_prompt": args.system_prompt,
        "sampling": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        },
        "prompt_fn": args.prompt_fn,
        "prompt_kwargs": parsed_prompt_kwargs,
        # Only meaningful when using the default prompt fn; left as the literal
        # template string for transparency in the canonical case.
        "prompt_template": None if args.prompt_fn else USER_TEMPLATE,
        "dataset": {
            "name": DATASET_NAME,
            "config": DEFAULT_CONFIG,
            "split": DEFAULT_SPLIT,
            "limit": args.limit,
        },
        "num_directions": len(directions),
    }
    path = output_dir / "manifest.json"
    history: list[dict] = []
    if path.exists():
        try:
            history = json.loads(path.read_text())
            if not isinstance(history, list):
                history = [history]
        except (OSError, json.JSONDecodeError):
            history = []
    history.append(entry)
    try:
        path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning("Could not write manifest: %s", e)


# ---------------------------- subcommands --------------------------------- #


def _do_translate(args) -> list[tuple[str, str]]:
    from bouquet_eval.io import direction_path, is_complete
    from bouquet_eval.runner import run_translation

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    directions = _resolve_directions(args)
    logger.info("Resolved %d direction(s).", len(directions))

    todo = [(s, t) for s, t in directions if not is_complete(direction_path(output_dir, s, t))]
    if not todo:
        logger.info("All directions already complete.")
        return directions

    translator = _build_translator(args)
    prompt_fn = _build_prompt_fn(args)
    _write_manifest(args, output_dir, directions)
    run_translation(
        translator=translator,
        directions=todo,
        output_dir=output_dir,
        limit=args.limit,
        prompt_fn=prompt_fn,
    )
    return directions


def _do_score(args, directions: list[tuple[str, str]] | None = None) -> None:
    import pandas as pd

    from bouquet_eval.io import direction_path, read_jsonl

    output_dir = Path(args.output_dir)
    metrics = {m.strip() for m in args.metrics.split(",") if m.strip()}
    valid = {"chrf", "metricx", "glotlid"}
    bad = metrics - valid
    if bad:
        raise SystemExit(f"Unknown metrics: {sorted(bad)}; valid={sorted(valid)}.")

    if directions is None:
        files = sorted(output_dir.glob("*-*.jsonl"))
        if not files:
            raise SystemExit(f"No translation JSONL files found in {output_dir}.")
        directions = []
        for f in files:
            stem = f.stem
            if "-" not in stem:
                continue
            s, t = stem.split("-", 1)
            directions.append((s, t))

    # Load all rows up front so we can run metric models once over the union.
    all_rows: list[dict] = []
    for s, t in directions:
        p = direction_path(output_dir, s, t)
        if not p.exists():
            logger.warning("[score] missing %s, skipping", p)
            continue
        all_rows.extend(read_jsonl(p))
    if not all_rows:
        raise SystemExit("No rows to score.")

    df = pd.DataFrame(all_rows)
    logger.info(
        "Scoring %d rows across %d directions with metrics=%s",
        len(df),
        df.groupby(["src_lang", "tgt_lang"]).ngroups,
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
        scores = scorer.score(
            df["mt_text"].tolist(),
            sources=df["src_text"].tolist(),
            references=None if args.metricx_qe else df["ref_text"].tolist(),
            progress_bar=True,
        )
        df["metricx"] = scores

    # Per-direction summary
    metric_cols = [c for c in ("chrfpp", "metricx", "glotlid_score") if c in df.columns]
    summary = (
        df.groupby(["src_lang", "tgt_lang"])[metric_cols].mean().reset_index()
        if metric_cols
        else df.groupby(["src_lang", "tgt_lang"]).size().rename("n").reset_index()
    )
    out_csv = output_dir / "scores.csv"
    summary.to_csv(out_csv, index=False)
    logger.info("Wrote per-direction scores to %s", out_csv)

    # Per-row outputs (optional but cheap and useful)
    full_parquet = output_dir / "scored_rows.parquet"
    df.to_parquet(full_parquet, index=False)
    logger.info("Wrote per-row scores to %s", full_parquet)

    # Print a tiny aggregate so users see something useful immediately.
    if metric_cols:
        agg = df[metric_cols].mean()
        print("\n=== Aggregate (mean over all rows) ===")
        for k, v in agg.items():
            print(f"  {k:>16}: {v:.4f}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Defensive: seed Python/numpy/torch RNGs at process start so any custom
    # translator or prompt-fn that touches randomness inherits a stable seed.
    # vLLM is additionally seeded via its own LLM/SamplingParams.seed below.
    seed = getattr(args, "seed", None)
    if seed is not None:
        from bouquet_eval.translate import seed_everything

        seed_everything(int(seed))
    if args.cmd == "translate":
        _do_translate(args)
    elif args.cmd == "score":
        _do_score(args)
    elif args.cmd == "run":
        directions = _do_translate(args)
        _do_score(args, directions=directions)
    else:
        raise SystemExit(f"Unknown command {args.cmd!r}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
