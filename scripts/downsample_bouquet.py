#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Downsample a multiway-parallel BOUQuET split with two-way balance.

Standalone dependencies: datasets, numpy (and datasets' Parquet dependencies).
No bouquet_eval imports or installed BOUQuET package are needed.

Example:
    python downsample_bouquet.py --config benchmark_sentence_level --split test \
        --direction-type english-centric --items-per-direction 10 --seed 42 \
        --output bouquet-small.parquet

Filtering happens BEFORE sampling. Every retained direction gets k distinct
items; each item ID is used in floor(D*k/N) or ceil(D*k/N) directions, where D
is the retained direction count and N the common item-ID population. Directions
and IDs are sorted before assigning randomized cyclic offsets, so selection is
independent of input row ordering. Output rows retain their original order and
all original columns. This balances direction/ID incidence, not text domains.

Each direction's marginal sample is uniform without replacement. The joint
sample is randomized cyclic, not uniform over all balanced incidence matrices.
The selected directions must share the same non-null, unique-per-direction IDs;
nonparallel inputs fail explicitly instead of silently dropping data.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

DIRECTION_TYPES = ("all", "into-english", "out-of-english", "english-centric", "non-english")
ENGLISH = "eng_Latn"


def matches_direction(src: str, tgt: str, direction_type: str) -> bool:
    """English-centric excludes English-to-English; non-English excludes both sides."""
    if direction_type == "all":
        return True
    if direction_type == "into-english":
        return tgt == ENGLISH and src != ENGLISH
    if direction_type == "out-of-english":
        return src == ENGLISH and tgt != ENGLISH
    if direction_type == "english-centric":
        return (src == ENGLISH) != (tgt == ENGLISH)
    if direction_type == "non-english":
        return src != ENGLISH and tgt != ENGLISH
    raise ValueError(f"Unknown direction type: {direction_type}")


def index_directions(dataset, direction_type: str, id_column: str):
    """Project only metadata while indexing; do not materialize all text in Python."""
    required = {"src_lang", "tgt_lang", id_column}
    missing = required - set(dataset.column_names)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    directions: dict[tuple[str, str], dict[str, int]] = {}
    metadata = dataset.select_columns(["src_lang", "tgt_lang", id_column])
    offset = 0
    for batch in metadata.iter(batch_size=65_536):
        for j, (src, tgt, uid) in enumerate(
            zip(batch["src_lang"], batch["tgt_lang"], batch[id_column], strict=True)
        ):
            if not isinstance(src, str) or not src or not isinstance(tgt, str) or not tgt:
                raise ValueError(f"Invalid language code at input row {offset + j}")
            if not matches_direction(src, tgt, direction_type):
                continue
            if not isinstance(uid, str) or not uid.strip():
                raise ValueError(
                    f"Expected a non-empty string in {id_column!r} at input row {offset + j}"
                )
            rows = directions.setdefault((src, tgt), {})
            if uid in rows:
                raise ValueError(f"Duplicate {id_column}={uid!r} in direction {src}->{tgt}")
            rows[uid] = offset + j
        offset += len(batch["src_lang"])
    if not directions:
        raise ValueError(f"No directions remain after filtering with {direction_type!r}")
    return directions


def two_way_sample(directions, items_per_direction: int, seed: int):
    """Return original row indices and exposure counts over the ENTIRE ID population."""
    if items_per_direction <= 0:
        raise ValueError("items_per_direction must be positive")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if not directions:
        raise ValueError("No directions to sample")
    ordered_directions = sorted(directions)
    reference = directions[ordered_directions[0]]
    ids = sorted(reference)
    population = set(ids)
    for src, tgt in ordered_directions:
        actual = set(directions[(src, tgt)])
        if actual != population:
            raise ValueError(
                f"Directions are not fully parallel: {src}->{tgt} has "
                f"{len(population - actual)} missing and {len(actual - population)} extra IDs "
                "relative to the first direction. No intersection or truncation was applied."
            )
    n = len(ids)
    k = items_per_direction
    if k > n:
        raise ValueError(f"Requested {k} items per direction, but only {n} are available")
    d = len(ordered_directions)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    offsets = (np.arange(d, dtype=np.int64) * n // d)[rng.permutation(d)]
    exposures = np.zeros(n, dtype=np.int64)
    selected = []
    positions = np.arange(k, dtype=np.int64)
    for direction, shift in zip(ordered_directions, offsets, strict=True):
        chosen = permutation[(shift + positions) % n]
        exposures[chosen] += 1
        selected.extend(directions[direction][ids[i]] for i in chosen)
    # Explicit invariants; do not silently produce an approximately balanced file.
    if len(selected) != d * k or len(set(selected)) != len(selected):
        raise RuntimeError("Internal error: sample does not contain k distinct rows per direction")
    if int(exposures.min()) != d * k // n or int(exposures.max()) != (d * k + n - 1) // n:
        raise RuntimeError("Internal error: sentence-ID exposure is not two-way balanced")
    return sorted(selected), exposures


def describe_counts(values) -> dict:
    values = np.asarray(list(values), dtype=np.int64)
    return {
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "histogram": {str(k): int(v) for k, v in sorted(Counter(values.tolist()).items())},
    }


def save_parquet(dataset, output: Path, overwrite: bool) -> None:
    """Stage locally beside the destination, then publish a complete Parquet file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".parquet", dir=output.parent
    )
    os.close(fd)
    try:
        dataset.to_parquet(temporary)
        if overwrite:
            os.replace(temporary, output)
        else:
            # Atomic create-if-absent: no race can overwrite an existing destination.
            os.link(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="facebook/bouquet", help="Hugging Face dataset ID")
    parser.add_argument(
        "--config", default="benchmark_sentence_level", help="Hugging Face dataset configuration"
    )
    parser.add_argument("--split", default="test", help="Hugging Face dataset split")
    parser.add_argument("--revision", help="Optional pinned Hugging Face dataset revision")
    parser.add_argument("--direction-type", choices=DIRECTION_TYPES, default="all")
    parser.add_argument("--items-per-direction", type=positive_int, required=True)
    parser.add_argument("--seed", type=nonnegative_int, default=0)
    parser.add_argument("--id-column", default="uniq_id", help="Shared multiway item-ID column")
    parser.add_argument("--output", type=Path, required=True, help="Destination Parquet file")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    args = parser.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists: {args.output}. Use --overwrite to replace it.")

    from datasets import load_dataset  # lazy: --help does not load the dataset stack

    dataset = load_dataset(args.dataset, name=args.config, split=args.split, revision=args.revision)
    try:
        directions = index_directions(dataset, args.direction_type, args.id_column)
        indices, exposures = two_way_sample(directions, args.items_per_direction, args.seed)
        sampled = dataset.select(indices)
        save_parquet(sampled, args.output, args.overwrite)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    eligible_rows = sum(len(rows) for rows in directions.values())
    src_counts = Counter()
    tgt_counts = Counter()
    type_counts = Counter()
    for src, tgt in directions:
        src_counts[src] += args.items_per_direction
        tgt_counts[tgt] += args.items_per_direction
        label = (
            "into-english"
            if tgt == ENGLISH and src != ENGLISH
            else "out-of-english"
            if src == ENGLISH and tgt != ENGLISH
            else "non-english"
            if src != ENGLISH and tgt != ENGLISH
            else "english-to-english"
        )
        type_counts[label] += args.items_per_direction
    stats = {
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "direction_type": args.direction_type,
        "seed": args.seed,
        "id_column": args.id_column,
        "input_rows": len(dataset),
        "eligible_rows": eligible_rows,
        "sampled_rows": len(sampled),
        "retained_fraction_of_eligible": len(sampled) / eligible_rows,
        "downsampling_factor": eligible_rows / len(sampled),
        "directions": len(directions),
        "items_per_direction": args.items_per_direction,
        "rows_per_direction": describe_counts([args.items_per_direction] * len(directions)),
        "available_item_ids": len(exposures),
        "sampled_unique_item_ids": int(np.count_nonzero(exposures)),
        "item_id_exposure_including_unselected": describe_counts(exposures),
        "source_languages": len(src_counts),
        "target_languages": len(tgt_counts),
        "rows_per_source_language": describe_counts(src_counts.values()),
        "rows_per_target_language": describe_counts(tgt_counts.values()),
        "sampled_rows_by_direction_type": dict(sorted(type_counts.items())),
        "columns": sampled.column_names,
        "output": str(args.output.resolve()),
        "output_bytes": args.output.stat().st_size,
    }
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
