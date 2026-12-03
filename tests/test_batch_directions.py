# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Offline regression tests for sampled configs and cross-direction batching.

Only Hub loading, translator construction and RNG seeding are replaced. CLI
selection, dataset adapters, runner, atomic writes, scoring and aggregation are
real. The scoring cases use CPU-only ChrF++ and skip if sacrebleu is unavailable.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import pytest
from datasets import Dataset

from bouquet_eval import data
from bouquet_eval.cli import (
    _build_dataset,
    _resolve_translation_settings,
    build_parser,
    main,
)
from bouquet_eval.datasets import BouquetDataset
from bouquet_eval.io import append_json_history, direction_path, read_jsonl
from bouquet_eval.prompt import build_prompts
from bouquet_eval.runner import run_translation
from bouquet_eval.translate import TranslationResult

FULL = "benchmark_sentence_level"
PARAGRAPH = "benchmark_paragraph_level"
MICRO = "benchmark_sentence_level_micro"
MINI = "benchmark_sentence_level_mini"
DIRECTIONS = [
    ("deu_Latn", "eng_Latn"),
    ("eng_Latn", "deu_Latn"),
    ("eng_Latn", "fra_Latn"),
    ("fra_Latn", "eng_Latn"),
]
SIZES = [3, 1, 2, 4]


class RecordingTranslator:
    def __init__(self):
        self.calls = []
        self.responses = {}

    def translate(self, prompts):
        self.calls.append(list(prompts))
        return [self.responses[prompt] for prompt in prompts]


@pytest.fixture
def offline(monkeypatch):
    """Use real HF indexing/select with deliberately interleaved, unequal groups."""
    loaded = []
    tables = {}

    def load(config=FULL, split="test"):
        loaded.append((config, split))
        if (config, split) not in tables:
            rows = []
            for i in range(max(SIZES)):
                for (src, tgt), size in zip(DIRECTIONS, SIZES, strict=True):
                    if i >= size:
                        continue
                    text = f"{config}/{split}/{src}/{tgt}/{i}. First line.\nSecond line."
                    rows.append(
                        {
                            "src_lang": src,
                            "tgt_lang": tgt,
                            "src_text": text,
                            "tgt_text": text,
                            "uniq_id": None if i == 1 else f"{split}:{src}:{tgt}:{i}",
                        }
                    )
            tables[config, split] = Dataset.from_list(rows)
            for row in rows:
                prompt = build_prompts(row["src_lang"], row["tgt_lang"], [row["src_text"]])[0]
                translator.responses[prompt] = row["src_text"]
        return tables[config, split]

    translator = RecordingTranslator()
    factory = Mock(return_value=translator)
    monkeypatch.setattr(data, "_load_full", load)
    monkeypatch.setattr("bouquet_eval.translate.make_translator", factory)
    monkeypatch.setattr("bouquet_eval.translate.seed_everything", lambda seed: None)
    data._direction_index.cache_clear()
    try:
        yield translator, factory, loaded
    finally:
        data._direction_index.cache_clear()


def argv(out, config=None, *, cmd="translate", split=None, selection=None):
    args = [cmd, "--backend", "vllm", "--model", "offline-fake", "--output-dir", str(out)]
    args += ["--all"] if selection is None else selection
    if config is not None:
        args += ["--dataset-config", config]
    if split is not None:
        args += ["--dataset-split", split]
    if cmd == "run":
        args += ["--metrics", "chrf"]
    return args


def snapshot(out):
    return {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}


def expected_rows(src, tgt, config=FULL, split="test", *, provenance=False, limit=None):
    rows = []
    size = SIZES[DIRECTIONS.index((src, tgt))]
    for i in range(size if limit is None else min(size, limit)):
        text = f"{config}/{split}/{src}/{tgt}/{i}. First line.\nSecond line."
        row = {
            "src_lang": src,
            "tgt_lang": tgt,
            "src_text": text,
            "ref_text": text,
            "mt_text": text,
        }
        if i != 1:
            row["uniq_id"] = f"{split}:{src}:{tgt}:{i}"
        if provenance:
            row.update(dataset_id=data.DATASET_NAME, dataset_split=split, dataset_config=config)
        rows.append(row)
    return rows


def test_parser_exact_configs_levels_and_boolean_defaults(tmp_path):
    parser = build_parser()
    args = parser.parse_args(argv(tmp_path))
    assert args.dataset_config is None
    assert args.level is None
    assert args.batch_directions is None
    assert _resolve_translation_settings(args) == FULL
    assert args.level == "sentence"
    assert args.batch_directions is False
    assert _build_dataset(args) is None
    for config, level, batched in [
        (FULL, "sentence", False),
        (PARAGRAPH, "paragraph", False),
        (MICRO, "sentence", True),
        (MINI, "sentence", True),
    ]:
        for flag, override in [
            (None, batched),
            ("--batch-directions", True),
            ("--no-batch-directions", False),
        ]:
            parsed = parser.parse_args(argv(tmp_path, config) + ([flag] if flag else []))
            assert _resolve_translation_settings(parsed) == config
            assert parsed.level == level
            assert parsed.batch_directions is override
            adapter = _build_dataset(parsed)
            assert isinstance(adapter, BouquetDataset)
            assert adapter.metadata() == {
                "name": data.DATASET_NAME,
                "config": config,
                "split": "test",
            }
    paragraph = parser.parse_args(argv(tmp_path) + ["--level", "paragraph"])
    assert _resolve_translation_settings(paragraph) == PARAGRAPH
    assert paragraph.batch_directions is False
    for invalid in ("micro", "mini", "full", "benchmark_sentence_level_micro_extra"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(argv(tmp_path, invalid))
        assert exc.value.code == 2


@pytest.mark.parametrize(
    "config,extra",
    [
        (MICRO, ["--level", "paragraph"]),
        (MINI, ["--level", "paragraph"]),
        (FULL, ["--level", "paragraph"]),
        (PARAGRAPH, ["--level", "sentence"]),
        (MICRO, ["--dataset", "parquet"]),
    ],
)
def test_explicit_conflicts_fail_before_model(tmp_path, offline, config, extra):
    _, factory, loaded = offline
    with pytest.raises(SystemExit, match="conflicts|requires --dataset bouquet"):
        main(argv(tmp_path, config) + extra)
    factory.assert_not_called()
    assert loaded == []
    assert not list(tmp_path.glob("*.jsonl"))
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("config,split", [(MICRO, "dev"), (MINI, "test")])
def test_sampled_run_translates_scores_and_aggregates_once(tmp_path, offline, config, split):
    pytest.importorskip("sacrebleu")
    import pandas as pd

    translator, factory, loaded = offline
    args = argv(tmp_path, config, cmd="run", split=split)
    assert main(args) == 0
    factory.assert_called_once()
    assert len(translator.calls) == 1
    assert len(translator.calls[0]) == sum(SIZES)
    assert set(loaded) == {(config, split)}
    for src, tgt in DIRECTIONS:
        expected = expected_rows(src, tgt, config, split, provenance=True)
        assert read_jsonl(direction_path(tmp_path, src, tgt)) == expected
        scored = pd.read_parquet(tmp_path / f"{src}-{tgt}.scored.parquet")
        assert scored.drop(columns=["chrfpp", "uniq_id"]).to_dict("records") == [
            {key: value for key, value in row.items() if key != "uniq_id"} for row in expected
        ]
        assert scored["uniq_id"].fillna("<missing>").tolist() == [
            row.get("uniq_id", "<missing>") for row in expected
        ]
        assert scored["chrfpp"].tolist() == pytest.approx([100.0] * len(expected))
    full = pd.read_parquet(tmp_path / "scored_rows.parquet")
    assert len(full) == sum(SIZES)
    assert full["dataset_config"].unique().tolist() == [config]
    assert full["dataset_split"].unique().tolist() == [split]
    assert full["chrfpp"].tolist() == pytest.approx([100.0] * sum(SIZES))
    summary = pd.read_csv(tmp_path / "scores.csv")
    assert list(zip(summary.src_lang, summary.tgt_lang, strict=True)) == DIRECTIONS
    history = json.loads((tmp_path / "manifest.json").read_text())
    assert [entry["phase"] for entry in history] == ["translate", "score"]
    assert history[0]["dataset"] == {
        "name": data.DATASET_NAME,
        "config": config,
        "split": split,
        "level": "sentence",
        "limit": None,
    }
    assert history[0]["batch_directions"] is True
    assert history[0]["dataset_config_explicit"] is True
    before = snapshot(tmp_path)
    factory.reset_mock()
    assert main(args) == 0
    factory.assert_not_called()
    assert len(translator.calls) == 1
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "config,flag,call_sizes",
    [
        (MICRO, "--no-batch-directions", SIZES),
        (MINI, "--no-batch-directions", SIZES),
        (FULL, "--batch-directions", [sum(SIZES)]),
    ],
)
def test_cli_batch_override_preserves_rows(tmp_path, offline, config, flag, call_sizes):
    translator, _, _ = offline
    assert main(argv(tmp_path, config) + [flag]) == 0
    assert [len(call) for call in translator.calls] == call_sizes
    for src, tgt in DIRECTIONS:
        assert read_jsonl(direction_path(tmp_path, src, tgt)) == expected_rows(
            src, tgt, config, provenance=True
        )
    history = json.loads((tmp_path / "manifest.json").read_text())
    assert history[0]["batch_directions"] is (flag == "--batch-directions")


def test_default_full_is_per_direction_and_exactly_legacy(tmp_path, offline):
    translator, _, loaded = offline
    assert main(argv(tmp_path)) == 0
    assert [len(call) for call in translator.calls] == SIZES
    assert set(loaded) == {(FULL, "test")}
    for src, tgt in DIRECTIONS:
        assert read_jsonl(direction_path(tmp_path, src, tgt)) == expected_rows(src, tgt)
    entry = json.loads((tmp_path / "manifest.json").read_text())[0]
    assert entry["dataset"]["config"] == FULL
    assert entry["batch_directions"] is False
    assert entry["dataset_config_explicit"] is False


@pytest.mark.parametrize(
    "selection,selected",
    [
        (["--src-lang", "eng_Latn"], DIRECTIONS[1:3]),
        (
            ["--directions", ",".join(f"{s}-{t}" for s, t in reversed(DIRECTIONS))],
            list(reversed(DIRECTIONS)),
        ),
    ],
)
def test_sharded_run_filters_once_and_scores_every_selected_direction(
    tmp_path, offline, selection, selected
):
    pytest.importorskip("sacrebleu")
    import pandas as pd

    translator, _, _ = offline
    seen = []
    for i in range(2):
        shard_dirs = selected[i::2]
        args = argv(tmp_path, MICRO, cmd="run", split="dev", selection=selection)
        assert main(args + ["--shard", f"{i}/2"]) == 0
        assert len(translator.calls) == i + 1
        expected_prompts = [
            prompt
            for src, tgt in shard_dirs
            for prompt in build_prompts(
                src,
                tgt,
                [p.src_text for p in data.load_direction(src, tgt, config=MICRO, split="dev")],
            )
        ]
        assert translator.calls[-1] == expected_prompts
        seen.extend(shard_dirs)
        assert {p.stem.removesuffix(".scored") for p in tmp_path.glob("*.scored.parquet")} == {
            f"{s}-{t}" for s, t in seen
        }
        assert not (tmp_path / "scores.csv").exists()
        assert not (tmp_path / "scored_rows.parquet").exists()
    assert len(seen) == len(set(seen)) == len(selected)
    assert main(["aggregate", "--output-dir", str(tmp_path)]) == 0
    full = pd.read_parquet(tmp_path / "scored_rows.parquet")
    assert len(full) == sum(SIZES[DIRECTIONS.index(d)] for d in selected)
    assert set(zip(full.src_lang, full.tgt_lang, strict=True)) == set(selected)


def test_runner_pools_in_input_order_slices_metadata_and_writes_atomically(
    tmp_path, offline, monkeypatch
):
    from bouquet_eval import io

    directions = [DIRECTIONS[3], DIRECTIONS[1], DIRECTIONS[0]]
    dataset = BouquetDataset(MICRO, "dev")
    prompts = [
        prompt
        for src, tgt in directions
        for prompt in build_prompts(
            src, tgt, [p.src_text for p in dataset.load_direction(src, tgt)]
        )
    ]
    results = [
        TranslationResult(f"answer {i}", {"index": i, "prompt": prompt})
        if i % 2 == 0
        else f"answer {i}"
        for i, prompt in enumerate(prompts)
    ]
    translator = Mock()
    translator.translate.return_value = results
    replacements = []
    replace = io.os.replace

    def checked_replace(source, destination):
        assert str(source).endswith(".tmp")
        assert io.is_complete(source)
        assert not destination.exists()
        replacements.append(destination)
        replace(source, destination)

    monkeypatch.setattr(io.os, "replace", checked_replace)
    assert (
        run_translation(
            translator,
            iter(directions),
            tmp_path,
            dataset=dataset,
            batch_directions=True,
            progress=False,
        )
        == directions
    )
    translator.translate.assert_called_once_with(prompts)
    assert replacements == [direction_path(tmp_path, *d) for d in directions]
    offset = 0
    for src, tgt in directions:
        rows = read_jsonl(direction_path(tmp_path, src, tgt))
        pairs = dataset.load_direction(src, tgt)
        assert [row["src_text"] for row in rows] == [pair.src_text for pair in pairs]
        for row in rows:
            assert row["mt_text"] == f"answer {offset}"
            assert row["dataset_config"] == MICRO
            assert row["dataset_split"] == "dev"
            if offset % 2 == 0:
                assert row["metadata"] == {"index": offset, "prompt": prompts[offset]}
            else:
                assert "metadata" not in row
            offset += 1
    assert not list(tmp_path.glob("*.tmp"))


def test_runner_resume_pools_only_unfinished_and_validates_config(tmp_path, offline):
    translator, _, _ = offline
    dataset = BouquetDataset(MICRO, "dev")
    done = DIRECTIONS[2]
    assert run_translation(translator, [done], tmp_path, dataset=dataset, progress=False) == [done]
    before = direction_path(tmp_path, *done).read_bytes()
    translator.calls.clear()
    remaining = [d for d in DIRECTIONS if d != done]
    assert (
        run_translation(
            translator, DIRECTIONS, tmp_path, dataset=dataset, batch_directions=True, progress=False
        )
        == remaining
    )
    assert len(translator.calls) == 1
    assert len(translator.calls[0]) == sum(SIZES) - SIZES[2]
    assert all(f"/{done[0]}/{done[1]}/" not in p for p in translator.calls[0])
    assert direction_path(tmp_path, *done).read_bytes() == before
    translator.calls.clear()
    assert (
        run_translation(
            translator, DIRECTIONS, tmp_path, dataset=dataset, batch_directions=True, progress=False
        )
        == []
    )
    assert translator.calls == []
    original = snapshot(tmp_path)
    with pytest.raises(ValueError, match="dataset/split/limit"):
        run_translation(
            translator,
            DIRECTIONS,
            tmp_path,
            dataset=BouquetDataset(MINI, "dev"),
            batch_directions=True,
            progress=False,
        )
    assert translator.calls == []
    assert snapshot(tmp_path) == original


@pytest.mark.parametrize("field", ["name", "config", "split", "limit"])
def test_cli_identity_mismatch_rejects_even_disjoint_direction_before_model(
    tmp_path, offline, field
):
    _, factory, _ = offline
    first = ["--directions", "deu_Latn-eng_Latn"]
    assert main(argv(tmp_path, MICRO, split="dev", selection=first) + ["--limit", "1"]) == 0
    retry_config, retry_split, retry_limit = MICRO, "dev", "1"
    if field == "name":
        manifest = tmp_path / "manifest.json"
        history = json.loads(manifest.read_text())
        history[0]["dataset"]["name"] = "another/bouquet"
        manifest.write_text(json.dumps(history))
    elif field == "config":
        retry_config = MINI
    elif field == "split":
        retry_split = "test"
    else:
        retry_limit = "2"
    before = snapshot(tmp_path)
    factory.reset_mock()
    with pytest.raises(ValueError, match="different dataset/config/split/limit"):
        main(
            argv(
                tmp_path,
                retry_config,
                split=retry_split,
                selection=["--directions", "eng_Latn-fra_Latn"],
            )
            + ["--limit", retry_limit]
        )
    factory.assert_not_called()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("config", [MICRO, MINI, FULL, PARAGRAPH])
def test_default_full_cannot_bypass_previous_config_guard(tmp_path, offline, config):
    _, factory, _ = offline
    extra = ["--limit", "1"] if config == FULL else []
    assert main(argv(tmp_path, config) + extra) == 0
    entry = json.loads((tmp_path / "manifest.json").read_text())[0]
    assert entry["dataset_config_explicit"] is True
    before = snapshot(tmp_path)
    factory.reset_mock()
    with pytest.raises(ValueError, match="different dataset/config/split/limit"):
        main(argv(tmp_path))
    factory.assert_not_called()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "occupied",
    [
        "eng_Latn-fra_Latn.jsonl",
        "eng_Latn-fra_Latn.scored.parquet",
        "scores.csv",
        "scored_rows.parquet",
    ],
)
def test_explicit_config_rejects_unknown_occupied_root(tmp_path, offline, occupied):
    _, factory, loaded = offline
    (tmp_path / occupied).write_bytes(b"existing output must not be overwritten\n")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="Cannot establish the dataset identity"):
        main(argv(tmp_path, FULL))
    factory.assert_not_called()
    assert loaded == []
    assert snapshot(tmp_path) == before


def test_cli_locked_manifest_rechecks_identity_before_model(tmp_path, offline, monkeypatch):
    from bouquet_eval import io

    _, factory, _ = offline
    append = io.append_json_history
    competing = {
        "phase": "translate",
        "dataset": {"name": data.DATASET_NAME, "config": MINI, "split": "test", "limit": None},
    }
    validation_seen = []

    def raced_append(path, entry, *, validate=None):
        # The preflight saw an empty root; another worker claims it before the lock.
        append(path, competing)
        assert validate is not None

        def record_and_validate(history):
            validation_seen.extend(history)
            validate(history)

        append(path, entry, validate=record_and_validate)

    monkeypatch.setattr(io, "append_json_history", raced_append)
    with pytest.raises(ValueError, match="different dataset/config/split/limit"):
        main(argv(tmp_path, MICRO))
    factory.assert_not_called()
    assert validation_seen == [competing]
    assert json.loads((tmp_path / "manifest.json").read_text()) == [competing]
    assert not list(tmp_path.glob("*.jsonl"))
    assert not list(tmp_path.glob("*.tmp"))


def test_concurrent_history_validation_allows_only_one_identity(tmp_path):
    path = tmp_path / "manifest.json"
    barrier = Barrier(2)

    def claim(config):
        def validate(history):
            if any(entry["config"] != config for entry in history):
                raise ValueError("identity conflict")

        barrier.wait(timeout=5)
        try:
            append_json_history(path, {"config": config}, validate=validate)
        except ValueError:
            return config, False
        return config, True

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, [MICRO, MINI]))
    winners = [config for config, accepted in results if accepted]
    assert len(winners) == 1
    assert json.loads(path.read_text()) == [{"config": winners[0]}]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("delta", [-1, 1])
def test_batched_result_count_failure_writes_no_direction(tmp_path, offline, delta):
    dataset = BouquetDataset(MICRO, "dev")
    incomplete = direction_path(tmp_path, *DIRECTIONS[0])
    incomplete.write_text("{interrupted\n")
    before = snapshot(tmp_path)
    translator = Mock()
    translator.translate.side_effect = lambda prompts: ["wrong"] * (len(prompts) + delta)
    with pytest.raises(RuntimeError, match=r"outputs for 10 prompts across 4 direction"):
        run_translation(
            translator,
            DIRECTIONS,
            tmp_path,
            dataset=dataset,
            batch_directions=True,
            progress=False,
        )
    translator.translate.assert_called_once()
    assert snapshot(tmp_path) == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("config", [FULL, MICRO, MINI])
def test_resume_missing_config_provenance_is_legacy_full_only(tmp_path, offline, config):
    from bouquet_eval.io import write_jsonl

    translator, _, _ = offline
    dataset = BouquetDataset(config, "dev")
    direction = DIRECTIONS[0]
    assert run_translation(translator, [direction], tmp_path, dataset=dataset, progress=False) == [
        direction
    ]
    path = direction_path(tmp_path, *direction)
    rows = read_jsonl(path)
    for row in rows:
        del row["dataset_config"]
    write_jsonl(path, rows)
    before = snapshot(tmp_path)
    translator.calls.clear()
    if config == FULL:
        assert (
            run_translation(translator, [direction], tmp_path, dataset=dataset, progress=False)
            == []
        )
    else:
        with pytest.raises(ValueError, match="dataset/split/limit"):
            run_translation(translator, [direction], tmp_path, dataset=dataset, progress=False)
    assert translator.calls == []
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("kind", ["no-directions", "absent-direction", "zero-limit"])
def test_empty_inputs_never_call_translator_or_write_jsonl(tmp_path, offline, kind):
    translator = Mock()
    directions = (
        []
        if kind == "no-directions"
        else ([("spa_Latn", "eng_Latn")] if kind == "absent-direction" else DIRECTIONS)
    )
    assert (
        run_translation(
            translator,
            iter(directions),
            tmp_path,
            dataset=BouquetDataset(MICRO, "dev"),
            limit=0 if kind == "zero-limit" else None,
            batch_directions=True,
            progress=False,
        )
        == []
    )
    translator.translate.assert_not_called()
    assert snapshot(tmp_path) == {}
