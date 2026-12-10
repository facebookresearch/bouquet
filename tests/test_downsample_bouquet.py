# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Network-free tests for the standalone two-way sampling script."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "downsample_bouquet.py"
spec = importlib.util.spec_from_file_location("downsample_bouquet", SCRIPT)
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)


@pytest.fixture
def dataset():
    directions = [
        ("eng_Latn", "fra_Latn"),
        ("fra_Latn", "eng_Latn"),
        ("eng_Latn", "deu_Latn"),
        ("deu_Latn", "eng_Latn"),
        ("fra_Latn", "deu_Latn"),
        ("deu_Latn", "fra_Latn"),
    ]
    return Dataset.from_list(
        [
            {
                "src_lang": src,
                "tgt_lang": tgt,
                "uniq_id": f"P001-S{i}",
                "src_text": f"{src} sentence {i}",
                "tgt_text": f"{tgt} sentence {i}",
                "extra": {"position": i},
            }
            for src, tgt in directions
            for i in range(11)
        ]
    )


@pytest.mark.parametrize(
    "kind,count",
    [
        ("all", 6),
        ("into-english", 2),
        ("out-of-english", 2),
        ("english-centric", 4),
        ("non-english", 2),
    ],
)
def test_filter_and_exact_balance(dataset, kind, count):
    index = sampler.index_directions(dataset, kind, "uniq_id")
    assert len(index) == count
    rows, exposures = sampler.two_way_sample(index, 4, 7)
    sample = dataset.select(rows)
    counts = Counter(zip(sample["src_lang"], sample["tgt_lang"], strict=True))
    assert len(sample) == count * 4
    assert set(counts.values()) == {4}
    assert int(exposures.sum()) == count * 4
    assert exposures.max() - exposures.min() <= 1
    assert rows == sorted(rows)
    assert all(sampler.matches_direction(s, t, kind) for s, t in counts)


@pytest.mark.parametrize("d,n", [(1, 1), (1, 7), (3, 5), (5, 3), (11, 2), (13, 17)])
def test_balance_for_all_budgets(d, n):
    index = {(str(i), "target"): {f"id{j}": i * n + j for j in range(n)} for i in range(d)}
    for k in range(1, n + 1):
        for seed in (0, 1, 42):
            selected, counts = sampler.two_way_sample(index, k, seed)
            assert len(selected) == len(set(selected)) == d * k
            assert counts.sum() == d * k
            assert counts.min() == d * k // n
            assert counts.max() == (d * k + n - 1) // n


def test_reproducible_and_row_order_independent(dataset):
    index = sampler.index_directions(dataset, "all", "uniq_id")
    a, ae = sampler.two_way_sample(index, 4, 29)
    b, be = sampler.two_way_sample(index, 4, 29)
    c, _ = sampler.two_way_sample(index, 4, 30)
    assert a == b and np.array_equal(ae, be)
    assert a != c
    shuffled = dataset.select(np.random.default_rng(1).permutation(len(dataset)).tolist())
    other, _ = sampler.two_way_sample(sampler.index_directions(shuffled, "all", "uniq_id"), 4, 29)

    def keys(ds):
        return set(zip(ds["src_lang"], ds["tgt_lang"], ds["uniq_id"], strict=True))

    assert keys(dataset.select(a)) == keys(shuffled.select(other))
    full, _ = sampler.two_way_sample(index, 11, 29)
    assert full == list(range(len(dataset)))


def test_different_budgets_are_nested(dataset):
    index = sampler.index_directions(dataset, "all", "uniq_id")
    a, _ = sampler.two_way_sample(index, 3, 8)
    b, _ = sampler.two_way_sample(index, 7, 8)
    assert set(a) <= set(b)


@pytest.mark.parametrize(
    "k,seed,message", [(0, 0, "positive"), (12, 0, "only 11"), (1, -1, "nonnegative")]
)
def test_invalid_parameters(dataset, k, seed, message):
    with pytest.raises(ValueError, match=message):
        sampler.two_way_sample(sampler.index_directions(dataset, "all", "uniq_id"), k, seed)


def test_nonparallel_and_duplicate_ids_rejected(dataset):
    partial = dataset.select(range(len(dataset) - 1))
    with pytest.raises(ValueError, match="not fully parallel"):
        sampler.two_way_sample(sampler.index_directions(partial, "all", "uniq_id"), 3, 0)
    duplicate = Dataset.from_list([dataset[0], dataset[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        sampler.index_directions(duplicate, "all", "uniq_id")


@pytest.mark.parametrize("uid", [None, "", "  "])
def test_missing_ids_rejected(dataset, uid):
    row = dict(dataset[0])
    row["uniq_id"] = uid
    with pytest.raises(ValueError, match="non-empty string"):
        sampler.index_directions(Dataset.from_list([row]), "all", "uniq_id")


def test_missing_columns_empty_filter_and_identity_directions(dataset):
    with pytest.raises(ValueError, match="Missing required"):
        sampler.index_directions(dataset.remove_columns("uniq_id"), "all", "uniq_id")
    with pytest.raises(ValueError, match="No directions"):
        sampler.index_directions(dataset.select([0]), "into-english", "uniq_id")
    for kind in ("into-english", "out-of-english", "english-centric", "non-english"):
        assert not sampler.matches_direction("eng_Latn", "eng_Latn", kind)
    assert sampler.matches_direction("eng_Latn", "eng_Latn", "all")


def test_cli_preserves_columns_and_prints_stats(dataset, tmp_path, monkeypatch, capsys):
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return dataset

    monkeypatch.setattr("datasets.load_dataset", load)
    output = tmp_path / "nested" / "sample.parquet"
    argv = [
        "--dataset",
        "facebook/bouquet",
        "--config",
        "benchmark_paragraph_level",
        "--split",
        "test",
        "--revision",
        "test-revision",
        "--direction-type",
        "english-centric",
        "--items-per-direction",
        "3",
        "--seed",
        "42",
        "--output",
        str(output),
    ]
    assert sampler.main(argv) == 0
    stats = json.loads(capsys.readouterr().out)
    assert calls == [
        (
            "facebook/bouquet",
            {"name": "benchmark_paragraph_level", "split": "test", "revision": "test-revision"},
        )
    ]
    assert stats["input_rows"] == 66 and stats["eligible_rows"] == 44
    assert stats["sampled_rows"] == 12 and stats["directions"] == 4
    assert stats["rows_per_direction"]["min"] == stats["rows_per_direction"]["max"] == 3
    assert (
        stats["item_id_exposure_including_unselected"]["max"]
        - stats["item_id_exposure_including_unselected"]["min"]
        <= 1
    )
    assert stats["columns"] == dataset.column_names
    saved = pq.read_table(output).to_pylist()
    index = sampler.index_directions(dataset, "english-centric", "uniq_id")
    chosen, _ = sampler.two_way_sample(index, 3, 42)
    assert saved == dataset.select(chosen).to_list()
    original = output.read_bytes()
    with pytest.raises(SystemExit) as exc:
        sampler.main(argv)
    assert exc.value.code == 2 and output.read_bytes() == original
    assert len(calls) == 1  # reject existing destination before fetching
    assert sampler.main(argv + ["--overwrite"]) == 0
    assert not list(output.parent.glob(".sample.parquet.*"))


def test_failed_write_leaves_no_destination(tmp_path):
    class Broken:
        def to_parquet(self, path):
            Path(path).write_text("partial")
            raise OSError("write failed")

    out = tmp_path / "result.parquet"
    with pytest.raises(OSError, match="write failed"):
        sampler.save_parquet(Broken(), out, False)
    assert not out.exists() and not list(tmp_path.iterdir())


def test_atomic_no_overwrite(dataset, tmp_path):
    out = tmp_path / "existing.parquet"
    out.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        sampler.save_parquet(dataset.select([0]), out, False)
    assert out.read_bytes() == b"keep me"
