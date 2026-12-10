# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Network-free tests for benchmark configurations and optional row IDs."""

import pytest
from datasets import Dataset

from bouquet_eval import data


@pytest.fixture
def stub_dataset(monkeypatch):
    data._direction_index.cache_clear()

    def install(rows):
        ds = Dataset.from_list(rows)
        monkeypatch.setattr(data, "_load_full", lambda **kwargs: ds)
        return ds

    yield install
    data._direction_index.cache_clear()


def _rows():
    return [
        {
            "src_lang": src,
            "tgt_lang": tgt,
            "src_text": text,
            "tgt_text": text.upper(),
            "uniq_id": uid,
        }
        for src, tgt, text, uid in [
            ("eng_Latn", "fra_Latn", "first", "P2-S1"),
            ("fra_Latn", "eng_Latn", "other direction", "P1-S1"),
            ("eng_Latn", "fra_Latn", "second", "P2-S2"),
            ("eng_Latn", "fra_Latn", "third", "P3-S1"),
        ]
    ]


def test_config_for_level():
    assert data.config_for_level() == data.DEFAULT_CONFIG
    assert data.config_for_level("sentence") == "benchmark_sentence_level"
    assert data.config_for_level("paragraph") == "benchmark_paragraph_level"
    with pytest.raises(ValueError, match="Unknown translation level"):
        data.config_for_level("word")


@pytest.mark.parametrize("limit", [None, 0, 1, 2])
def test_load_direction_preserves_id_alignment(stub_dataset, limit):
    stub_dataset(_rows())
    expected = [
        data.Pair("first", "FIRST", "P2-S1"),
        data.Pair("second", "SECOND", "P2-S2"),
        data.Pair("third", "THIRD", "P3-S1"),
    ]
    assert data.load_direction("eng_Latn", "fra_Latn", limit=limit) == expected[:limit]
    assert data.load_direction("missing", "direction") == []


def test_load_direction_without_ids(stub_dataset):
    rows = _rows()
    for row in rows:
        del row["uniq_id"]
    stub_dataset(rows)
    assert data.load_direction("eng_Latn", "fra_Latn", limit=2) == [
        data.Pair("first", "FIRST"),
        data.Pair("second", "SECOND"),
    ]


@pytest.mark.parametrize("uid", [None, ""])
def test_load_direction_with_null_or_empty_id(stub_dataset, uid):
    rows = _rows()[:1]
    rows[0]["uniq_id"] = uid
    stub_dataset(rows)
    assert data.load_direction("eng_Latn", "fra_Latn") == [data.Pair("first", "FIRST", uid)]


def test_direction_index_is_separate_for_each_config(monkeypatch):
    configs = {
        "benchmark_sentence_level": Dataset.from_list(_rows()[:1]),
        "benchmark_paragraph_level": Dataset.from_list(_rows()[1:2]),
    }
    monkeypatch.setattr(data, "_load_full", lambda config, split: configs[config])
    data._direction_index.cache_clear()
    try:
        assert data.list_directions() == [("eng_Latn", "fra_Latn")]
        assert list(data.select_directions(config="benchmark_paragraph_level")) == [
            ("fra_Latn", "eng_Latn")
        ]
        assert data.list_directions() == [("eng_Latn", "fra_Latn")]
    finally:
        data._direction_index.cache_clear()
