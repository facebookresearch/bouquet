# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for the HF seq2seq adapters that don't require downloading models.

We test:
- The two prompt fns produce valid JSON with the expected shape.
- NLLBTranslator's ``_group_indices`` partitions correctly by (src, tgt).
- The translator + prompt-fn round-trip preserves ordering for MADLAD and Aya
  via a fake subclass that records what would be sent to the model.
"""

from __future__ import annotations

import json

import pytest

from bouquet_eval.translators.hf_seq2seq import (
    AyaTranslator,
    MadladTranslator,
    NLLBTranslator,
    _HFSeq2SeqBase,
    madlad_prompt,
    nllb_prompt,
)

# ---------- prompt fns ----------


def test_nllb_prompt_shape():
    raw = nllb_prompt("eng_Latn", "fra_Latn", "hello world")
    payload = json.loads(raw)
    assert payload == {"src": "eng_Latn", "tgt": "fra_Latn", "text": "hello world"}


def test_madlad_prompt_shape():
    raw = madlad_prompt("eng_Latn", "fra_Latn", "hello world")
    payload = json.loads(raw)
    # Source language must not leak through.
    assert payload == {"tgt": "fr", "text": "hello world"}


def test_nllb_prompt_preserves_unicode():
    raw = nllb_prompt("rus_Cyrl", "fra_Latn", "Привет, мир!")
    payload = json.loads(raw)
    assert payload["text"] == "Привет, мир!"


# ---------- a fake base that skips model loading ----------


class _FakeBase(_HFSeq2SeqBase):
    """Bypasses __init__ so we can exercise the dispatch logic without torch/HF."""

    def __init__(self) -> None:  # noqa: D401 — intentionally not calling super().__init__
        self.batch_size = 4
        self.calls: list[tuple[list[str], dict]] = []

    # We never actually call translate() on this, just the partitioning helpers.


# ---------- NLLB grouping ----------


class _FakeNLLB(NLLBTranslator):
    def __init__(self) -> None:  # noqa: D401
        self.batch_size = 4
        self._tgt_token_cache = {}


def test_nllb_group_indices_partitions_by_direction():
    prompts = [
        nllb_prompt("eng_Latn", "fra_Latn", "a"),
        nllb_prompt("eng_Latn", "deu_Latn", "b"),
        nllb_prompt("eng_Latn", "fra_Latn", "c"),
        nllb_prompt("rus_Cyrl", "fra_Latn", "d"),
    ]
    groups = _FakeNLLB()._group_indices(prompts)
    # 3 distinct (src, tgt) pairs in sorted order: (eng, deu), (eng, fra), (rus, fra)
    flat = sorted(i for g in groups for i in g)
    assert flat == [0, 1, 2, 3]
    # Same-direction rows must end up in the same group.
    assert any(set(g) == {0, 2} for g in groups)
    assert any(g == [1] for g in groups)
    assert any(g == [3] for g in groups)


def test_nllb_group_indices_stable_with_single_direction():
    prompts = [nllb_prompt("eng_Latn", "fra_Latn", str(i)) for i in range(5)]
    groups = _FakeNLLB()._group_indices(prompts)
    assert groups == [[0, 1, 2, 3, 4]]


# ---------- Madlad / Aya batch prep ----------


class _FakeMadlad(MadladTranslator):
    def __init__(self) -> None:  # noqa: D401
        self.batch_size = 4


def test_madlad_prepare_batch_builds_token_prefix():
    fake = _FakeMadlad()
    prompts = [madlad_prompt("eng_Latn", "fra_Latn", "hello")]
    sources, extra = fake._prepare_batch(prompts)
    assert sources == ["<2fr> hello"]
    assert extra == {}


class _FakeAya(AyaTranslator):
    def __init__(self) -> None:  # noqa: D401
        self.batch_size = 4


def test_aya_prepare_batch_is_identity():
    fake = _FakeAya()
    prompts = ["Translate to French: hello"]
    sources, extra = fake._prepare_batch(prompts)
    assert sources == prompts
    assert sources is not prompts  # defensive copy
    assert extra == {}


# ---------- NLLB tokenizer-state contract ----------


class _StubTokenizer:
    """Records src_lang mutations and pretends to know token ids."""

    def __init__(self) -> None:
        # Initialize history etc. via object.__setattr__ first so the
        # overridden __setattr__ below can append on subsequent src_lang sets.
        object.__setattr__(self, "history", [])
        object.__setattr__(self, "_next_id", 0)
        object.__setattr__(self, "_ids", {})
        self.src_lang: str | None = None

    def convert_tokens_to_ids(self, tok: str) -> int:
        if tok not in self._ids:
            self._ids[tok] = self._next_id
            self._next_id += 1
        return self._ids[tok]

    # NLLB's tokenizer.src_lang is a regular attribute but we route through
    # __setattr__ to record the history.
    def __setattr__(self, name: str, value):
        if name == "src_lang":
            object.__setattr__(self, name, value)
            self.history.append(value)
        else:
            object.__setattr__(self, name, value)


def test_nllb_prepare_batch_sets_src_and_forces_bos():
    fake = _FakeNLLB()
    fake.tokenizer = _StubTokenizer()
    prompts = [
        nllb_prompt("eng_Latn", "fra_Latn", "hi"),
        nllb_prompt("eng_Latn", "fra_Latn", "bye"),
    ]
    sources, extra = fake._prepare_batch(prompts)
    assert sources == ["hi", "bye"]
    assert fake.tokenizer.src_lang == "eng_Latn"
    assert "forced_bos_token_id" in extra
    # The token id is whatever the stub returned for "fra_Latn"; the cache should
    # keep returning the same id on subsequent calls.
    assert fake._tgt_token_cache["fra_Latn"] == extra["forced_bos_token_id"]


def test_nllb_prepare_batch_rejects_mixed_directions():
    fake = _FakeNLLB()
    fake.tokenizer = _StubTokenizer()
    prompts = [nllb_prompt("eng_Latn", "fra_Latn", "a"), nllb_prompt("eng_Latn", "deu_Latn", "b")]
    with pytest.raises(AssertionError, match="homogeneous"):
        fake._prepare_batch(prompts)
