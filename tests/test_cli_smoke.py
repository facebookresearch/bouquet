# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""End-to-end CLI smoke test.

Avoids any GPU / model download by using a fake translator that just echoes
the source text. This keeps the test fast and runnable in CI.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest


class _EchoTranslator:
    """Minimal translator: returns each prompt's last line as the translation."""

    def __init__(self, *args, **kwargs):
        pass

    def translate(self, prompts):
        out = []
        for p in prompts:
            # Our prompt format ends with the source text after a blank line.
            out.append(p.split("\n\n", 1)[-1])
        return out


@pytest.mark.slow  # downloads BOUQuET dataset on first run
def test_cli_translate_then_score(tmp_path, monkeypatch):
    out_dir = tmp_path / "run"

    # Avoid actually constructing vllm: patch make_translator at the source module.
    with patch("bouquet_eval.translate.make_translator", lambda *a, **kw: _EchoTranslator()):
        from bouquet_eval.cli import main

        rc = main(
            [
                "-v",
                "translate",
                "--backend",
                "vllm",
                "--model",
                "fake",
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn",
                "--limit",
                "3",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0

    direction_file = out_dir / "eng_Latn-fra_Latn.jsonl"
    assert direction_file.exists()
    rows = [json.loads(l) for l in direction_file.read_text().splitlines() if l.strip()]
    assert len(rows) == 3
    for r in rows:
        assert r["src_lang"] == "eng_Latn"
        assert r["tgt_lang"] == "fra_Latn"
        assert "mt_text" in r
        assert "ref_text" in r

    # Resume: re-running should skip without invoking the translator.
    with patch(
        "bouquet_eval.translate.make_translator", side_effect=AssertionError("should not be called")
    ):
        from bouquet_eval.cli import main as main2

        rc2 = main2(
            [
                "translate",
                "--backend",
                "vllm",
                "--model",
                "fake",
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn",
                "--limit",
                "3",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc2 == 0

    # Score with chrf only (no GPU/network).
    from bouquet_eval.cli import main as main3

    rc3 = main3(
        [
            "score",
            "--output-dir",
            str(out_dir),
            "--metrics",
            "chrf",
        ]
    )
    assert rc3 == 0
    assert (out_dir / "scores.csv").exists()
    assert (out_dir / "scored_rows.parquet").exists()


@pytest.mark.parametrize("cmd", ["translate", "run"])
@pytest.mark.parametrize("level", [None, "sentence", "paragraph"])
@pytest.mark.parametrize("selection", ["filters", "explicit"])
def test_cli_translation_level_and_ids(tmp_path, monkeypatch, cmd, level, selection):
    """Direction selection, loading, and manifest must all use the selected level."""
    import pandas as pd
    from datasets import Dataset

    from bouquet_eval import data
    from bouquet_eval.cli import main
    from bouquet_eval.io import read_jsonl
    from bouquet_eval.prompt import build_prompt

    expected_level = level or "sentence"
    expected_config = f"benchmark_{expected_level}_level"
    text = "First sentence.\nSecond sentence.\n\nThird sentence."
    ds = Dataset.from_list(
        [
            {
                "src_lang": "eng_Latn",
                "tgt_lang": "fra_Latn",
                "src_text": text,
                "tgt_text": text,
                "uniq_id": "P17",
            },
            {
                "src_lang": "eng_Latn",
                "tgt_lang": "fra_Latn",
                "src_text": "Second unit.",
                "tgt_text": "Second unit.",
                "uniq_id": "P18",
            },
        ]
    )
    configs_seen = []

    def fake_load(config, split):
        configs_seen.append(config)
        assert config == expected_config
        assert split == "test"
        return ds

    class RecordingTranslator:
        def __init__(self):
            self.prompts = []

        def translate(self, prompts):
            self.prompts.extend(prompts)
            return [text for _ in prompts]

    translator = RecordingTranslator()
    monkeypatch.setattr(data, "_load_full", fake_load)
    monkeypatch.setattr("bouquet_eval.translate.make_translator", lambda *a, **kw: translator)
    monkeypatch.setattr("bouquet_eval.translate.seed_everything", lambda seed: None)
    data._direction_index.cache_clear()
    argv = [
        cmd,
        "--backend",
        "vllm",
        "--model",
        "fake",
        "--limit",
        "1",
        "--output-dir",
        str(tmp_path),
    ]
    if selection == "explicit":
        argv += ["--directions", "eng_Latn-fra_Latn"]
    else:
        argv += ["--src-lang", "eng_Latn", "--tgt-lang", "fra_Latn"]
    if level is not None:
        argv += [f"--level={level}"]
    if cmd == "run":
        argv += ["--metrics", "chrf"]
    try:
        assert main(argv) == 0
    finally:
        data._direction_index.cache_clear()

    assert translator.prompts == [build_prompt("eng_Latn", "fra_Latn", text)]
    rows = read_jsonl(tmp_path / "eng_Latn-fra_Latn.jsonl")
    assert rows == [
        {
            "src_lang": "eng_Latn",
            "tgt_lang": "fra_Latn",
            "src_text": text,
            "ref_text": text,
            "mt_text": text,
            "uniq_id": "P17",
        }
    ]
    assert len(configs_seen) >= 2  # Both direction indexing and row loading were exercised.
    history = json.loads((tmp_path / "manifest.json").read_text())
    assert history[0]["dataset"]["config"] == expected_config
    assert history[0]["dataset"]["level"] == expected_level
    if cmd == "run":
        for name in ("eng_Latn-fra_Latn.scored.parquet", "scored_rows.parquet"):
            scored = pd.read_parquet(tmp_path / name)
            assert scored["uniq_id"].tolist() == ["P17"]
            assert scored["src_text"].tolist() == [text]
            assert scored["chrfpp"].tolist() == pytest.approx([100.0])


def test_explicit_full_config_guard_survives_implicit_resume(tmp_path, monkeypatch):
    from datasets import Dataset

    from bouquet_eval import data
    from bouquet_eval.cli import main

    ds = Dataset.from_list(
        [
            {
                "src_lang": "eng_Latn",
                "tgt_lang": "fra_Latn",
                "src_text": text,
                "tgt_text": text,
                "uniq_id": f"P{i}",
            }
            for i, text in enumerate(["first", "second"])
        ]
    )
    monkeypatch.setattr(data, "_load_full", lambda **kw: ds)
    monkeypatch.setattr(
        "bouquet_eval.translate.make_translator", lambda *a, **kw: _EchoTranslator()
    )
    monkeypatch.setattr("bouquet_eval.translate.seed_everything", lambda seed: None)
    data._direction_index.cache_clear()
    base = [
        "translate",
        "--backend",
        "vllm",
        "--model",
        "fake",
        "--all",
        "--output-dir",
        str(tmp_path),
    ]
    try:
        assert main(base + ["--dataset-config", "benchmark_sentence_level", "--limit", "1"]) == 0
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}

        def fail(*args, **kwargs):
            raise AssertionError("identity mismatch must fail before loading a model")

        monkeypatch.setattr("bouquet_eval.translate.make_translator", fail)
        with pytest.raises(ValueError, match="dataset/config/split/limit"):
            main(base)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before
        assert main(base + ["--limit", "1"]) == 0
    finally:
        data._direction_index.cache_clear()


@pytest.mark.parametrize("cmd", ["translate", "run"])
def test_cli_rejects_unknown_level(tmp_path, cmd):
    from bouquet_eval.cli import build_parser

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([cmd, "--output-dir", str(tmp_path), "--level=word"])
    assert exc.value.code == 2


@pytest.mark.parametrize("ids", [None, ["P1", "", None]])
def test_score_preserves_optional_ids_and_legacy_outputs(tmp_path, ids):
    """Resumed scoring and aggregation accept both legacy files and nullable IDs."""
    import pandas as pd

    from bouquet_eval.cli import main
    from bouquet_eval.io import write_jsonl

    def write_direction(tgt, row_ids=None):
        rows = [
            {
                "src_lang": "eng_Latn",
                "tgt_lang": tgt,
                "src_text": f"text {i}",
                "ref_text": f"text {i}",
                "mt_text": f"text {i}",
            }
            for i in range(3)
        ]
        if row_ids is not None:
            for row, uid in zip(rows, row_ids, strict=True):
                if uid is not None:
                    row["uniq_id"] = uid
        write_jsonl(tmp_path / f"eng_Latn-{tgt}.jsonl", rows)

    write_direction("deu_Latn")
    score_argv = ["score", "--output-dir", str(tmp_path), "--metrics", "chrf"]
    assert main(score_argv) == 0
    legacy = pd.read_parquet(tmp_path / "eng_Latn-deu_Latn.scored.parquet")
    assert "uniq_id" not in legacy.columns

    write_direction("fra_Latn", ids)
    assert main(score_argv) == 0
    scored = pd.read_parquet(tmp_path / "eng_Latn-fra_Latn.scored.parquet")
    full = pd.read_parquet(tmp_path / "scored_rows.parquet")
    assert len(full) == 6
    assert full["chrfpp"].tolist() == pytest.approx([100.0] * 6)
    summary = pd.read_csv(tmp_path / "scores.csv")
    assert "uniq_id" not in summary.columns
    if ids is None:
        assert "uniq_id" not in scored.columns
        assert "uniq_id" not in full.columns
    else:
        assert scored["uniq_id"].iloc[:2].tolist() == ids[:2]
        assert pd.isna(scored["uniq_id"].iloc[2])
        assert full.loc[full["tgt_lang"] == "deu_Latn", "uniq_id"].isna().all()
        assert full.loc[full["tgt_lang"] == "fra_Latn", "uniq_id"].iloc[:2].tolist() == ids[:2]
