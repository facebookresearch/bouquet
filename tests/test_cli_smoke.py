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
