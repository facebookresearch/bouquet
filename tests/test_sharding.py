# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for --shard direction sharding, per-direction score outputs, and aggregate.

Designed to run without a GPU or any network: ``_parse_shard`` is pure-Python,
the shard slicing uses stubbed direction lists, the score/aggregate flow uses
an in-memory pandas DataFrame and patches out the GPU-bound metricx scorer.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from bouquet_eval.cli import (
    _apply_shard,
    _parse_shard,
    _resolve_directions_for_score,
    _resolve_directions_for_translate,
    _scored_path,
    build_parser,
)

# --------------------------- _parse_shard --------------------------------- #


def test_parse_shard_ok():
    assert _parse_shard("0/8") == (0, 8)
    assert _parse_shard("7/8") == (7, 8)
    assert _parse_shard("0/1") == (0, 1)


@pytest.mark.parametrize("bad", ["", "0", "0/0", "8/8", "-1/4", "abc/4", "0/-1", "1/2/3"])
def test_parse_shard_bad(bad):
    with pytest.raises(SystemExit):
        _parse_shard(bad)


def test_apply_shard_partitions_disjointly():
    items = list(range(20))
    union = []
    n = 4
    for i in range(n):
        union.extend(_apply_shard(items, f"{i}/{n}"))
    assert sorted(union) == items
    assert len(union) == len(set(union))


def test_apply_shard_none_is_identity():
    items = list(range(5))
    assert _apply_shard(items, None) == items


# --------------------------- parser shape --------------------------------- #


def test_parser_exposes_shard_on_translate_score_run_only():
    p = build_parser()
    sub = p._subparsers._group_actions[0].choices  # type: ignore[attr-defined]
    for cmd in ("translate", "score", "run"):
        dests = {a.dest for a in sub[cmd]._actions}
        assert "shard" in dests, f"--shard missing from {cmd}"
    assert "shard" not in {a.dest for a in sub["aggregate"]._actions}


# ----------------------- _resolve_directions_for_* ------------------------ #


def _stub_select_directions(directions):
    def _fake(src_filter=None, tgt_filter=None, explicit=None, **_):
        if explicit is not None:
            avail = set(directions)
            return iter([d for d in explicit if d in avail])
        src = set(src_filter) if src_filter else None
        tgt = set(tgt_filter) if tgt_filter else None
        return iter(
            [
                (s, t)
                for s, t in directions
                if (src is None or s in src) and (tgt is None or t in tgt)
            ]
        )

    return _fake


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def test_resolve_for_translate_with_shard():
    fake = [(f"s{i:02d}", f"t{i:02d}") for i in range(20)]
    with patch("bouquet_eval.data.select_directions", _stub_select_directions(fake)):
        union = []
        for i in range(4):
            args = _ns(directions=None, all=True, src_lang=None, tgt_lang=None, shard=f"{i}/4")
            union.extend(_resolve_directions_for_translate(args))
        assert sorted(union) == sorted(fake)


def test_resolve_for_score_uses_files_on_disk(tmp_path):
    # Create three JSONL files; one outside the desired src filter.
    for src, tgt in [("eng_Latn", "fra_Latn"), ("eng_Latn", "deu_Latn"), ("spa_Latn", "fra_Latn")]:
        (tmp_path / f"{src}-{tgt}.jsonl").write_text("{}\n")
    args = _ns(directions=None, src_lang=["eng_Latn"], tgt_lang=None, shard=None)
    out = _resolve_directions_for_score(args, tmp_path)
    assert sorted(out) == [("eng_Latn", "deu_Latn"), ("eng_Latn", "fra_Latn")]


def test_resolve_for_score_errors_on_empty_dir(tmp_path):
    args = _ns(directions=None, src_lang=None, tgt_lang=None, shard=None)
    with pytest.raises(SystemExit):
        _resolve_directions_for_score(args, tmp_path)


# ---------------------------- score + aggregate --------------------------- #


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def _scoring_workspace(tmp_path):
    """Create three direction JSONL files with deterministic content."""
    directions = [("eng_Latn", "fra_Latn"), ("eng_Latn", "deu_Latn"), ("eng_Latn", "spa_Latn")]
    for s, t in directions:
        rows = [
            {
                "src_lang": s,
                "tgt_lang": t,
                "src_text": f"src-{t}-{i}",
                "ref_text": f"ref-{t}-{i}",
                "mt_text": f"mt-{t}-{i}",
            }
            for i in range(4)
        ]
        _write_jsonl(tmp_path / f"{s}-{t}.jsonl", rows)
    return tmp_path, directions


def test_score_chrf_only_writes_per_direction_parquet(_scoring_workspace):
    """ChrF++ alone needs no GPU; this exercises the full score path."""
    output_dir, directions = _scoring_workspace
    from bouquet_eval.cli import main

    rc = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf",
            # --shard absent -> auto-aggregate at end
        ]
    )
    assert rc == 0

    # Per-direction parquets exist with chrfpp column.
    import pandas as pd

    for s, t in directions:
        p = _scored_path(output_dir, s, t)
        assert p.exists(), p
        df = pd.read_parquet(p)
        assert "chrfpp" in df.columns
        assert len(df) == 4

    # Auto-aggregate fired: scores.csv + scored_rows.parquet exist.
    assert (output_dir / "scores.csv").exists()
    assert (output_dir / "scored_rows.parquet").exists()
    full = pd.read_parquet(output_dir / "scored_rows.parquet")
    assert len(full) == 12  # 3 directions * 4 rows
    assert "chrfpp" in full.columns


def test_score_shard_disjointness_and_resume(_scoring_workspace):
    """Two shard processes, no race; rerun is a no-op (resume)."""
    output_dir, directions = _scoring_workspace
    from bouquet_eval.cli import main

    # First shard (0/2): two directions out of three -> [eng-deu, eng-spa]
    # given the on-disk sorted order is [eng-deu, eng-fra, eng-spa] and 0::2.
    rc0 = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf",
            "--shard",
            "0/2",
        ]
    )
    assert rc0 == 0

    # Sharded runs MUST NOT auto-aggregate.
    assert not (output_dir / "scores.csv").exists()
    assert not (output_dir / "scored_rows.parquet").exists()

    # Second shard (1/2): the remaining direction.
    rc1 = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf",
            "--shard",
            "1/2",
        ]
    )
    assert rc1 == 0

    # All three directions now have parquets.
    for s, t in directions:
        assert _scored_path(output_dir, s, t).exists()

    # Re-running shard 0/2 is a no-op (resume): no failure even though we
    # don't repatch anything heavy.
    rc_again = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf",
            "--shard",
            "0/2",
        ]
    )
    assert rc_again == 0


def test_aggregate_subcommand(_scoring_workspace):
    """`aggregate` reads every <src>-<tgt>.scored.parquet and emits final outputs."""
    output_dir, directions = _scoring_workspace
    from bouquet_eval.cli import main

    # First produce per-direction parquets (with sharding so aggregate doesn't run).
    rc0 = main(["score", "--output-dir", str(output_dir), "--metrics", "chrf", "--shard", "0/1"])
    assert rc0 == 0
    assert not (output_dir / "scores.csv").exists()

    # Now aggregate explicitly.
    rc_agg = main(["aggregate", "--output-dir", str(output_dir)])
    assert rc_agg == 0
    assert (output_dir / "scores.csv").exists()
    assert (output_dir / "scored_rows.parquet").exists()

    import pandas as pd

    summary = pd.read_csv(output_dir / "scores.csv")
    assert set(zip(summary["src_lang"], summary["tgt_lang"], strict=True)) == set(directions)
    assert "chrfpp" in summary.columns
    assert summary["n"].tolist() == [4, 4, 4]


@pytest.mark.parametrize("with_metric", [True, False])
def test_aggregate_reports_row_counts_per_direction(tmp_path, with_metric):
    """scores.csv carries ``n`` so downsampled runs can't pass for full ones."""
    import pandas as pd

    from bouquet_eval.cli import main

    sizes = {"deu_Latn": 3, "fra_Latn": 5}
    for tgt, n in sizes.items():
        part = pd.DataFrame({"src_lang": ["eng_Latn"] * n, "tgt_lang": [tgt] * n})
        if with_metric:
            part["chrfpp"] = [float(i) for i in range(n)]
        part.to_parquet(_scored_path(tmp_path, "eng_Latn", tgt), index=False)

    assert main(["aggregate", "--output-dir", str(tmp_path)]) == 0
    summary = pd.read_csv(tmp_path / "scores.csv")
    expected_cols = ["src_lang", "tgt_lang", "n"] + (["chrfpp"] if with_metric else [])
    assert summary.columns.tolist() == expected_cols
    assert summary["tgt_lang"].tolist() == list(sizes)
    assert summary["n"].tolist() == list(sizes.values())
    if with_metric:
        assert summary["chrfpp"].tolist() == pytest.approx([1.0, 2.0])


def test_aggregate_errors_when_no_parquets(tmp_path):
    from bouquet_eval.cli import main

    with pytest.raises(SystemExit):
        main(["aggregate", "--output-dir", str(tmp_path)])


def test_score_skips_directions_already_scored(_scoring_workspace, caplog):
    """Once a direction's parquet has all requested metric columns, score skips it."""
    output_dir, directions = _scoring_workspace
    from bouquet_eval.cli import main

    rc = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf",
            "--shard",
            "0/1",
        ]
    )
    assert rc == 0

    # Make the score path explode if anything actually tries to score again.
    with patch(
        "bouquet_eval.metrics.chrf.score_chrfpp",
        side_effect=AssertionError("should not be called on resume"),
    ):
        rc_again = main(
            [
                "score",
                "--output-dir",
                str(output_dir),
                "--metrics",
                "chrf",
                "--shard",
                "0/1",
            ]
        )
    assert rc_again == 0


# --------------------- regression: run + --shard ---------------------------- #


class _EchoTranslator:
    """Returns the trailing line of each prompt (after the last blank line)."""

    def __init__(self, *args, **kwargs):
        pass

    def translate(self, prompts):
        return [p.split("\n\n", 1)[-1] for p in prompts]


@pytest.mark.slow  # downloads BOUQuET on first use of the cache
def test_run_with_shard_scores_exactly_its_shard(tmp_path):
    """Regression: `run --shard I/N` must score every direction it translated.

    Previously _do_score re-applied --shard on top of the already-sharded list
    it received from _do_translate, scoring only 1/N**2 of the catalog instead
    of 1/N. We verify that the number of .scored.parquet files equals the
    number of .jsonl files this shard produced.
    """
    out = tmp_path / "shard-run"
    from unittest.mock import patch as _patch

    from bouquet_eval.cli import main

    with _patch(
        "bouquet_eval.translate.make_translator",
        lambda *a, **kw: _EchoTranslator(),
    ):
        rc = main(
            [
                "run",
                "--backend",
                "vllm",
                "--model",
                "fake",
                "--all",
                "--shard",
                "2/4",
                "--limit",
                "1",  # tiny: keep CI fast; one sentence per direction
                "--metrics",
                "chrf",  # CPU-only
                "--output-dir",
                str(out),
            ]
        )
    assert rc == 0

    jsonl = sorted(f.stem for f in out.glob("*.jsonl"))
    scored = sorted(f.name[: -len(".scored.parquet")] for f in out.glob("*.scored.parquet"))
    # Exactly one .scored.parquet for every translated direction. Pre-fix this
    # would be ~len(jsonl) / 4, not equal.
    assert jsonl == scored, (
        f"shard scored {len(scored)} of {len(jsonl)} translated directions; "
        f"missing={sorted(set(jsonl) - set(scored))[:5]}..."
    )


# --------------------- score writes a manifest ---------------------------- #


def test_score_writes_score_phase_manifest(_scoring_workspace):
    """`score` must append a phase='score' manifest entry recording metrics + metricx_*."""
    output_dir, _directions = _scoring_workspace
    from bouquet_eval.cli import main

    # First score: chrf only -> metricx_* should be null.
    rc = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf",
        ]
    )
    assert rc == 0

    history = json.loads((output_dir / "manifest.json").read_text())
    assert isinstance(history, list) and len(history) == 1
    e = history[0]
    assert e["phase"] == "score"
    assert e["bouquet_eval_version"]
    assert e["metrics"] == ["chrf"]
    assert e["metricx_model"] is None
    assert e["metricx_qe"] is None
    assert e["shard"] is None
    assert e["num_directions"] == 3


def test_score_manifest_records_metricx_config_when_requested(_scoring_workspace, monkeypatch):
    """When --metrics includes metricx, the manifest captures the metricx_* args."""
    output_dir, _ = _scoring_workspace
    from bouquet_eval.cli import main

    # Stub MetricXScorer so we don't load a real GPU model.
    class _FakeScorer:
        def __init__(self, cfg):
            self.cfg = cfg

        def score(self, translations, sources=None, references=None, progress_bar=False):
            return [0.0] * len(translations)

    monkeypatch.setattr("bouquet_eval.metrics.metricx.MetricXScorer", _FakeScorer)

    rc = main(
        [
            "score",
            "--output-dir",
            str(output_dir),
            "--metrics",
            "chrf,metricx",
            "--metricx-model",
            "google/metricx-24-hybrid-xl-v2p6",
            "--metricx-device",
            "cpu",
            "--metricx-qe",
        ]
    )
    assert rc == 0

    history = json.loads((output_dir / "manifest.json").read_text())
    score_entries = [e for e in history if e.get("phase") == "score"]
    assert len(score_entries) == 1
    e = score_entries[0]
    assert sorted(e["metrics"]) == ["chrf", "metricx"]
    assert e["metricx_model"] == "google/metricx-24-hybrid-xl-v2p6"
    assert e["metricx_device"] == "cpu"
    assert e["metricx_qe"] is True


def test_run_appends_translate_then_score_manifest_entries(tmp_path, monkeypatch):
    """`run` should produce both a translate and a score manifest entry."""
    out = tmp_path / "shard-manifest"
    from unittest.mock import patch as _patch

    from bouquet_eval.cli import main

    with _patch(
        "bouquet_eval.translate.make_translator",
        lambda *a, **kw: _EchoTranslator(),
    ):
        rc = main(
            [
                "run",
                "--backend",
                "vllm",
                "--model",
                "fake",
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn",
                "--limit",
                "2",
                "--metrics",
                "chrf",
                "--output-dir",
                str(out),
            ]
        )
    assert rc == 0

    history = json.loads((out / "manifest.json").read_text())
    phases = [e.get("phase") for e in history]
    assert phases == ["translate", "score"]
    # Translate entry keeps its old, rich shape.
    assert history[0]["backend"] == "vllm"
    assert history[0]["model"] == "fake"
    assert "prompt_template" in history[0]
    # Score entry keeps the scoring shape.
    assert history[1]["metrics"] == ["chrf"]
    assert history[1]["metricx_model"] is None
