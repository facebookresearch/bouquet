# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for metric meta-evaluation (mirror of translation scoring).

Fast tests use small synthetic frames; the OMT paper claim tests are marked
slow (they score real met-bouquet directions).
"""
from __future__ import annotations

import pytest


def _frame() -> object:
    import pandas as pd

    return pd.DataFrame(
        {
            "direction": ["a-b"] * 4 + ["c-d"] * 4,
            "metric": [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0],
            "human": [1.0, 2.0, 3.0, 5.0, 1.0, 2.0, 3.0, 5.0],
        }
    )


def test_per_direction_spearman():
    from bouquet_eval.metaeval.evaluate import per_direction_spearman

    out = per_direction_spearman(_frame())
    assert out["a-b"] == pytest.approx(1.0)
    assert out["c-d"] == pytest.approx(-1.0)


def test_per_direction_spearman_constant_metric_is_zero():
    import pandas as pd

    from bouquet_eval.metaeval.evaluate import per_direction_spearman

    df = pd.DataFrame(
        {"direction": ["a-b"] * 3, "metric": [1.0, 1.0, 1.0], "human": [1.0, 2.0, 3.0]}
    )
    assert per_direction_spearman(df)["a-b"] == pytest.approx(0.0)


def test_mean_spearman():
    from bouquet_eval.metaeval.evaluate import mean_per_direction_spearman

    assert mean_per_direction_spearman(_frame()) == pytest.approx(0.0)


def test_resource_group():
    from bouquet_eval.metaeval.evaluate import resource_group

    assert resource_group("eng_Latn", "deu_Latn") == "high-high"
    assert resource_group("eng_Latn", "arz_Arab") == "high-low"
    assert resource_group("arz_Arab", "eng_Latn") == "low-high"
    assert resource_group("arz_Arab", "ydd_Arab") == "low-low"


def test_unknown_metric_rejected():
    from bouquet_eval.metaeval.metrics import resolve_metric

    with pytest.raises(SystemExit):
        resolve_metric("nope")


def _fake_rows(n: int = 5, has_ref: bool = True) -> list:
    from bouquet_eval.metaeval.data import MetaRow

    return [
        MetaRow(
            src_lang="eng_Latn",
            tgt_lang="deu_Latn",
            src_text=f"src {i}",
            mt_text=f"mt {i}",
            ref_text=f"ref {i}" if has_ref else None,
            has_ref=has_ref,
            consensus_score=float(i),
            uniq_id=f"S{i}",
            system="test",
        )
        for i in range(n)
    ]


def _patch_meta_data(monkeypatch, rows) -> None:
    import bouquet_eval.metaeval.data as meta_data

    def fake_load(src, tgt, limit=None):
        assert (src, tgt) == ("eng_Latn", "deu_Latn")
        return rows if limit is None else rows[:limit]

    def fake_select(src_filter=None, tgt_filter=None, explicit=None):
        available = [("eng_Latn", "deu_Latn")]
        return iter([d for d in available if explicit is None or d in explicit])

    monkeypatch.setattr(meta_data, "load_meta_rows", fake_load)
    monkeypatch.setattr(meta_data, "select_meta_directions", fake_select)


def test_score_then_metaevaluate_synthetic(tmp_path, monkeypatch):
    """Each metric writes its own per-direction file; metaevaluate reads them."""
    import pandas as pd

    import bouquet_eval.metaeval.metrics as meta_metrics
    from bouquet_eval.cli import main

    _patch_meta_data(monkeypatch, _fake_rows())

    out = tmp_path / "meta"
    assert main(["meta-score", "--metric", "chrfpp", "--all", "--output-dir", str(out)]) == 0
    scored = out / "eng_Latn-deu_Latn.chrfpp.parquet"
    assert scored.exists()
    assert "chrfpp" in pd.read_parquet(scored).columns
    assert not (out / "metaeval.csv").exists()  # meta-score only scores

    # Resume: re-running must not rescore.
    def fail(*a, **k):
        raise AssertionError("rescored an already-scored direction")

    monkeypatch.setitem(
        meta_metrics.METRICS, "chrfpp", meta_metrics.METRICS["chrfpp"]._replace(score_fn=fail)
    )
    assert main(["meta-score", "--metric", "chrfpp", "--all", "--output-dir", str(out)]) == 0

    assert main(["metaevaluate", "--output-dir", str(out), "--metric", "chrfpp"]) == 0
    assert (out / "metaeval.csv").exists()


def test_meta_run_scores_and_metaevaluates(tmp_path, monkeypatch):
    from bouquet_eval.cli import main

    _patch_meta_data(monkeypatch, _fake_rows())
    out = tmp_path / "meta"
    assert main(["meta-run", "--all", "--output-dir", str(out)]) == 0
    assert (out / "eng_Latn-deu_Latn.chrfpp.parquet").exists()
    assert (out / "metaeval.csv").exists()


def test_meta_run_sharded_skips_metaevaluate(tmp_path, monkeypatch):
    from bouquet_eval.cli import main

    _patch_meta_data(monkeypatch, _fake_rows())
    out = tmp_path / "meta"
    assert main(["meta-run", "--all", "--shard", "0/1", "--output-dir", str(out)]) == 0
    assert (out / "eng_Latn-deu_Latn.chrfpp.parquet").exists()
    assert not (out / "metaeval.csv").exists()


def test_reference_metric_skips_directions_without_refs(tmp_path, monkeypatch):
    """chrfpp needs references, so --no-with-ref-only must not feed it None."""
    from bouquet_eval.metaeval.scoring import run_metric_scoring

    _patch_meta_data(monkeypatch, _fake_rows(has_ref=False))
    scored = run_metric_scoring(
        metric="chrfpp",
        directions=[("eng_Latn", "deu_Latn")],
        output_dir=tmp_path,
        progress=False,
        with_ref_only=False,
    )
    assert scored == []
    assert not list(tmp_path.glob("*.parquet"))


def test_unknown_explicit_direction_warns(tmp_path, monkeypatch, caplog):
    import logging

    from bouquet_eval.cli import main

    _patch_meta_data(monkeypatch, _fake_rows())
    out = tmp_path / "meta"
    with caplog.at_level(logging.WARNING, logger="bouquet_eval.cli"):
        assert (
            main(
                [
                    "meta-score",
                    "--directions",
                    "eng_Latn-deu_Latn,eng_Latn-xxx_Latn",
                    "--output-dir",
                    str(out),
                ]
            )
            == 0
        )
    assert "eng_Latn-xxx_Latn" in caplog.text
    assert "eng_Latn-deu_Latn" not in caplog.text


def test_metricx_prompt_modes():
    from bouquet_eval.metrics.metricx import _build_prompts

    both = _build_prompts(["c"], ["s"], ["r"], qe=None, style23=False)
    assert both == ["source: s candidate: c reference: r"]
    src_only = _build_prompts(["c"], ["s"], None, qe=None, style23=False)
    assert src_only == ["source: s candidate: c"]
    ref_only = _build_prompts(["c"], None, ["r"], qe=None, style23=False)
    assert ref_only == ["source:  candidate: c reference: r"]
    with pytest.raises(ValueError):
        _build_prompts(["c"], None, ["r"], qe=True, style23=False)
    with pytest.raises(ValueError):
        _build_prompts(["c"], ["s"], None, qe=False, style23=False)


class _FakeMetricX:
    def __init__(self):
        self.calls = []

    def score(self, translations, sources=None, references=None, progress_bar=False):
        self.calls.append((sources is not None, references is not None))
        # Lower is better, like MetricX: invert the synthetic human score.
        return [-float(t.split()[-1]) for t in translations]


@pytest.mark.parametrize(
    "metric,expected_inputs",
    [
        ("metricx_src", (True, False)),
        ("metricx_ref", (False, True)),
        ("metricx_both", (True, True)),
    ],
)
def test_metricx_configs(tmp_path, monkeypatch, metric, expected_inputs):
    import pandas as pd

    import bouquet_eval.metaeval.metrics as meta_metrics
    from bouquet_eval.metaeval.evaluate import metaevaluate
    from bouquet_eval.metaeval.scoring import run_metric_scoring

    _patch_meta_data(monkeypatch, _fake_rows())
    fake = _FakeMetricX()
    monkeypatch.setattr(meta_metrics, "_metricx_scorer", lambda: fake)

    run_metric_scoring(
        metric=metric, directions=[("eng_Latn", "deu_Latn")], output_dir=tmp_path, progress=False
    )
    assert fake.calls == [expected_inputs]
    df = pd.read_parquet(tmp_path / f"eng_Latn-deu_Latn.{metric}.parquet")
    assert metric in df.columns
    # Lower-is-better scores are negated, so a perfect inverse tracks humans at +1.
    summary = metaevaluate(output_dir=tmp_path, metric=metric)
    assert summary["spearman"].iloc[0] == pytest.approx(1.0)


def _install_fake_plugin(monkeypatch) -> None:
    import sys
    import types

    from bouquet_eval.metaeval.metrics import MetricSpec

    def make(scale=1.0):
        def score(sources, translations, references):
            # Lower is better: an inverted, scaled copy of the synthetic human score.
            return {"myerr": [-scale * float(t.split()[-1]) for t in translations]}

        return MetricSpec(columns=("myerr",), score_fn=score, needs_ref=False, higher_is_better=False)

    monkeypatch.setitem(sys.modules, "fake_plugin", types.SimpleNamespace(make=make))


def test_plugin_metric_via_cli(tmp_path, monkeypatch):
    import json

    from bouquet_eval.cli import main

    _patch_meta_data(monkeypatch, _fake_rows())
    _install_fake_plugin(monkeypatch)
    out = tmp_path / "meta"
    argv = ["--metric", "fake_plugin:make", "--metric-kwargs", '{"scale": 2}']
    assert main(["meta-run", *argv, "--all", "--output-dir", str(out)]) == 0
    assert (out / "eng_Latn-deu_Latn.myerr.parquet").exists()
    card = json.loads((out / "myerr.metric.json").read_text())
    assert card["metric"] == "fake_plugin:make" and card["kwargs"] == {"scale": 2}

    # metaevaluate works by name from the card alone, and honours higher_is_better=False.
    monkeypatch.delitem(__import__("sys").modules, "fake_plugin")
    assert main(["metaevaluate", "--metric", "myerr", "--output-dir", str(out)]) == 0
    import pandas as pd

    assert pd.read_csv(out / "metaeval.csv")["spearman"].iloc[0] == pytest.approx(1.0)


def test_plugin_card_mismatch_rejected(tmp_path, monkeypatch):
    from bouquet_eval.cli import main

    _patch_meta_data(monkeypatch, _fake_rows())
    _install_fake_plugin(monkeypatch)
    base = ["meta-score", "--metric", "fake_plugin:make", "--all", "--output-dir", str(tmp_path)]
    assert main(base) == 0
    with pytest.raises(SystemExit):
        main([*base, "--metric-kwargs", '{"scale": 3}'])


def test_metric_kwargs_rejected_for_registered_metric():
    from bouquet_eval.metaeval.metrics import resolve_metric

    with pytest.raises(SystemExit):
        resolve_metric("chrfpp", {"x": 1})


@pytest.mark.parametrize(
    "mode,keys", [("src", {"mt", "src"}), ("ref", {"mt", "ref"}), ("both", {"mt", "src", "ref"})]
)
def test_xcomet_plugin_modes(tmp_path, monkeypatch, mode, keys):
    import sys
    import types

    from bouquet_eval.metaeval.plugins import xcomet
    from bouquet_eval.metaeval.scoring import run_metric_scoring

    seen = {}

    class FakeModel:
        def half(self):
            seen["half"] = True
            return self

        def predict(self, data, batch_size, gpus, progress_bar):
            seen["keys"], seen["batch_size"], seen["gpus"] = set(data[0]), batch_size, gpus
            return types.SimpleNamespace(scores=[float(d["mt"].split()[-1]) for d in data])

    fake_comet = types.SimpleNamespace(
        download_model=lambda name: f"/ckpt/{name}", load_from_checkpoint=lambda path: FakeModel()
    )
    monkeypatch.setitem(sys.modules, "comet", fake_comet)
    xcomet._load_model.cache_clear()
    _patch_meta_data(monkeypatch, _fake_rows())

    run_metric_scoring(
        metric="bouquet_eval.metaeval.plugins.xcomet:make_xcomet",
        metric_kwargs={"mode": mode},
        directions=[("eng_Latn", "deu_Latn")],
        output_dir=tmp_path,
        progress=False,
    )
    xcomet._load_model.cache_clear()
    assert seen == {"half": True, "keys": keys, "batch_size": 64, "gpus": 1}
    assert (tmp_path / f"eng_Latn-deu_Latn.xcomet_{mode}.parquet").exists()
    assert (tmp_path / f"xcomet_{mode}.metric.json").exists()


@pytest.mark.slow
def test_paper_table85_chrfpp(tmp_path):
    """OMT Table 8.5: mean per-direction Spearman of ChrF++ on met-bouquet test."""
    from bouquet_eval.cli import main

    out = tmp_path / "meta"
    assert (
        main(
            [
                "meta-score",
                "--metric",
                "chrfpp",
                "--all",
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    assert main(["metaevaluate", "--output-dir", str(out), "--metric", "chrfpp"]) == 0
    import pandas as pd

    from bouquet_eval.metaeval.evaluate import (
        EXPECTED_BY_GROUP,
        EXPECTED_MEAN_SPEARMAN,
        EXPECTED_N_DIRECTIONS,
    )

    summary = pd.read_csv(out / "metaeval.csv")
    assert len(summary) == EXPECTED_N_DIRECTIONS
    assert summary["spearman"].mean() == pytest.approx(EXPECTED_MEAN_SPEARMAN, abs=0.005)
    by_group = summary.groupby("group")["spearman"].mean()
    for group, expected in EXPECTED_BY_GROUP.items():
        assert by_group[group] == pytest.approx(expected, abs=0.005), group
