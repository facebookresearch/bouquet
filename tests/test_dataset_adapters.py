"""Offline dataset-adapter, split isolation, reversal and resume regression tests."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bouquet_eval import DatasetAdapter, ParquetDataset, run_translation
from bouquet_eval.cli import _resolve_directions_for_translate, build_parser, main
from bouquet_eval.data import Pair
from bouquet_eval.datasets import BouquetDataset, select_adapter_directions
from bouquet_eval.io import append_json_history, read_jsonl


def _write(path, lang="fra_Latn", split=None, rows=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows is None:
        rows = [
            {
                "id": i,
                "src_lang": lang,
                "tgt_lang": "eng_Latn",
                "src_text": f"source {i}",
                "tgt_text": f"English {i}",
                "domain": "news",
            }
            for i in range(3)
        ]
    if split is not None:
        rows = [dict(r, split=split) for r in rows]
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def root(tmp_path):
    p = tmp_path / "data"
    for split in ("dev", "devtest", "hidden_test"):
        for lang in ("fra_Latn", "tam_Taml_LK"):
            _write(p / f"split={split}" / f"{lang}.parquet", lang)
    return p


def echo_factory():
    class Echo:
        def translate(self, prompts):
            return prompts

    return Echo()


def test_protocol_and_default_bouquet():
    assert isinstance(BouquetDataset(), DatasetAdapter)
    assert BouquetDataset().metadata()["name"] == "facebook/bouquet"


def test_bouquet_adapter_resumes_older_full_outputs(tmp_path, monkeypatch):
    """Full adapter outputs written before config provenance remain resumable."""
    from bouquet_eval.io import write_jsonl

    pairs = [Pair("source", "reference", "P1")]
    monkeypatch.setattr("bouquet_eval.data.load_direction", lambda *a, **kw: pairs)
    dataset = BouquetDataset()
    write_jsonl(
        tmp_path / "eng_Latn-fra_Latn.jsonl",
        [
            {
                "src_lang": "eng_Latn",
                "tgt_lang": "fra_Latn",
                "src_text": "source",
                "ref_text": "reference",
                "mt_text": "translation",
                "uniq_id": "P1",
                "dataset_id": "facebook/bouquet",
                "dataset_split": "test",
            }
        ],
    )

    class Fail:
        def translate(self, prompts):
            raise AssertionError("must resume without translation")

    assert (
        run_translation(
            Fail(), [("eng_Latn", "fra_Latn")], tmp_path, dataset=dataset, progress=False
        )
        == []
    )


@pytest.mark.parametrize(
    "config", ["benchmark_sentence_level_micro", "benchmark_sentence_level_mini"]
)
def test_bouquet_adapter_rejects_other_config_even_with_identical_pairs(
    tmp_path, monkeypatch, config
):
    pairs = [Pair("source", "reference", "P1")]
    monkeypatch.setattr("bouquet_eval.data.load_direction", lambda *a, **kw: pairs)
    run_translation(
        echo_factory(),
        [("eng_Latn", "fra_Latn")],
        tmp_path,
        dataset=BouquetDataset(),
        progress=False,
    )
    path = tmp_path / "eng_Latn-fra_Latn.jsonl"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="dataset/split/limit"):
        run_translation(
            echo_factory(),
            [("eng_Latn", "fra_Latn")],
            tmp_path,
            dataset=BouquetDataset(config),
            progress=False,
            batch_directions=True,
        )
    assert path.read_bytes() == before


def test_partitioned_both_directions(root):
    ds = ParquetDataset(root, "devtest", bidirectional=True)
    assert len(ds.list_directions()) == 4
    direct = ds.load_direction("fra_Latn", "eng_Latn")
    reverse = ds.load_direction("eng_Latn", "fra_Latn")
    assert direct[0] == Pair(
        "source 0",
        "English 0",
        "devtest:0",
        {"split": "devtest", "sentence_id": 0, "domain": "news"},
    )
    assert [(p.src_text, p.tgt_text, p.uniq_id) for p in reverse] == [
        (p.tgt_text, p.src_text, p.uniq_id) for p in direct
    ]
    assert ds.metadata()["adapter"] == "parquet"
    assert ds.metadata()["split"] == "devtest"


def test_split_ids_are_separate(root):
    a = ParquetDataset(root, "dev").load_direction("fra_Latn", "eng_Latn")
    b = ParquetDataset(root, "hidden_test").load_direction("fra_Latn", "eng_Latn")
    assert {p.uniq_id for p in a}.isdisjoint(p.uniq_id for p in b)


@pytest.mark.parametrize("limit", [0, 1, 2, None])
def test_limit(root, limit):
    ds = ParquetDataset(root, "dev")
    assert len(ds.load_direction("fra_Latn", "eng_Latn", limit)) == (3 if limit is None else limit)
    assert ds.load_direction("unknown", "eng_Latn") == []


def test_negative_limit(root):
    with pytest.raises(ValueError, match="non-negative"):
        ParquetDataset(root, "dev").load_direction("fra_Latn", "eng_Latn", -1)


def test_language_selection_and_filters(root):
    ds = ParquetDataset(root, "dev", True, ["tam_Taml_LK"])
    assert ds.list_directions() == [("eng_Latn", "tam_Taml_LK"), ("tam_Taml_LK", "eng_Latn")]
    assert list(select_adapter_directions(ds, src_filter=["eng_Latn"])) == [
        ("eng_Latn", "tam_Taml_LK")
    ]
    assert list(select_adapter_directions(ds, explicit=[("bad", "bad")])) == []
    with pytest.raises(ValueError, match="absent"):
        ParquetDataset(root, "dev", languages=["missing"]).list_directions()
    with pytest.raises(ValueError, match="empty"):
        ParquetDataset(root, "dev", languages=[])


def test_missing_split(root):
    with pytest.raises(ValueError, match="absent"):
        ParquetDataset(root, "test").list_directions()


def test_flat_data_split_filter(tmp_path):
    p = tmp_path / "flat.parquet"
    rows = [
        {
            "id": 0,
            "src_lang": "fra_Latn",
            "tgt_lang": "eng_Latn",
            "src_text": s,
            "tgt_text": "English",
            "split": split,
        }
        for s, split in [("dev text", "dev"), ("test text", "devtest")]
    ]
    _write(p, rows=rows)
    ds = ParquetDataset(p, "devtest", True)
    assert ds.load_direction("fra_Latn", "eng_Latn")[0].src_text == "test text"
    assert ds.load_direction("eng_Latn", "fra_Latn")[0].tgt_text == "test text"


def test_flat_data_requires_split_column(tmp_path):
    _write(tmp_path / "flat.parquet")
    with pytest.raises(ValueError, match="split column"):
        ParquetDataset(tmp_path, "dev").list_directions()


def test_wrong_partition_is_rejected(root):
    with pytest.raises(ValueError, match="split column"):
        ParquetDataset(root / "split=dev", "devtest").list_directions()


def test_missing_columns(tmp_path):
    p = tmp_path / "split=dev" / "bad.parquet"
    _write(p, rows=[{"src_text": "x"}])
    with pytest.raises(ValueError, match="missing columns"):
        ParquetDataset(tmp_path, "dev").list_directions()


@pytest.mark.parametrize("field,value", [("src_text", None), ("tgt_text", ""), ("src_lang", None)])
def test_invalid_rows(tmp_path, field, value):
    p = tmp_path / "split=dev" / "fra.parquet"
    row = {
        "id": 0,
        "src_lang": "fra_Latn",
        "tgt_lang": "eng_Latn",
        "src_text": "src",
        "tgt_text": "ref",
    }
    row[field] = value
    _write(p, rows=[row])
    with pytest.raises(ValueError, match="null or empty"):
        ParquetDataset(tmp_path, "dev").load_direction("fra_Latn", "eng_Latn")


@pytest.mark.parametrize("code", ["../escape", "fra-Latn", "fra/Latn", "fra\\\\Latn", "fra.Latin"])
def test_unsafe_direction_codes_cannot_escape_output_directory(tmp_path, code):
    p = tmp_path / "split=dev" / "rows.parquet"
    _write(
        p,
        rows=[
            {
                "id": 0,
                "src_lang": code,
                "tgt_lang": "eng_Latn",
                "src_text": "source",
                "tgt_text": "reference",
            }
        ],
    )
    with pytest.raises(ValueError, match="unsafe language code"):
        ParquetDataset(tmp_path, "dev").list_directions()


def test_duplicate_ids(tmp_path):
    p = tmp_path / "split=dev" / "fra.parquet"
    row = {
        "id": 0,
        "src_lang": "fra_Latn",
        "tgt_lang": "eng_Latn",
        "src_text": "src",
        "tgt_text": "ref",
    }
    _write(p, rows=[row, row])
    with pytest.raises(ValueError, match="Duplicate sentence"):
        ParquetDataset(tmp_path, "dev").load_direction("fra_Latn", "eng_Latn")


def test_explicit_reverse_not_duplicated(tmp_path):
    p = tmp_path / "split=dev" / "pairs.parquet"
    rows = [
        {"id": 0, "src_lang": s, "tgt_lang": t, "src_text": "src", "tgt_text": "ref"}
        for s, t in [("fra_Latn", "eng_Latn"), ("eng_Latn", "fra_Latn")]
    ]
    _write(p, rows=rows)
    assert len(ParquetDataset(tmp_path, "dev").list_directions()) == 2
    with pytest.raises(ValueError, match="already explicit"):
        ParquetDataset(tmp_path, "dev", True).list_directions()


def test_runner_resume_and_language_extension(root, tmp_path):
    out = tmp_path / "run"
    small = ParquetDataset(root, "dev", True, ["fra_Latn"], name="flores-v1")
    assert (
        len(
            run_translation(
                echo_factory(), small.list_directions(), out, dataset=small, progress=False
            )
        )
        == 2
    )
    row = read_jsonl(out / "fra_Latn-eng_Latn.jsonl")[0]
    assert row["dataset_id"] == "flores-v1" and row["dataset_split"] == "dev"
    assert row["dataset_metadata"]["domain"] == "news"
    big = ParquetDataset(root, "dev", True, name="flores-v1")
    assert (
        len(
            run_translation(echo_factory(), big.list_directions(), out, dataset=big, progress=False)
        )
        == 2
    )
    assert (
        run_translation(echo_factory(), big.list_directions(), out, dataset=big, progress=False)
        == []
    )
    wrong = ParquetDataset(root, "devtest", True, name="flores-v1")
    with pytest.raises(ValueError, match="dataset/split/limit"):
        run_translation(echo_factory(), wrong.list_directions(), out, dataset=wrong, progress=False)
    with pytest.raises(ValueError, match="dataset/split/limit"):
        run_translation(
            echo_factory(), big.list_directions(), out, dataset=big, limit=1, progress=False
        )


def test_cli_local_translate_score_and_manifest(root, tmp_path):
    out = tmp_path / "run"
    args = [
        "run",
        "--dataset",
        "parquet",
        "--dataset-path",
        str(root),
        "--dataset-split",
        "devtest",
        "--dataset-name",
        "flores-v1",
        "--bidirectional",
        "--all",
        "--output-dir",
        str(out),
        "--translator",
        f"{__name__}:echo_factory",
        "--metrics",
        "chrf",
    ]
    assert main(args) == 0
    assert len(list(out.glob("*-*.jsonl"))) == 4
    assert (out / "scores.csv").exists()
    metadata = json.loads((out / "manifest.json").read_text())
    assert metadata[0]["dataset"]["name"] == "flores-v1"
    assert metadata[0]["dataset"]["split"] == "devtest"
    assert metadata[0]["dataset"]["bidirectional"] is True
    assert main(args) == 0


def test_cli_shards_and_language_file(root, tmp_path):
    langs = tmp_path / "langs.txt"
    langs.write_text("# exact codes\nfra_Latn\n")
    base = [
        "translate",
        "--dataset",
        "parquet",
        "--dataset-path",
        str(root),
        "--dataset-split",
        "dev",
        "--bidirectional",
        "--languages-file",
        str(langs),
        "--all",
        "--output-dir",
        str(tmp_path / "out"),
    ]
    p = build_parser()
    a = _resolve_directions_for_translate(p.parse_args(base + ["--shard", "0/2"]))
    b = _resolve_directions_for_translate(p.parse_args(base + ["--shard", "1/2"]))
    assert set(a).isdisjoint(b) and len(a + b) == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--dataset", "parquet"],
        ["--bidirectional"],
        ["--dataset", "parquet", "--level", "paragraph"],
    ],
)
def test_cli_rejects_incomplete_dataset_configuration(tmp_path, extra):
    args = build_parser().parse_args(["translate", "--all", "--output-dir", str(tmp_path)] + extra)
    with pytest.raises(SystemExit):
        _resolve_directions_for_translate(args)


def test_named_prompt_keeps_template_and_rejects_missing_names(tmp_path):
    from bouquet_eval.prompt import USER_TEMPLATE, make_named_prompt

    path = tmp_path / "names.json"
    path.write_text(json.dumps({"eng_Latn": "English", "fra_Latn_CA": "French (Canada)"}))
    fn = make_named_prompt(str(path))
    assert fn("eng_Latn", "fra_Latn_CA", "Hello") == USER_TEMPLATE.format(
        src_name="English", tgt_name="French (Canada)", src_text="Hello"
    )
    with pytest.raises(KeyError):
        fn("eng_Latn", "missing", "Hello")
    path.write_text(json.dumps({"eng_Latn": ""}))
    with pytest.raises(ValueError, match="non-empty"):
        make_named_prompt(str(path))


def _append(args):
    path, i = args
    append_json_history(path, {"worker": i})


def test_concurrent_manifest_append(tmp_path):
    path = str(tmp_path / "manifest.json")
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(_append, [(path, i) for i in range(12)]))
    assert sorted(r["worker"] for r in json.loads(Path(path).read_text())) == list(range(12))
