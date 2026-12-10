# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for the public extension API: Translator Protocol, dotted-path loader,
``run_translation`` helper, and CLI ``--translator`` / manifest writing.

None of these touch vLLM or the network beyond the BOUQuET dataset cache.
"""

from __future__ import annotations

import json
import sys

import pytest

from bouquet_eval import (
    PromptFn,
    Translator,
    load_prompt_fn_from_spec,
    load_translator_from_spec,
    run_translation,
)

# ---------- a tiny in-process translator we'll re-use across tests ----------


class EchoTranslator:
    """Returns the source text from each prompt (assumes our default template)."""

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix

    def translate(self, prompts: list[str]) -> list[str]:
        return [self.prefix + p.split("\n\n", 1)[-1] for p in prompts]


def echo_factory(prefix: str = "") -> EchoTranslator:
    """Module-level factory used to test load_translator_from_spec."""
    return EchoTranslator(prefix=prefix)


# ---------- prompt fns used to test the prompt-fn extension API ------------


def shouty_prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
    """A plain function (no factory) — should load directly from spec."""
    return f"{src_lang}->{tgt_lang}: {src_text.upper()}"


def make_prefixed_prompt(prefix: str = "PREFIX:"):
    """A factory that returns a closure carrying state."""

    def prompt_fn(src_lang: str, tgt_lang: str, src_text: str) -> str:
        return f"{prefix} {src_lang}->{tgt_lang}: {src_text}"

    return prompt_fn


# Register module-level so importlib can find them via dotted path.
sys.modules[__name__].EchoTranslator = EchoTranslator
sys.modules[__name__].echo_factory = echo_factory
sys.modules[__name__].shouty_prompt = shouty_prompt
sys.modules[__name__].make_prefixed_prompt = make_prefixed_prompt


# ---------- Protocol ----------


def test_protocol_is_runtime_checkable():
    assert isinstance(EchoTranslator(), Translator)

    class NotATranslator:
        pass

    assert not isinstance(NotATranslator(), Translator)


# ---------- load_translator_from_spec ----------


def test_load_from_spec_class():
    obj = load_translator_from_spec(f"{__name__}:EchoTranslator", {"prefix": "X:"})
    assert isinstance(obj, EchoTranslator)
    assert obj.prefix == "X:"


def test_load_from_spec_factory():
    obj = load_translator_from_spec(f"{__name__}:echo_factory", {"prefix": "Y:"})
    assert isinstance(obj, EchoTranslator)
    assert obj.prefix == "Y:"


def test_load_from_spec_no_kwargs():
    obj = load_translator_from_spec(f"{__name__}:EchoTranslator")
    assert obj.prefix == ""


def test_load_from_spec_bad_format():
    with pytest.raises(ValueError, match="package.module:Name"):
        load_translator_from_spec("no_colon_here")


def test_load_from_spec_missing_attr():
    with pytest.raises(AttributeError):
        load_translator_from_spec(f"{__name__}:DoesNotExist")


def test_load_from_spec_object_has_no_translate():
    class NoTranslate:
        pass

    sys.modules[__name__].NoTranslate = NoTranslate
    with pytest.raises(TypeError, match="no .translate"):
        load_translator_from_spec(f"{__name__}:NoTranslate")


# ---------- run_translation ----------


@pytest.mark.slow  # downloads BOUQuET on first use of the cache
def test_run_translation_writes_jsonl(tmp_path):
    out = tmp_path / "run"
    translated = run_translation(
        translator=EchoTranslator(),
        directions=[("eng_Latn", "fra_Latn")],
        output_dir=out,
        limit=4,
        progress=False,
    )
    assert translated == [("eng_Latn", "fra_Latn")]
    f = out / "eng_Latn-fra_Latn.jsonl"
    assert f.exists()
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    assert len(rows) == 4
    for r in rows:
        assert r["src_text"] in r["mt_text"]  # echo translator + prompt template


@pytest.mark.slow
def test_run_translation_skips_complete_directions(tmp_path):
    out = tmp_path / "run"
    run_translation(EchoTranslator(), [("eng_Latn", "fra_Latn")], out, limit=2, progress=False)

    class ExplodingTranslator:
        def translate(self, prompts):
            raise AssertionError("should not be called for complete direction")

    # Re-running with a translator that would crash if invoked; resume must skip it.
    translated = run_translation(
        ExplodingTranslator(), [("eng_Latn", "fra_Latn")], out, limit=2, progress=False
    )
    assert translated == []


def test_run_translation_rejects_bad_translator_output(tmp_path, monkeypatch):
    """If the translator returns the wrong number of items, surface immediately."""
    out = tmp_path / "run"

    class BadTranslator:
        def translate(self, prompts):
            return prompts[:-1]  # one short

    # Stub load_direction so we don't need the dataset.
    def fake_load(src, tgt, limit=None, config=None):
        from bouquet_eval.data import Pair

        return [Pair("a", "A"), Pair("b", "B"), Pair("c", "C")]

    monkeypatch.setattr("bouquet_eval.data.load_direction", fake_load)

    with pytest.raises(RuntimeError, match="returned 2 outputs for 3 prompts"):
        run_translation(
            BadTranslator(),
            [("eng_Latn", "fra_Latn")],
            out,
            progress=False,
        )


@pytest.mark.parametrize("uid", ["P7-S1", "", None])
def test_run_translation_optional_ids_and_metadata(tmp_path, monkeypatch, uid):
    from bouquet_eval.data import Pair
    from bouquet_eval.io import read_jsonl
    from bouquet_eval.translate import TranslationResult

    def fake_load(src, tgt, limit=None, config=None):
        return [Pair("First sentence. Second sentence.", "Reference paragraph.", uid)]

    class MetadataTranslator:
        def translate(self, prompts):
            assert len(prompts) == 1
            assert "First sentence. Second sentence." in prompts[0]
            return [TranslationResult("Translated paragraph.", {"reasoning": "kept"})]

    monkeypatch.setattr("bouquet_eval.data.load_direction", fake_load)
    assert run_translation(
        MetadataTranslator(), [("eng_Latn", "fra_Latn")], tmp_path, progress=False
    ) == [("eng_Latn", "fra_Latn")]
    row = read_jsonl(tmp_path / "eng_Latn-fra_Latn.jsonl")[0]
    assert row["mt_text"] == "Translated paragraph."
    assert row["metadata"] == {"reasoning": "kept"}
    if uid is None:
        assert "uniq_id" not in row
    else:
        assert row["uniq_id"] == uid

    def fail(prompts):
        raise AssertionError("complete outputs should be skipped, even without IDs")

    translator = MetadataTranslator()
    monkeypatch.setattr(translator, "translate", fail)
    assert run_translation(translator, [("eng_Latn", "fra_Latn")], tmp_path, progress=False) == []


# ---------- CLI integration: --translator + manifest ----------


@pytest.mark.slow
def test_cli_with_custom_translator_and_manifest(tmp_path):
    out = tmp_path / "run"
    from bouquet_eval.cli import main

    rc = main(
        [
            "-v",
            "translate",
            "--translator",
            f"{__name__}:EchoTranslator",
            "--translator-kwargs",
            json.dumps({"prefix": "ECHO: "}),
            "--src-lang",
            "eng_Latn",
            "--tgt-lang",
            "fra_Latn",
            "--limit",
            "2",
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 0

    f = out / "eng_Latn-fra_Latn.jsonl"
    assert f.exists()
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    assert len(rows) == 2
    assert all(r["mt_text"].startswith("ECHO: ") for r in rows)

    # Manifest must record the translator spec, kwargs, and prompt template.
    manifest_path = out / "manifest.json"
    assert manifest_path.exists()
    history = json.loads(manifest_path.read_text())
    assert isinstance(history, list)
    assert len(history) == 1
    entry = history[0]
    assert entry["translator"] == f"{__name__}:EchoTranslator"
    assert entry["translator_kwargs"] == {"prefix": "ECHO: "}
    assert entry["bouquet_eval_version"]
    assert entry["dataset"]["name"] == "facebook/bouquet"
    assert "Translate the following text" in entry["prompt_template"]
    assert entry["sampling"]["temperature"] == 0.0


def test_cli_rejects_missing_translator_and_backend(tmp_path):
    from bouquet_eval.cli import main

    with pytest.raises(SystemExit, match="--translator"):
        main(
            [
                "translate",
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn",
                "--output-dir",
                str(tmp_path / "x"),
            ]
        )


def test_cli_rejects_bad_translator_kwargs(tmp_path):
    from bouquet_eval.cli import main

    with pytest.raises(SystemExit, match="not valid JSON"):
        main(
            [
                "translate",
                "--translator",
                f"{__name__}:EchoTranslator",
                "--translator-kwargs",
                "{not json",
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn",
                "--output-dir",
                str(tmp_path / "x"),
            ]
        )


@pytest.mark.slow
def test_cli_manifest_appends_on_resume(tmp_path):
    """A second run on the same output-dir should append a manifest entry."""
    out = tmp_path / "run"
    from bouquet_eval.cli import main

    for prefix in ("A: ", "B: "):
        rc = main(
            [
                "translate",
                "--translator",
                f"{__name__}:EchoTranslator",
                "--translator-kwargs",
                json.dumps({"prefix": prefix}),
                # Use a different direction the second time so resume doesn't no-op.
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn" if prefix == "A: " else "deu_Latn",
                "--limit",
                "1",
                "--output-dir",
                str(out),
            ]
        )
        assert rc == 0

    history = json.loads((out / "manifest.json").read_text())
    assert len(history) == 2
    assert history[0]["translator_kwargs"]["prefix"] == "A: "
    assert history[1]["translator_kwargs"]["prefix"] == "B: "


# ---------- prompt-fn extension API ----------


def test_prompt_fn_protocol_is_callable_alias():
    """PromptFn is a callable type alias; user functions just need to match it."""

    def good(src_lang, tgt_lang, src_text):
        return src_text

    fn: PromptFn = good
    assert fn("a", "b", "c") == "c"


def test_load_prompt_fn_plain_function():
    """When the named attr is a plain function and no kwargs given, return it directly."""
    fn = load_prompt_fn_from_spec(f"{__name__}:shouty_prompt")
    assert fn("eng_Latn", "fra_Latn", "hello") == "eng_Latn->fra_Latn: HELLO"


def test_load_prompt_fn_factory_with_kwargs():
    """When kwargs are given, the named attr is called as a factory."""
    fn = load_prompt_fn_from_spec(f"{__name__}:make_prefixed_prompt", {"prefix": "RAG:"})
    assert fn("a", "b", "c") == "RAG: a->b: c"


def test_load_prompt_fn_bad_spec():
    with pytest.raises(ValueError, match="package.module:Name"):
        load_prompt_fn_from_spec("no_colon")


def test_load_prompt_fn_not_callable(tmp_path):
    """A factory returning a non-callable should raise TypeError."""

    def make_string():
        return "not a function"

    sys.modules[__name__].make_string = make_string
    with pytest.raises(TypeError, match="not callable"):
        load_prompt_fn_from_spec(f"{__name__}:make_string", {})


def test_build_prompts_uses_custom_fn():
    """build_prompts should route through the custom fn when one is given."""
    from bouquet_eval.prompt import build_prompts

    out = build_prompts("eng_Latn", "fra_Latn", ["x", "y"], prompt_fn=shouty_prompt)
    assert out == ["eng_Latn->fra_Latn: X", "eng_Latn->fra_Latn: Y"]


def test_build_prompts_default_when_no_fn():
    from bouquet_eval.prompt import build_prompts

    out = build_prompts("eng_Latn", "fra_Latn", ["hello"])
    assert "English" in out[0] and "French" in out[0] and "hello" in out[0]


@pytest.mark.slow
def test_run_translation_with_prompt_fn(tmp_path):
    """Custom prompt fn must be honored end-to-end and reflected in the JSONL."""
    out = tmp_path / "run"
    # EchoTranslator returns the prompt's last paragraph; with shouty_prompt
    # the entire prompt IS the translation surface.
    translated = run_translation(
        translator=EchoTranslator(),
        directions=[("eng_Latn", "fra_Latn")],
        output_dir=out,
        limit=2,
        progress=False,
        prompt_fn=shouty_prompt,
    )
    assert translated == [("eng_Latn", "fra_Latn")]
    rows = [
        json.loads(line)
        for line in (out / "eng_Latn-fra_Latn.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    for r in rows:
        # shouty_prompt returns the upper-cased src_text after a header; EchoTranslator
        # returns the part after the last \n\n which doesn't exist here, so we get
        # the whole prompt back. The translation should at least contain UPPERCASE source.
        assert r["src_text"].upper() in r["mt_text"]


@pytest.mark.slow
def test_cli_with_custom_prompt_fn_records_in_manifest(tmp_path):
    out = tmp_path / "run"
    from bouquet_eval.cli import main

    rc = main(
        [
            "-v",
            "translate",
            "--translator",
            f"{__name__}:EchoTranslator",
            "--prompt-fn",
            f"{__name__}:make_prefixed_prompt",
            "--prompt-kwargs",
            json.dumps({"prefix": "PFX:"}),
            "--src-lang",
            "eng_Latn",
            "--tgt-lang",
            "fra_Latn",
            "--limit",
            "1",
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 0

    rows = [
        json.loads(line)
        for line in (out / "eng_Latn-fra_Latn.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    # Custom prompt fn used PREFIX text -> EchoTranslator echoes it back.
    assert "PFX:" in rows[0]["mt_text"]

    history = json.loads((out / "manifest.json").read_text())
    assert history[0]["prompt_fn"] == f"{__name__}:make_prefixed_prompt"
    assert history[0]["prompt_kwargs"] == {"prefix": "PFX:"}
    assert history[0]["prompt_template"] is None  # not the default builder


def test_cli_rejects_bad_prompt_kwargs(tmp_path):
    from bouquet_eval.cli import main

    with pytest.raises(SystemExit, match="not valid JSON"):
        main(
            [
                "translate",
                "--translator",
                f"{__name__}:EchoTranslator",
                "--prompt-fn",
                f"{__name__}:shouty_prompt",
                "--prompt-kwargs",
                "{not json",
                "--src-lang",
                "eng_Latn",
                "--tgt-lang",
                "fra_Latn",
                "--output-dir",
                str(tmp_path / "x"),
            ]
        )
