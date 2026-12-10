# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""CPU-only adapter tests, plus opt-in parity with a locally cached tokenizer."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
from jinja2 import Environment, StrictUndefined

from bouquet_eval import load_prompt_fn_from_spec, load_translator_from_spec, run_translation
from bouquet_eval.data import Pair
from bouquet_eval.io import read_jsonl
from bouquet_eval.translate import VllmChatTranslator
from bouquet_eval.translators.translategemma import (
    GEMMA_CHAT_TEMPLATE,
    TranslateGemmaTranslator,
    translategemma_prompt,
)

SPEC = "bouquet_eval.translators.translategemma"


def test_native_instruction():
    prompt = translategemma_prompt("eng_Latn", "fra_Latn", "  Hello.\nHow are you?  ")
    assert prompt == (
        "You are a professional English (en) to French (fr) translator. "
        "Your goal is to accurately convey the meaning and nuances of the original English text "
        "while adhering to French grammar, vocabulary, and cultural sensitivities.\n"
        "Produce only the French translation, without any additional explanations or commentary. "
        "Please translate the following English text into French:\n\n\nHello.\nHow are you?"
    )
    assert "<start_of_turn>" not in prompt


@pytest.mark.parametrize(
    ("code", "description"),
    [
        ("crk_Cans", "Plains Cree (Unified Canadian Aboriginal Syllabics script)"),
        ("crk_Latn", "Plains Cree (Latin script)"),
        ("hin_Latn", "Hindi (Latin script)"),
        ("por_Latn_braz1246", "Portuguese (Brazilian Portuguese dialect)"),
        ("not_in_bouquet", "not_in_bouquet"),
    ],
)
def test_unmapped_language_identity(code, description):
    forward = translategemma_prompt("eng_Latn", code, "original")
    reverse = translategemma_prompt(code, "eng_Latn", "original")
    assert f"English (en) to {description} ({code}) translator." in forward
    assert f"{description} ({code}) to English (en) translator." in reverse
    assert forward.endswith("\n\n\noriginal")


def test_native_script_distinctions():
    simplified = translategemma_prompt("eng_Latn", "cmn_Hans", "Hello.")
    traditional = translategemma_prompt("eng_Latn", "cmn_Hant", "Hello.")
    assert "Chinese (zh-Hans)" in simplified
    assert "Chinese (zh-Hant)" in traditional
    assert simplified != traditional
    assert "Serbian (sr-Cyrl)" in translategemma_prompt("eng_Latn", "srp_Cyrl", "Hello.")


@pytest.mark.parametrize(
    "text", ["", "\n  ", "caf\u00e9\n\nsecond paragraph", "{{ arbitrary }} {text}"]
)
def test_source_text_preserved_except_outer_whitespace(text):
    prompt = translategemma_prompt("eng_Latn", "fra_Latn", text)
    assert prompt.split("into French:\n\n\n", 1)[1] == text.strip()


def _raise_exception(message):
    raise ValueError(message)


def _render(messages, add_generation_prompt=True):
    template = Environment(undefined=StrictUndefined).from_string(GEMMA_CHAT_TEMPLATE)
    return template.render(
        messages=messages,
        bos_token="<bos>",
        add_generation_prompt=add_generation_prompt,
        raise_exception=_raise_exception,
    )


@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_turn_framing(add_generation_prompt):
    prompt = "  arbitrary instruction\n\nsource  "
    rendered = _render([{"role": "user", "content": prompt}], add_generation_prompt)
    expected = f"<bos><start_of_turn>user\n{prompt}<end_of_turn>\n"
    if add_generation_prompt:
        expected += "<start_of_turn>model\n"
    assert rendered == expected
    assert rendered.count("<bos>") == 1


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "system", "content": "instruction"}],
        [{"role": "user", "content": [{"type": "text", "text": "source"}]}],
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
    ],
)
def test_template_rejects_invalid_conversations(messages):
    with pytest.raises(ValueError, match="exactly one string user message"):
        _render(messages)


@pytest.fixture
def fake_parent(monkeypatch):
    calls = []

    def fake_init(self, **kwargs):
        calls.append(kwargs)
        self.chat_template_kwargs = kwargs.get("chat_template_kwargs")
        self.sampling_params = object()
        self.llm = SimpleNamespace(
            chat=lambda messages, **kwargs: [
                SimpleNamespace(outputs=[SimpleNamespace(text=message[0]["content"])])
                for message in messages
            ]
        )

    monkeypatch.setattr(VllmChatTranslator, "__init__", fake_init)
    return calls


def test_initialization_and_public_loaders(fake_parent):
    translator = load_translator_from_spec(
        f"{SPEC}:TranslateGemmaTranslator",
        {"model": "local-model", "max_tokens": 700, "seed": 42, "tensor_parallel_size": 2},
    )
    assert isinstance(translator, TranslateGemmaTranslator)
    assert fake_parent == [
        {
            "model": "local-model",
            "system_prompt": "",
            "max_tokens": 700,
            "seed": 42,
            "tensor_parallel_size": 2,
        }
    ]
    prompt_fn = load_prompt_fn_from_spec(f"{SPEC}:translategemma_prompt")
    assert "English (en) to French (fr)" in prompt_fn("eng_Latn", "fra_Latn", "hello")


def test_default_model(fake_parent):
    TranslateGemmaTranslator()
    assert fake_parent[0]["model"] == "google/translategemma-4b-it"


@pytest.mark.parametrize(
    "kwargs", [{"system_prompt": "instruction"}, {"reasoning_parser": "qwen3"}]
)
def test_unsupported_settings_rejected_before_model_loading(fake_parent, kwargs):
    with pytest.raises(ValueError):
        TranslateGemmaTranslator(**kwargs)
    assert fake_parent == []


def test_empty_batch_does_not_call_engine(fake_parent):
    translator = TranslateGemmaTranslator()

    def fail(*args, **kwargs):
        raise AssertionError("empty batches must not invoke vLLM")

    translator.llm.chat = fail
    assert translator.translate([]) == []


@pytest.mark.parametrize("template_kwargs", [None, {"custom_flag": True}])
def test_translate_forwards_template_and_preserves_output_order(fake_parent, template_kwargs):
    translator = TranslateGemmaTranslator(chat_template_kwargs=template_kwargs)
    calls = []

    def chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=text)])
            for text in ["  second translation \n", " I cannot translate this language. ", "\n"]
        ]

    translator.llm.chat = chat
    prompts = ["source B", "source A", "source C"]
    assert translator.translate(prompts) == [
        "second translation",
        "I cannot translate this language.",
        "",
    ]
    messages, kwargs = calls[0]
    assert messages == [[{"role": "user", "content": prompt}] for prompt in prompts]
    assert kwargs == {
        "sampling_params": translator.sampling_params,
        "chat_template": GEMMA_CHAT_TEMPLATE,
        "chat_template_content_format": "string",
        "add_generation_prompt": True,
        "tokenization_kwargs": {"add_special_tokens": False},
        "use_tqdm": False,
        **({"chat_template_kwargs": template_kwargs} if template_kwargs else {}),
    }


def test_runner_integration_without_network(tmp_path, monkeypatch, fake_parent):
    pairs = [Pair("First. Second.", "Reference.", "P1-S1"), Pair("Another.", "Other.", "P2-S1")]
    monkeypatch.setattr("bouquet_eval.data.load_direction", lambda *args, **kwargs: pairs)
    translator = TranslateGemmaTranslator()
    seen = []

    def chat(messages, **kwargs):
        seen.extend(messages)
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=f" output {i} ")])
            for i in range(len(messages))
        ]

    translator.llm.chat = chat
    directions = [("eng_Latn", "crk_Cans")]
    assert (
        run_translation(
            translator, directions, tmp_path, progress=False, prompt_fn=translategemma_prompt
        )
        == directions
    )
    rows = read_jsonl(tmp_path / "eng_Latn-crk_Cans.jsonl")
    assert [row["mt_text"] for row in rows] == ["output 0", "output 1"]
    assert [row["uniq_id"] for row in rows] == ["P1-S1", "P2-S1"]
    assert rows[0]["src_text"] == "First. Second."
    assert rows[0]["ref_text"] == "Reference."
    assert seen[0][0]["content"].endswith("\n\n\nFirst. Second.")
    assert "crk_Cans" in seen[0][0]["content"]
    seen.clear()
    assert run_translation(translator, directions, tmp_path, progress=False) == []
    assert seen == []


def test_cli_wiring_and_manifest(tmp_path, monkeypatch, fake_parent):
    from bouquet_eval.cli import main

    monkeypatch.setattr("bouquet_eval.translate.seed_everything", lambda seed: None)
    monkeypatch.setattr(
        "bouquet_eval.data.select_directions", lambda **kwargs: [("eng_Latn", "fra_Latn")]
    )
    monkeypatch.setattr(
        "bouquet_eval.data.load_direction",
        lambda *args, **kwargs: [Pair("Hello.", "Bonjour.", "P1-S1")],
    )
    kwargs = {"model": "local-model", "max_tokens": 512}
    assert (
        main(
            [
                "translate",
                "--translator",
                f"{SPEC}:TranslateGemmaTranslator",
                "--translator-kwargs",
                json.dumps(kwargs),
                "--prompt-fn",
                f"{SPEC}:translategemma_prompt",
                "--directions",
                "eng_Latn-fra_Latn",
                "--limit",
                "1",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    row = read_jsonl(tmp_path / "eng_Latn-fra_Latn.jsonl")[0]
    assert row["mt_text"] == translategemma_prompt("eng_Latn", "fra_Latn", "Hello.")
    assert row["uniq_id"] == "P1-S1"
    assert fake_parent == [{"system_prompt": "", **kwargs}]
    manifest = json.loads((tmp_path / "manifest.json").read_text())[0]
    assert manifest["translator_kwargs"] == kwargs
    assert manifest["prompt_fn"] == f"{SPEC}:translategemma_prompt"
    assert manifest["prompt_template"] is None


@pytest.fixture(scope="module")
def cached_tokenizer():
    path = os.environ.get("TRANSLATEGEMMA_TOKENIZER")
    if not path:
        pytest.skip("Set TRANSLATEGEMMA_TOKENIZER to a local tokenizer snapshot.")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("src", "tgt", "src_code", "tgt_code"),
    [
        ("eng_Latn", "fra_Latn", "en", "fr"),
        ("fra_Latn", "eng_Latn", "fr", "en"),
        ("eng_Latn", "deu_Latn", "en", "de"),
        ("ukr_Cyrl", "eng_Latn", "uk", "en"),
        ("eng_Latn", "cmn_Hans", "en", "zh-Hans"),
        ("eng_Latn", "cmn_Hant", "en", "zh-Hant"),
        ("eng_Latn", "hin_Deva", "en", "hi"),
        ("eng_Latn", "jpn_Jpan", "en", "ja"),
        ("eng_Latn", "srp_Cyrl", "en", "sr-Cyrl"),
        ("aar_Latn", "amh_Ethi", "aa", "am"),
    ],
)
@pytest.mark.parametrize("text", [" Hello.\nHow are you? ", "caf\u00e9\n\nparagraph", ""])
def test_cached_native_token_parity(cached_tokenizer, src, tgt, src_code, tgt_code, text):
    native = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": src_code,
                    "target_lang_code": tgt_code,
                    "text": text,
                }
            ],
        }
    ]
    custom = [{"role": "user", "content": translategemma_prompt(src, tgt, text)}]
    native_ids = cached_tokenizer.apply_chat_template(
        native, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    custom_ids = cached_tokenizer.apply_chat_template(
        custom,
        chat_template=GEMMA_CHAT_TEMPLATE,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    assert custom_ids == native_ids
    assert custom_ids.count(cached_tokenizer.bos_token_id) == 1


@pytest.mark.slow
def test_cached_two_stage_tokenization(cached_tokenizer, fake_parent):
    translator = TranslateGemmaTranslator()
    calls = []
    native_ids = cached_tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": "en",
                        "target_lang_code": "fr",
                        "text": "Hello.",
                    }
                ],
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )

    def chat(messages, **kwargs):
        rendered = cached_tokenizer.apply_chat_template(
            messages[0],
            chat_template=kwargs["chat_template"],
            tokenize=False,
            add_generation_prompt=kwargs["add_generation_prompt"],
        )
        # vLLM's multimodal renderer tokenizes the rendered string in a second step.
        ids = cached_tokenizer.encode(rendered, **kwargs.get("tokenization_kwargs", {}))
        calls.append(ids)
        return [SimpleNamespace(outputs=[SimpleNamespace(text="Bonjour.")])]

    translator.llm.chat = chat
    assert translator.translate([translategemma_prompt("eng_Latn", "fra_Latn", "Hello.")]) == [
        "Bonjour."
    ]
    assert calls == [native_ids]
    assert calls[0].count(cached_tokenizer.bos_token_id) == 1
