# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from bouquet_eval.prompt import LANG_NAMES, build_prompt, build_prompts, lang_name


def test_lang_name_known():
    assert lang_name("eng_Latn") == "English"
    assert lang_name("fra_Latn") == "French"


def test_lang_name_unknown_falls_back():
    assert lang_name("zzz_Zzzz") == "zzz_Zzzz"


def test_build_prompt_format():
    out = build_prompt("eng_Latn", "fra_Latn", "Hello world.")
    assert "English" in out
    assert "French" in out
    assert "Hello world." in out
    assert " write only its translation" in out


def test_build_prompts_batch():
    out = build_prompts("eng_Latn", "deu_Latn", ["A", "B", "C"])
    assert len(out) == 3
    assert all("German" in p for p in out)


def test_some_high_resource_langs_present():
    for code in ["eng_Latn", "spa_Latn", "rus_Cyrl", "jpn_Jpan", "arz_Arab", "hin_Deva"]:
        assert code in LANG_NAMES
