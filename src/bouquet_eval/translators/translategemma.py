# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Opt-in TranslateGemma prompting without its structured-message language lookup.

Pair ``TranslateGemmaTranslator`` with ``translategemma_prompt`` through the
existing ``--translator`` / ``--prompt-fn`` hooks. The prompt renders the native
translation instruction; the chat template only adds Gemma turn markers.
Unmapped languages keep their Bouquet names and codes, not a supported-language
substitute. This bypasses template rejection, not model-generated refusals.
"""

from __future__ import annotations

from typing import Any

from bouquet_eval.prompt import lang_name
from bouquet_eval.translate import VllmChatTranslator

GEMMA_CHAT_TEMPLATE = (
    "{% if messages | length != 1 or messages[0]['role'] != 'user' "
    "or messages[0]['content'] is not string %}"
    "{{ raise_exception('Expected exactly one string user message.') }}{% endif %}"
    "{{ bos_token }}"
    "{{ '<start_of_turn>user\\n' + messages[0]['content'] + '<end_of_turn>\\n' }}"
    "{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}"
)

# Exact aliases verified against the native template; this is not a support list.
_NATIVE_LANGUAGES = {
    "aar_Latn": ("Afar", "aa"),
    "amh_Ethi": ("Amharic", "am"),
    "cmn_Hans": ("Chinese", "zh-Hans"),
    "cmn_Hant": ("Chinese", "zh-Hant"),
    "deu_Latn": ("German", "de"),
    "eng_Latn": ("English", "en"),
    "fra_Latn": ("French", "fr"),
    "hin_Deva": ("Hindi", "hi"),
    "jpn_Jpan": ("Japanese", "ja"),
    "srp_Cyrl": ("Serbian", "sr-Cyrl"),
    "ukr_Cyrl": ("Ukrainian", "uk"),
}


def translategemma_prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
    """Render the native instruction, preserving unmapped language identities."""
    src_name, src_code = _NATIVE_LANGUAGES.get(src_lang, (lang_name(src_lang), src_lang))
    tgt_name, tgt_code = _NATIVE_LANGUAGES.get(tgt_lang, (lang_name(tgt_lang), tgt_lang))
    return (
        f"You are a professional {src_name} ({src_code}) to {tgt_name} ({tgt_code}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original {src_name} text "
        f"while adhering to {tgt_name} grammar, vocabulary, and cultural sensitivities.\n"
        f"Produce only the {tgt_name} translation, without any additional explanations or commentary. "
        f"Please translate the following {src_name} text into {tgt_name}:\n\n\n"
        f"{src_text.strip()}"
    )


class TranslateGemmaTranslator(VllmChatTranslator):
    """Reuse vLLM loading/sampling but replace TranslateGemma's chat template.

    All parent initialization settings are available except system prompts and
    reasoning parsers. Native generation-config stopping remains in effect.
    """

    def __init__(
        self, model: str = "google/translategemma-4b-it", system_prompt: str = "", **kwargs: Any
    ) -> None:
        if system_prompt:
            raise ValueError("TranslateGemma expects no system prompt.")
        if kwargs.get("reasoning_parser") is not None:
            raise ValueError("TranslateGemma does not use a reasoning parser.")
        super().__init__(model=model, system_prompt="", **kwargs)

    def translate(self, prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        chat_kwargs = {}
        if self.chat_template_kwargs:
            chat_kwargs["chat_template_kwargs"] = self.chat_template_kwargs
        outputs = self.llm.chat(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            sampling_params=self.sampling_params,
            chat_template=GEMMA_CHAT_TEMPLATE,
            chat_template_content_format="string",
            add_generation_prompt=True,
            # The template supplies BOS; Gemma's multimodal defaults would add it again.
            tokenization_kwargs={"add_special_tokens": False},
            use_tqdm=False,
            **chat_kwargs,
        )
        return [output.outputs[0].text.strip() for output in outputs]
