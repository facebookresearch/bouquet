# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Zero-shot translation prompt + extension point for custom prompt functions.

The default prompt function (:func:`build_prompt`) renders a single hardcoded
zero-shot template. Users can plug in their own — including stateful ones such
as a RAG retriever — by implementing the :data:`PromptFn` callable signature
and pointing the CLI at it via ``--prompt-fn pkg.mod:Name`` (which calls
:func:`load_prompt_fn_from_spec`).

A custom prompt fn is responsible for whatever language-name / template /
example-retrieval logic it needs. The default :data:`LANG_NAMES` table is
intentionally minimal and is not used unless the default :func:`build_prompt`
is in play.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PromptFn = Callable[[str, str, str], str]
"""Signature: ``(src_lang, tgt_lang, src_text) -> rendered_user_message``."""

TOWER_STYLE_LONG_TEMPLATE = (
    "Translate the following text from {src_name} into {tgt_name}."
    "\nPlease write only its translation to {tgt_name}, without any additional comments."
    "\nMake sure that your response is a translation to {tgt_name} and not the original text."
    "\n{src_name}: {src_text}"
    "\n{tgt_name}:"
)
USER_TEMPLATE = TOWER_STYLE_LONG_TEMPLATE


DEFAULT_SYSTEM_PROMPT = ""


def lang_name(code: str) -> str:
    """Return a human-readable name for a BOUQuET language code, or the code itself."""
    return LANG_NAMES.get(code, code)


def build_prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
    """Render the default zero-shot user message for one example."""
    return USER_TEMPLATE.format(
        src_name=lang_name(src_lang),
        tgt_name=lang_name(tgt_lang),
        src_text=src_text,
    )


def make_named_prompt(names_file: str) -> PromptFn:
    """Default BOUQuET template with an explicit, versioned language-name map.

    The map must cover both sides of every requested direction; missing names
    fail instead of silently changing the experiment to raw-code prompting.
    """
    import json
    from pathlib import Path

    names = json.loads(Path(names_file).read_text())
    if not isinstance(names, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in names.items()
    ):
        raise ValueError("Language names must be a JSON object mapping codes to non-empty names.")

    def prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
        return USER_TEMPLATE.format(
            src_name=names[src_lang], tgt_name=names[tgt_lang], src_text=src_text
        )

    return prompt


def build_prompts(
    src_lang: str,
    tgt_lang: str,
    src_texts: list[str],
    prompt_fn: PromptFn | None = None,
) -> list[str]:
    """Render prompts for a batch of source sentences.

    If ``prompt_fn`` is None, uses the default :func:`build_prompt`. Otherwise
    invokes ``prompt_fn(src_lang, tgt_lang, src_text)`` per row.
    """
    fn = prompt_fn or build_prompt
    return [fn(src_lang, tgt_lang, s) for s in src_texts]


def load_prompt_fn_from_spec(spec: str, kwargs: dict[str, Any] | None = None) -> PromptFn:
    """Import ``pkg.module:Name`` and call it with ``**kwargs``; expect a callable.

    The named attribute may itself be a plain function (in which case it's
    returned directly when ``kwargs`` is empty) or a factory that returns a
    function. Either way, the result must be callable as
    ``fn(src_lang, tgt_lang, src_text) -> str``.

    For stateful prompts (e.g. a RAG retriever holding an in-memory index),
    use the factory pattern::

        def make_my_rag_prompt(index_path: str) -> PromptFn:
            index = load_index(index_path)
            def prompt_fn(src_lang, tgt_lang, src_text):
                examples = index.retrieve(src_text)
                return render_with_examples(src_lang, tgt_lang, src_text, examples)
            return prompt_fn
    """
    from bouquet_eval.translate import _import_attr

    attr = _import_attr(spec)
    obj = attr if kwargs is None else attr(**kwargs)
    if not callable(obj):
        raise TypeError(f"Object returned by {spec!r} is not callable as a prompt function.")
    return obj


# Language name lookup: covers the current BOUQuET languages.
# Language and script names are taken from the `langcodes` package (CLDR-based).
# Script is omitted for the "well known" languages that have only one "default" choice.
LANG_NAMES: dict[str, str] = {
    "aar_Latn": "Afar (Latin script)",
    "abl_Latn": "Lampung Nyo (Latin script)",
    "afr_Latn": "Afrikaans",
    "agr_Latn": "Aguaruna (Latin script)",
    "aiq_Arab": "Aimaq (Arabic script)",
    "als_Latn": "Tosk Albanian",
    "amh_Ethi": "Amharic",
    "ami_Latn": "Amis (Latin script)",
    "ane_Latn": "Xârâcùù (Latin script)",
    "apc_Arab": "North Levantine Arabic",
    "arh_Latn": "Arhuaco (Latin script)",
    "arn_Latn": "Mapuche (Latin script)",
    "arz_Arab": "Egyptian Arabic",
    "arz_Latn": "Egyptian Arabic (Latin script)",
    "asm_Beng": "Assamese",
    "ayr_Latn": "Central Aymara",
    "ayz_Latn": "Mai Brat (Latin script)",
    "azb_Arab": "South Azerbaijani (Arabic script)",
    "azj_Latn": "North Azerbaijani (Latin script)",
    "azm_Latn": "Ipalapa Amuzgo (Latin script)",
    "azz_Latn": "Highland Puebla Nahuatl (Latin script)",
    "bak_Cyrl": "Bashkir",
    "bam_Latn": "Bambara (Latin script)",
    "bas_Latn": "Basaa (Latin script)",
    "bba_Latn": "Baatonum (Latin script)",
    "bel_Cyrl": "Belarusian",
    "ben_Beng": "Bangla",
    "ben_Latn": "Bangla (Latin script)",
    "bft_Arab": "Balti (Arabic script)",
    "bhb_Deva": "Bhili (Devanagari script)",
    "bho_Deva": "Bhojpuri",
    "bod_Tibt": "Tibetan",
    "bos_Latn": "Bosnian (Latin script)",
    "bre_Latn": "Breton (Latin script)",
    "brh_Arab": "Brahui (Arabic script)",
    "brx_Deva": "Bodo (Devanagari script)",
    "bsh_Arab": "Kati (Arabic script)",
    "bsk_Arab": "Burushaski (Arabic script)",
    "bul_Cyrl": "Bulgarian",
    "cak_Latn": "Kaqchikel (Latin script)",
    "cat_Latn": "Catalan",
    "ceb_Latn": "Cebuano",
    "ces_Latn": "Czech",
    "che_Cyrl": "Chechen (Cyrillic script)",
    "chr_Cher": "Cherokee (Cherokee script)",
    "chv_Cyrl": "Chuvash (Cyrillic script)",
    "cja_Arab": "Western Cham (Arabic script)",
    "cjk_Latn": "Chokwe",
    "ckb_Arab": "Central Kurdish",
    "ckl_Latn": "Cibak (Latin script)",
    "cmn_Hans": "Mandarin Chinese (Simplified script)",
    "cmn_Hant": "Mandarin Chinese (Traditional script)",
    "crk_Cans": "Plains Cree (Unified Canadian Aboriginal Syllabics script)",
    "crk_Latn": "Plains Cree (Latin script)",
    "cux_Latn": "Tepeuxila Cuicatec (Latin script)",
    "cym_Latn": "Welsh",
    "dan_Latn": "Danish",
    "daq_Deva": "Dandami Maria (Devanagari script)",
    "deu_Latn": "German",
    "dgo_Deva": "Dogri (individual language) (Devanagari script)",
    "dik_Latn": "Southwestern Dinka",
    "diq_Latn": "Dimli (individual language) (Latin script)",
    "div_Thaa": "Divehi (Thaana script)",
    "djc_Latn": "Dar Daju Daju (Latin script)",
    "dje_Latn": "Zarma (Latin script)",
    "dtm_Latn": "Tomo Kan Dogon (Latin script)",
    "dts_Latn": "Toro So Dogon (Latin script)",
    "dua_Latn": "Duala (Latin script)",
    "dzo_Tibt": "Dzongkha",
    "ekk_Latn": "Standard Estonian (Latin script)",
    "ell_Grek": "Greek",
    "enb_Latn": "Markweeta (Latin script)",
    "eng_Latn": "English",
    "enl_Latn": "Enlhet (Latin script)",
    "eto_Latn": "Eton (Cameroon) (Latin script)",
    "eus_Latn": "Basque",
    "ewo_Latn": "Ewondo (Latin script)",
    "fao_Latn": "Faroese",
    "fia_Copt": "Nobiin (Coptic script)",
    "fin_Latn": "Finnish",
    "fra_Latn": "French",
    "fry_Latn": "Western Frisian (Latin script)",
    "fuc_Latn": "Pulaar (Latin script)",
    "fuv_Latn": "Nigerian Fulfulde",
    "fvr_Latn": "Fur (Latin script)",
    "gax_Latn": "Borana-Arsi-Guji Oromo (Latin script)",
    "gaz_Latn": "West Central Oromo",
    "gil_Latn": "Gilbertese (Latin script)",
    "gkp_Latn": "Guinea Kpelle (Latin script)",
    "gla_Latn": "Scottish Gaelic",
    "gle_Latn": "Irish",
    "glg_Latn": "Galician",
    "gom_Deva": "Goan Konkani (Devanagari script)",
    "guc_Latn": "Wayuu (Latin script)",
    "gug_Latn": "Paraguayan Guaraní (Latin script)",
    "guj_Gujr": "Gujarati",
    "guz_Latn": "Gusii (Latin script)",
    "gxx_Latn": "Wè Southern (Latin script)",
    "hat_Latn": "Haitian Creole",
    "hau_Latn": "Hausa",
    "heb_Hebr": "Hebrew",
    "heh_Latn": "Hehe (Latin script)",
    "hin_Deva": "Hindi",
    "hin_Latn": "Hindi (Latin script)",
    "hne_Deva": "Chhattisgarhi",
    "hrv_Latn": "Croatian",
    "hun_Latn": "Hungarian",
    "hve_Latn": "San Dionisio Del Mar Huave (Latin script)",
    "hye_Armn": "Armenian",
    "ibo_Latn": "Igbo",
    "ijc_Latn": "Izon (Latin script)",
    "ilo_Latn": "Iloko",
    "ind_Latn": "Indonesian",
    "irk_Latn": "Iraqw (Latin script)",
    "isl_Latn": "Icelandic",
    "ita_Latn": "Italian",
    "jav_Latn": "Javanese",
    "jmc_Latn": "Machame (Latin script)",
    "jnj_Latn": "Yemsa (Latin script)",
    "jpn_Jpan": "Japanese",
    "kaa_Cyrl": "Kara-Kalpak (Cyrillic script)",
    "kac_Latn": "Kachin",
    "kai_Latn": "Karekare (Latin script)",
    "kal_Latn": "Kalaallisut (Latin script)",
    "kam_Latn": "Kamba",
    "kan_Knda": "Kannada",
    "kat_Geor": "Georgian",
    "kaz_Cyrl": "Kazakh",
    "kea_Latn": "Kabuverdianu",
    "kek_Latn": "Kekchí (Latin script)",
    "khk_Cyrl": "Halh Mongolian",
    "khm_Khmr": "Khmer",
    "khq_Latn": "Koyra Chiini (Latin script)",
    "khw_Arab": "Khowar (Arabic script)",
    "kin_Latn": "Kinyarwanda",
    "kir_Cyrl": "Kyrgyz",
    "kls_Arab": "Kalasha (Arabic script)",
    "kmb_Latn": "Kimbundu",
    "kmr_Latn": "Northern Kurdish",
    "knc_Arab": "Central Kanuri (Arabic script)",
    "knw_Latn": "Kung-Ekoka (Latin script)",
    "kor_Kore": "Korean (Korean script)",
    "krt_Latn": "Tumari Kanuri (Latin script)",
    "kru_Deva": "Kurukh (Devanagari script)",
    "ksf_Latn": "Bafia (Latin script)",
    "ktu_Latn": "Kituba (Democratic Republic of Congo) (Latin script)",
    "kuj_Latn": "Kuria (Latin script)",
    "kwy_Latn": "San Salvador Kongo (Latin script)",
    "kxp_Arab": "Wadiyara Koli (Arabic script)",
    "lao_Laoo": "Lao",
    "led_Latn": "Lendu (Latin script)",
    "lgg_Latn": "Lugbara (Latin script)",
    "lij_Latn": "Ligurian",
    "lim_Latn": "Limburgish",
    "lin_Latn": "Lingala",
    "lir_Latn": "Liberian English (Latin script)",
    "lit_Latn": "Lithuanian",
    "loa_Latn": "Loloda (Latin script)",
    "loh_Latn": "Narim (Latin script)",
    "lug_Latn": "Ganda",
    "luo_Latn": "Luo (Kenya and Tanzania)",
    "lvs_Latn": "Standard Latvian",
    "maf_Latn": "Mafa (Latin script)",
    "mai_Deva": "Maithili",
    "mal_Mlym": "Malayalam",
    "mam_Latn": "Mam (Latin script)",
    "mar_Deva": "Marathi",
    "mas_Latn": "Masai (Latin script)",
    "mey_Latn": "Hassaniyya (Latin script)",
    "mie_Latn": "Ocotepec Mixtec (Latin script)",
    "min_Arab": "Minangkabau (Arabic script)",
    "miq_Latn": "Mískito (Latin script)",
    "mkd_Cyrl": "Macedonian",
    "mlt_Latn": "Maltese",
    "mos_Latn": "Mossi",
    "mri_Latn": "Māori",
    "mtq_Latn": "Muong (Latin script)",
    "mya_Mymr": "Burmese",
    "mzl_Latn": "Mazatlán Mixe (Latin script)",
    "naq_Latn": "Nama (Latin script)",
    "nhe_Latn": "Eastern Huasteca Nahuatl (Latin script)",
    "nld_Latn": "Dutch",
    "nlv_Latn": "Orizaba Nahuatl (Latin script)",
    "nno_Latn": "Norwegian Nynorsk",
    "npi_Deva": "Nepali (individual language)",
    "nso_Latn": "Northern Sotho",
    "nus_Latn": "Nuer",
    "nya_Latn": "Nyanja",
    "ory_Orya": "Odia (individual language)",
    "pan_Guru": "Punjabi (Gurmukhi script)",
    "pbs_Latn": "Central Pame (Latin script)",
    "pbt_Arab": "Southern Pashto",
    "pcm_Latn": "Nigerian Pidgin (Latin script)",
    "pes_Arab": "Iranian Persian",
    "plt_Latn": "Plateau Malagasy",
    "pol_Latn": "Polish",
    "por_Latn_braz1246": "Portuguese (Brazilian Portuguese dialect)",
    "quc_Latn": "Kʼicheʼ (Latin script)",
    "quh_Latn": "South Bolivian Quechua (Latin script)",
    "quz_Latn": "Cusco Quechua (Latin script)",
    "rob_Latn": "Tae' (Latin script)",
    "roh_Latn": "Romansh (Latin script)",
    "ron_Latn": "Romanian",
    "rus_Cyrl": "Russian",
    "sat_Olck": "Santali (Ol Chiki script)",
    "sba_Latn": "Ngambay (Latin script)",
    "scn_Latn": "Sicilian",
    "sgc_Latn": "Kipsigis (Latin script)",
    "shn_Mymr": "Shan",
    "sif_Latn": "Siamou (Latin script)",
    "sin_Sinh": "Sinhala",
    "skr_Arab": "Saraiki (Arabic script)",
    "slk_Latn": "Slovak",
    "slv_Latn": "Slovenian",
    "sme_Latn": "Northern Sami (Latin script)",
    "sna_Latn": "Shona",
    "snd_Arab": "Sindhi (Arabic script)",
    "som_Latn": "Somali",
    "sot_Latn": "Southern Sotho",
    "spa_Latn": "Spanish",
    "sro_Latn": "Campidanese Sardinian (Latin script)",
    "srp_Cyrl": "Serbian (Cyrillic script)",
    "ssw_Latn": "Swati",
    "sun_Latn": "Sundanese",
    "swe_Latn": "Swedish",
    "swh_Latn": "Swahili (individual language)",
    "szl_Latn": "Silesian",
    "tam_Latn": "Tamil (Latin script)",
    "tam_Taml": "Tamil",
    "taq_Latn": "Tamasheq (Latin script)",
    "taq_Tfng": "Tamasheq (Tifinagh script)",
    "tat_Cyrl": "Tatar",
    "tda_Latn": "Tagdal (Latin script)",
    "tel_Latn": "Telugu (Latin script)",
    "tel_Telu": "Telugu",
    "tgk_Cyrl": "Tajik",
    "tgl_Latn": "Filipino (Latin script)",
    "tha_Thai": "Thai",
    "tir_Ethi": "Tigrinya",
    "toc_Latn": "Coyutla Totonac (Latin script)",
    "tpi_Latn": "Tok Pisin",
    "tpl_Latn": "Tlacoapa Me'phaa (Latin script)",
    "tsg_Latn": "Tausug (Latin script)",
    "tsn_Latn": "Tswana",
    "tso_Latn": "Tsonga",
    "tsz_Latn": "Purepecha (Latin script)",
    "tui_Latn": "Tupuri (Latin script)",
    "tur_Latn": "Turkish",
    "twi_Latn": "Twi",
    "tzh_Latn": "Tzeltal (Latin script)",
    "tzm_Tfng": "Central Atlas Tamazight",
    "uig_Arab": "Uyghur",
    "ukr_Cyrl": "Ukrainian",
    "umb_Latn": "Umbundu",
    "urd_Arab": "Urdu",
    "urd_Latn": "Urdu (Latin script)",
    "uzn_Latn": "Northern Uzbek (Latin script)",
    "ven_Latn": "Venda (Latin script)",
    "vie_Latn": "Vietnamese",
    "vmw_Latn": "Makhuwa (Latin script)",
    "war_Latn": "Waray",
    "wlv_Latn": "Wichí Lhamtés Vejoz (Latin script)",
    "wol_Latn": "Wolof",
    "wuu_Hans": "Wu Chinese (Simplified script)",
    "xho_Latn": "Xhosa",
    "xuu_Latn": "Kxoe (Latin script)",
    "ydd_Hebr": "Eastern Yiddish",
    "ydg_Arab": "Yidgha (Arabic script)",
    "yor_Latn": "Yoruba",
    "yua_Latn": "Yucateco (Latin script)",
    "yue_Hant": "Cantonese (Traditional script)",
    "zai_Latn": "Isthmus Zapotec (Latin script)",
    "zne_Latn": "Zande (individual language) (Latin script)",
    "zsm_Latn": "Standard Malay",
    "zul_Latn": "Zulu",
}
