# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""bouquet-eval: minimal BOUQuET MT benchmark runner.

Public API for programmatic use:

- :class:`Translator` -- the Protocol any translator implementation must satisfy.
- :class:`TranslationResult` -- optional return type that lets translators
  attach per-row metadata to the JSONL output.
- :data:`PromptFn` -- the ``(src_lang, tgt_lang, src_text) -> str`` callable type.
- :func:`run_translation` -- drive a Translator over a set of directions and
  write per-direction JSONL files (atomic, resumable). Mirrors what the CLI does.
- :func:`load_translator_from_spec`, :func:`load_prompt_fn_from_spec` --
  resolve ``package.module:Name`` strings to concrete objects, used by the CLI's
  ``--translator`` and ``--prompt-fn`` flags.
"""

from bouquet_eval.datasets import BouquetDataset, DatasetAdapter, ParquetDataset
from bouquet_eval.metaeval import metaevaluate, run_metric_scoring
from bouquet_eval.prompt import PromptFn, load_prompt_fn_from_spec
from bouquet_eval.runner import run_translation
from bouquet_eval.translate import TranslationResult, Translator, load_translator_from_spec

__version__ = "0.1.0"

__all__ = [
    "BouquetDataset",
    "DatasetAdapter",
    "ParquetDataset",
    "PromptFn",
    "TranslationResult",
    "Translator",
    "load_prompt_fn_from_spec",
    "load_translator_from_spec",
    "metaevaluate",
    "run_metric_scoring",
    "run_translation",
    "__version__",
]
