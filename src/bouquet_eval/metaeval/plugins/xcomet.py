# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""XCOMET as a plug-in meta-evaluation metric (and an example plug-in).

Needs the ``xcomet`` extra (``unbabel-comet``), which conflicts with the
``vllm`` extra, so install it into its own environment::

    UV_PROJECT_ENVIRONMENT=.venv-xcomet uv sync --extra xcomet
    .venv-xcomet/bin/bouquet-eval meta-run --all --output-dir meta_runs/xcomet_both/ \\
        --metric bouquet_eval.metaeval.plugins.xcomet:make_xcomet \\
        --metric-kwargs '{"mode": "both"}'

``mode`` selects the inputs: ``"src"`` (source only, QE), ``"ref"`` (reference
only) or ``"both"``; the scores land in an ``xcomet_<mode>`` column. Defaults
follow the OMT technical report: ``Unbabel/XCOMET-XL`` in float16, batch size 64.

Multiple GPUs: the model runs on one GPU, the first visible one. Do not use
COMET's own multi-GPU mode (``predict(gpus>1)``). It starts DDP copies of the
whole command, and after each ``predict`` call every copy except rank 0 calls
``exit()``. That suits a single call, but we call ``predict`` once per
direction, so later calls would wait for processes that are gone. Instead, run
one process per GPU with ``--shard``, then metaevaluate once::

    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i .venv-xcomet/bin/bouquet-eval meta-score --all \\
        --metric bouquet_eval.metaeval.plugins.xcomet:make_xcomet \\
        --metric-kwargs '{"mode": "both"}' --shard $i/8 --output-dir meta_runs/xcomet_both/ &
    done; wait
    .venv/bin/bouquet-eval metaevaluate --metric xcomet_both --output-dir meta_runs/xcomet_both/

A plug-in factory only has to return a single-column :class:`MetricSpec`. Keep
the factory cheap and load models lazily: it also runs for already-scored
outputs, just to learn the column name.
"""

from __future__ import annotations

from functools import lru_cache

from bouquet_eval.metaeval.metrics import MetricSpec

MODES = {"src": (True, False), "ref": (False, True), "both": (True, True)}


@lru_cache(maxsize=1)
def _load_model(model: str, fp16: bool):
    from comet import download_model, load_from_checkpoint

    m = load_from_checkpoint(download_model(model))
    return m.half() if fp16 else m


def make_xcomet(
    mode: str = "both",
    model: str = "Unbabel/XCOMET-XL",
    batch_size: int = 64,
    fp16: bool = True,
) -> MetricSpec:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}.")
    use_src, use_ref = MODES[mode]
    column = f"xcomet_{mode}"

    def score(sources, translations, references):
        # Missing segments are left out (not blank): XCOMET handles each subset natively.
        data = []
        for s, t, r in zip(sources, translations, references, strict=True):
            row = {"mt": t}
            if use_src:
                row["src"] = s
            if use_ref:
                row["ref"] = r
            data.append(row)
        out = _load_model(model, fp16).predict(
            data, batch_size=batch_size, gpus=1, progress_bar=False
        )
        return {column: [float(x) for x in out.scores]}

    return MetricSpec(columns=(column,), score_fn=score, needs_ref=use_ref)
