"""MetricX-24 reference-free / reference-based scoring.

Reimplementation adapted from
https://github.com/google-research/metricx with batched inference and a token
budget. Uses bucketed batching: prompts are sorted by length and packed so
that ``batch_size * max_seq_len <= max_batch_tokens``, which minimizes
padding waste and avoids OOM with variable-length sequences.

By default uses ``google/metricx-24-hybrid-xl-v2p6`` (loaded in float32; pass a
``-bfloat16`` repo variant such as ``google/metricx-24-hybrid-xl-v2p6-bfloat16``
to run in bf16). The model emits the quality score as the logit at vocab id
250089 of the first decoded token, clamped to [0, 25] (lower is better).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


def _create_token_budget_batches(
    prompts: list[str],
    tokenizer,
    max_batch_tokens: int,
    max_length: int,
) -> List[List[Tuple[int, str, int]]]:
    """Pack prompts into batches respecting ``num_samples * max_len <= budget``."""
    indexed: list[tuple[int, str, int]] = []
    for i, p in enumerate(prompts):
        toks = tokenizer.encode(p, add_special_tokens=True, truncation=False)
        indexed.append((i, p, min(len(toks), max_length)))
    indexed.sort(key=lambda x: x[2])

    batches: list[list[tuple[int, str, int]]] = []
    cur: list[tuple[int, str, int]] = []
    cur_max = 0
    for idx, prompt, length in indexed:
        new_max = max(cur_max, length)
        if cur and (len(cur) + 1) * new_max > max_batch_tokens:
            batches.append(cur)
            cur = []
            new_max = length
        cur.append((idx, prompt, length))
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def _build_prompts(
    translations: list[str],
    sources: Optional[list[str]],
    references: Optional[list[str]],
    qe: Optional[bool],
    style23: bool,
) -> list[str]:
    n = len(translations)
    if sources is None and references is None:
        raise ValueError("Provide at least one of sources or references.")
    src = sources if sources is not None else [""] * n
    ref = references if references is not None else [""] * n
    use_ref = (qe is False) or (qe is None and references is not None)
    prompts = []
    for s, c, r in zip(src, translations, ref):
        if style23:
            if use_ref:
                prompts.append(f"candidate: {c} reference: {r}")
            else:
                prompts.append(f"candidate: {c} source: {s}")
        else:
            if use_ref:
                prompts.append(f"source: {s} candidate: {c} reference: {r}")
            else:
                prompts.append(f"source: {s} candidate: {c}")
    return prompts


@dataclass
class MetricXConfig:
    model_name: str = "google/metricx-24-hybrid-xl-v2p6"
    #  "google/metricx-24-hybrid-large-v2p6"is faster, but we go for full reproducibility
    tokenizer_name: Optional[str] = "google/mt5-xl"
    qe: Optional[bool] = None  # None => auto from model name; True => QE-only
    style23: Optional[bool] = None
    device: str = "cuda"
    max_length: int = 3072
    max_batch_tokens: int = 16 * 3072

    def resolve(self) -> "MetricXConfig":
        if self.qe is None and "-QE-" in self.model_name:
            self.qe = True
        if self.style23 is None:
            if "metricx-23" in self.model_name:
                self.style23 = True
            elif "metricx-24" in self.model_name:
                self.style23 = False
            else:
                self.style23 = False
        if self.tokenizer_name is None:
            self.tokenizer_name = self.model_name
        return self

    @property
    def torch_dtype(self):
        import torch

        return torch.bfloat16 if self.model_name.endswith("-bfloat16") else torch.float32


class MetricXScorer:
    """Loads the MetricX model once; expose ``score(translations, sources, references)``."""

    def __init__(self, config: MetricXConfig | None = None) -> None:
        import torch
        from transformers.models.mt5 import MT5ForConditionalGeneration
        from transformers.models.t5 import T5TokenizerFast

        self.config = (config or MetricXConfig()).resolve()
        self.device = torch.device(self.config.device)
        self.tokenizer = T5TokenizerFast.from_pretrained(
            self.config.tokenizer_name or self.config.model_name
        )
        self.model = MT5ForConditionalGeneration.from_pretrained(
            self.config.model_name,
            torch_dtype=self.config.torch_dtype,
        ).to(self.device)
        self._torch = torch

    def score(
        self,
        translations: list[str],
        sources: Optional[list[str]] = None,
        references: Optional[list[str]] = None,
        progress_bar: bool = False,
    ) -> list[float]:
        from tqdm.auto import trange

        cfg = self.config
        torch = self._torch
        prompts = _build_prompts(
            translations, sources, references, qe=cfg.qe, style23=bool(cfg.style23)
        )
        results: list[Optional[float]] = [None] * len(prompts)
        batches = _create_token_budget_batches(
            prompts, self.tokenizer, cfg.max_batch_tokens, cfg.max_length
        )
        itr = trange(len(batches), desc="metricx") if progress_bar else range(len(batches))
        model_dtype = next(self.model.parameters()).dtype
        use_autocast = model_dtype in (torch.float16, torch.bfloat16)
        for bi in itr:
            batch = batches[bi]
            indices = [it[0] for it in batch]
            texts = [it[1] for it in batch]
            batch_max = max(it[2] for it in batch)
            enc = self.tokenizer(
                texts,
                padding=True,
                return_tensors="pt",
                truncation=True,
                max_length=batch_max,
            ).to(self.model.device)
            bs = enc.input_ids.shape[0]
            # Match Google's recipe: mask out the final EOS token.
            enc["attention_mask"][torch.arange(bs), enc["attention_mask"].sum(-1) - 1] = 0
            dec = torch.zeros((bs, 1), dtype=torch.long, device=self.model.device)
            with torch.inference_mode():
                if use_autocast:
                    with torch.autocast(device_type="cuda", dtype=model_dtype):
                        out = self.model(**enc, decoder_input_ids=dec)
                else:
                    out = self.model(**enc, decoder_input_ids=dec)
                scores = torch.clamp(out.logits[:, 0, 250089], 0, 25).to(torch.float32)
            for idx, sc in zip(indices, scores.cpu().numpy()):
                results[idx] = float(sc)
        return [r if r is not None else float("nan") for r in results]
