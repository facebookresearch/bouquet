# bouquet-eval

A small, opinionated pipeline for reproducing **[BOUQuET](https://huggingface.co/datasets/facebook/bouquet)** machine-translation benchmark numbers and adding new models to the leaderboard.

It is intentionally minimal:

- One dataset (`facebook/bouquet`, `benchmark_sentence_level`).
- One inference path (single-turn chat) with two backends: **vLLM** (offline, in-process) or any **OpenAI-compatible HTTP** endpoint.
- Three metrics: **ChrF++**, **MetricX-24**, **GlotLID**.
- Single-node only — no clusters, no Slurm, no Ray.

If you need RAG prompts, custom architectures, multi-turn agents, BLEURT/COMET/BLASER/SONAR, or distributed launchers, look elsewhere — this is not the project for that.

---

## Install

```bash
git clone https://github.com/facebookresearch/bouquet-eval
cd bouquet-eval
pip install -e .          # core deps (CPU-friendly, supports OpenAI backend + scoring)
pip install -e .[vllm]    # add vLLM for local inference (requires a GPU)
```

Python ≥ 3.10. A CUDA GPU is required for vLLM inference and for MetricX scoring; ChrF++ and GlotLID run fine on CPU.

---

## Quickstart

### Translate one direction with a local vLLM model

```bash
bouquet-eval translate \
    --backend vllm \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --output-dir runs/llama-3.1-8b/
```

### Translate via an OpenAI-compatible endpoint

```bash
export OPENAI_API_KEY=sk-...
bouquet-eval translate \
    --backend openai \
    --model gpt-4o-mini \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --output-dir runs/gpt-4o-mini/
```

`--base-url` lets you point at any compatible server (a local `vllm serve`, OpenRouter, Together, etc.).

### Score the translations

```bash
bouquet-eval score --output-dir runs/llama-3.1-8b/
```

This writes `runs/llama-3.1-8b/scores.csv` (one row per direction) and `runs/llama-3.1-8b/scored_rows.parquet` (per-sentence detail).

### Run translate + score in one go

```bash
bouquet-eval run \
    --backend openai --model gpt-4o-mini \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --output-dir runs/gpt-4o-mini/
```

### Run all directions

```bash
bouquet-eval run \
    --backend vllm --model meta-llama/Llama-3.1-8B-Instruct \
    --tensor-parallel-size 8 \
    --all \
    --output-dir runs/llama-3.1-8b-full/
```

The dataset has ~1062 directions × 854 sentences. Each direction is written to its own JSONL file. **Re-running with the same `--output-dir` skips already-translated directions** (atomic writes guarantee a partial run never produces a corrupt file), so you can safely interrupt and resume.

---

## CLI reference

```
bouquet-eval translate --output-dir DIR [--all | --src-lang ... | --tgt-lang ... | --directions ...]
                       --backend {vllm,openai} --model NAME [--system-prompt ...] [--limit N] ...
bouquet-eval score     --output-dir DIR [--metrics chrf,metricx,glotlid] [--metricx-model ...]
bouquet-eval run       (translate args) + (score args)
```

Direction selection (any combination):

- `--all`: every direction in the dataset.
- `--src-lang eng_Latn --tgt-lang fra_Latn`: filter by source/target (each repeatable).
- `--directions eng_Latn-fra_Latn,eng_Latn-deu_Latn`: explicit list.

Useful flags:

- `--limit N`: take only the first N sentences per direction (handy for smoke tests).
- `--system-prompt "..."`: prepend a system message; default is empty.
- `--temperature 0 --seed 0`: greedy by default, for reproducibility.
- vLLM: `--tensor-parallel-size`, `--dtype`, `--max-model-len`, `--gpu-memory-utilization`, `--deterministic` (turns off some vLLM optimisations for tighter run-to-run reproducibility, at the cost of throughput).
- OpenAI: `--base-url`, `--api-key-env`, `--concurrency` (parallel HTTP requests).
- MetricX: `--metricx-model`, `--metricx-device`, `--metricx-qe`.

---

## Output layout

```
runs/<your-model>/
├── eng_Latn-fra_Latn.jsonl        # per-direction translations
├── eng_Latn-deu_Latn.jsonl
├── ...
├── scores.csv                      # per-direction mean of each metric
└── scored_rows.parquet             # per-sentence details with all metric columns
```

Each translation JSONL row contains: `src_lang`, `tgt_lang`, `src_text`, `ref_text`, `mt_text`. After `score`, the parquet file additionally contains `chrfpp`, `metricx`, `glotlid_score`, `glotlid_pred`.

---

## Adding a new model to the leaderboard

1. Run `bouquet-eval run --backend vllm --model <repo> --all --output-dir runs/<name>/`.
2. Open a PR against the leaderboard repo with `runs/<name>/scores.csv` and `runs/<name>/manifest.json` attached and the exact CLI command in the description.
3. We will rerun the published baseline on identical hardware to spot-check before merging.

The `manifest.json` written to every output dir records: `bouquet_eval` version, full `argv`, backend / model / translator spec / sampling params / system prompt, the verbatim prompt template, the dataset config, and the number of directions. Resumed runs append a new entry rather than overwrite, so the manifest preserves the full history.

---

## Custom translators (programmatic)

`bouquet-eval` ships with two translator backends but the runner is happy with **any object** that implements:

```python
class Translator(Protocol):
    def translate(self, prompts: list[str]) -> list[str]: ...
```

(`bouquet_eval.Translator` is a runtime-checkable Protocol — no subclassing required.)

### Option A: drive the runner from your own script

```python
from bouquet_eval import run_translation
from bouquet_eval.data import select_directions

class MyTranslator:
    def translate(self, prompts):
        ...  # call your model however you like

run_translation(
    translator=MyTranslator(),
    directions=select_directions(src_filter=["eng_Latn"]),
    output_dir="runs/mine/",
)
```

This gives you the same atomic-write / resume / per-direction JSONL output as the CLI. You can then `bouquet-eval score --output-dir runs/mine/` exactly as you would for a built-in backend.

### Option B: plug your translator into the CLI

```bash
bouquet-eval translate \
    --translator mypackage.translators:MyTranslator \
    --translator-kwargs '{"model_path": "/path", "thinking": true}' \
    --all --output-dir runs/mine/
```

`--translator pkg.module:Name` imports the named callable (class or factory) and calls it with the JSON dict from `--translator-kwargs`. The returned object must have a `.translate(prompts)` method. When `--translator` is given, `--backend` / `--model` are ignored.

### Option C: just bring your translations

Skip translation entirely and feed pre-existing translations to the scorer. Write one file per direction at `runs/mine/<src>-<tgt>.jsonl` with rows of the form

```json
{"src_lang": "eng_Latn", "tgt_lang": "fra_Latn", "src_text": "...", "ref_text": "...", "mt_text": "..."}
```

then run `bouquet-eval score --output-dir runs/mine/`.

> **Reproducibility note.** If you customize the prompt or sampling, your scores are no longer directly comparable to leaderboard entries. Custom translators / prompt fns are responsible for documenting their differences in their `manifest.json` (the CLI records `--translator`, `--translator-kwargs`, `--prompt-fn`, `--prompt-kwargs` automatically).

---

## Custom prompt functions (RAG, few-shot, custom templates)

Anywhere the CLI builds a prompt it calls a single `PromptFn`:

```python
PromptFn = Callable[[str, str, str], str]   # (src_lang, tgt_lang, src_text) -> rendered_user_message
```

The default implementation (`bouquet_eval.prompt.build_prompt`) renders our zero-shot template. Any callable matching the signature can replace it.

### CLI

```bash
bouquet-eval translate \
    --backend vllm --model meta-llama/Llama-3.1-8B-Instruct \
    --prompt-fn mypackage.prompts:make_rag_prompt \
    --prompt-kwargs '{"index_path": "/data/my-index", "k": 4}' \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --output-dir runs/mine/
```

`--prompt-fn pkg.module:Name` resolves the named attribute. If `--prompt-kwargs` is given (a JSON object), the attribute is treated as a **factory** and called with those kwargs; the factory must return the actual `PromptFn`. If `--prompt-kwargs` is omitted, the attribute is used directly — convenient for stateless prompt functions.

### Stateful example (RAG)

```python
# mypackage/prompts.py
from bouquet_eval import PromptFn

def make_rag_prompt(index_path: str, k: int = 4) -> PromptFn:
    index = load_index(index_path)             # heavy, runs once at startup
    def prompt_fn(src_lang, tgt_lang, src_text):
        examples = index.retrieve(src_text, k=k)
        return render_with_examples(src_lang, tgt_lang, src_text, examples)
    return prompt_fn
```

### Stateless example

```python
# mypackage/prompts.py
def few_shot_prompt(src_lang: str, tgt_lang: str, src_text: str) -> str:
    return f"""Examples:
EN: Hello -> FR: Bonjour
EN: Goodbye -> FR: Au revoir

{src_lang} -> {tgt_lang}:
{src_text}"""
```

```bash
bouquet-eval translate ... --prompt-fn mypackage.prompts:few_shot_prompt ...
```

### Programmatic

```python
from bouquet_eval import run_translation

run_translation(
    translator=MyTranslator(),
    directions=[("eng_Latn", "fra_Latn")],
    output_dir="runs/mine/",
    prompt_fn=make_rag_prompt("/data/my-index"),
)
```

> The default `LANG_NAMES` table in `bouquet_eval/prompt.py` is intentionally minimal and is **only** consulted by the default `build_prompt`. A custom prompt fn is responsible for whatever language-name lookup it needs.

---

## Metrics

- **ChrF++** (sacrebleu, `word_order=2`): per-sentence character n-gram F-score. Range `[0, 100]`.
- **MetricX-24-hybrid-xl** (default `google/metricx-24-hybrid-large-v2p6`): a learned regression metric. Lower is better; range `[0, 25]`. By default uses both source and reference; pass `--metricx-qe` for reference-free.
- **GlotLID** (`cis-lmu/glotlid`): probability that the FastText LID model assigns the *expected* target language to the hypothesis. A small remap table aligns BOUQuET codes (e.g. `cmn_Hans`) to GlotLID's label space (e.g. `cmn_Hani`).

---

## Project layout

```
bouquet_eval/
├── cli.py            # argparse entry point: translate / score / run
├── data.py           # HF dataset loader + direction enumeration
├── prompt.py         # zero-shot translation template + lang-name table
├── translate.py      # VllmChatTranslator + OpenAIChatTranslator
├── io.py             # atomic per-direction writes + resume
└── metrics/
    ├── chrf.py
    ├── metricx.py
    └── glotlid.py
tests/
```

Total ~1.1K lines of Python. Heavy imports (vllm, torch, transformers) are lazy so `bouquet-eval --help` works on a CPU-only login node.

---

## License

MIT. See [`LICENSE`](LICENSE).

The `MetricXScorer` implementation is adapted from
[`google-research/metricx`](https://github.com/google-research/metricx) (Apache-2.0).
The GlotLID model is from
[`cis-lmu/glotlid`](https://huggingface.co/cis-lmu/glotlid) (Apache-2.0).
The BOUQuET dataset is described at
[facebook/bouquet](https://huggingface.co/datasets/facebook/bouquet).
