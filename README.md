# bouquet-eval

A small pipeline for reproducing **[BOUQuET](https://huggingface.co/datasets/facebook/bouquet)** machine-translation benchmark numbers and adding new models to the [leaderboard](https://huggingface.co/spaces/facebook/bouquet).

It is intentionally minimal:

- One dataset (`facebook/bouquet`), with sentence-level translation by default and optional paragraph-level translation.
- One inference path (single-turn chat) with two backends: **vLLM** (offline, in-process) or any **OpenAI-compatible HTTP** endpoint.
- Three metrics: **ChrF++**, **MetricX-24**, **GlotLID**.
- No orchestration: the CLI never spawns processes itself. Multi-GPU / multi-node parallelism is user-driven via `--shard I/N` plus a shell loop (or Slurm `srun`, k8s indexed jobs, etc.) — see *Run all directions on an 8-GPU node* below.

The pipeline is intended to be hackable to allow evaluating custom translation systems or prompt functions (see the *Custom translators* section).

---

## Install

Requires Python ≥ 3.10.

**With pip:**

```bash
git clone https://github.com/facebookresearch/bouquet-eval
cd bouquet-eval

python3 -m venv .venv
source .venv/bin/activate

python3 -m ensurepip --upgrade
python3 -m pip install -e .          # core deps (CPU-friendly, supports OpenAI backend + scoring)
python3 -m pip install -e .[vllm]    # add vLLM for local inference (requires a GPU)
```

**With [uv](https://docs.astral.sh/uv/) (faster, recommended):**

```bash
git clone https://github.com/facebookresearch/bouquet-eval
cd bouquet-eval

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

make install          # core + dev deps (CPU-friendly, supports OpenAI backend + scoring)
make install-all      # add vLLM for local inference (requires a GPU)
```

A CUDA GPU is required for vLLM inference and for MetricX scoring; ChrF++ and GlotLID run fine on CPU.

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

For request-level progress, use `OpenAIChatTranslator(show_progress=True)`
programmatically, or load it through the custom-translator CLI:

```bash
bouquet-eval translate \
    --translator bouquet_eval.translate:OpenAIChatTranslator \
    --translator-kwargs '{"model":"YOUR_MODEL","concurrency":16,"show_progress":true}' \
    --dataset-config benchmark_sentence_level_micro --all \
    --output-dir /tmp/bouquet-openai-micro/
```

The `requests` bar advances once per completed request, not per retry or token.
It is disabled by default. With a custom translator, pass endpoint and sampling
settings inside `--translator-kwargs`; built-in backend flags are not forwarded.

To use the `/v1/responses` endpoint instead of `/v1/chat/completions`, add
`"api":"responses"` to `--translator-kwargs`. The system prompt goes in as
`instructions`, and `seed` is not sent because the Responses API doesn't accept it.

Before submitting a batch at full concurrency, the translator sends its first
prompts one at a time until one returns a non-empty translation. If the first
`max_initial_failures` (default 3) all fail, it raises instead of sending the
whole batch to a misconfigured model or endpoint. Set
`"max_initial_failures":null` to disable this check.

### Translate whole paragraphs

Add `--level=paragraph` to `translate` or `run` to use the
`benchmark_paragraph_level` config. The default is `--level=sentence`
(`benchmark_sentence_level`). Each paragraph is translated and scored as one
unit, with its original line breaks preserved in the source and reference.
`--limit N` selects N units at the chosen level.

```bash
bouquet-eval run \
    --backend openai --model gpt-4o-mini \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --level=paragraph \
    --output-dir /tmp/bouquet-gpt-4o-mini-paragraph/
```

Use a **separate output directory for each level**: resume checks direction
files, not the dataset configuration, and would reuse existing sentence outputs.
Paragraphs may need larger `--max-tokens` and, for vLLM, `--max-model-len` values.
Scoring reads the saved texts, so `score` and `aggregate` need no level flag.

### Run the micro or mini benchmark

Select `benchmark_sentence_level_micro` (one pair per direction) or
`benchmark_sentence_level_mini` (ten pairs per direction) with `--dataset-config`:

```bash
bouquet-eval run \
    --dataset-config benchmark_sentence_level_micro \
    --backend openai --model YOUR_MODEL --all \
    --output-dir /tmp/bouquet-YOUR_MODEL-micro/
```

Micro/mini automatically pool all unfinished selected directions into one
translator call. Each prompt is still an independent translation request; the
backend controls inference batch sizes and HTTP concurrency. Scoring already
batches rows across directions. Filters, `--limit` (per direction), and `--shard`
still work; each shard pools only its own directions. Use `--dataset-split dev`
to select the development split instead of the default `test`.

Full benchmarks retain direction-wise translation by default. Override with
`--batch-directions` or `--no-batch-directions` on `translate` or `run`.
`--dataset-config` also accepts the full sentence/paragraph benchmark names; an
explicit `--level` must agree with the config. Programmatic callers can pass
`batch_directions=True` to `run_translation`.

Use a **separate output directory per model, config, split, and limit**. Explicit
config runs verify dataset identity before resuming and do not adopt unlabelled
existing outputs. Atomic per-direction files and the scoring workflow are
unchanged. A pooled translation call writes its direction files only after the
entire call succeeds, so an interrupted call must be retried. Mixing directions
can change exact generations despite an identical seed. NLLB still groups its
requests internally by language pair; pooled calls do not change that backend
constraint. Micro is useful for pipeline smoke tests, not reliable per-language
quality comparisons.

### Score the translations

```bash
bouquet-eval score --output-dir runs/llama-3.1-8b/
```

This writes per-direction mean scores and full per-unit scored rows in your output directory.

#### Optional GEMBA-ESA judge

Add GEMBA-ESA to an existing run without recomputing its other metrics:

```bash
bouquet-eval score --output-dir runs/llama-3.1-8b/ \
    --metrics gemba-esa --gemba-esa-base-url http://localhost:8000/v1 \
    --gemba-esa-model google/gemma-4-31B-it
```

The URL must serve OpenAI-compatible Chat Completions. The API key comes from
`OPENAI_API_KEY` (override the variable name with `--gemba-esa-api-key-env`);
if unset, the client sends `EMPTY` for local servers without authentication.
The judge makes two requests per row: it annotates major/minor errors, then
uses those annotations to assign a 0–100 score (higher is better). Parquets
retain both raw responses, parsed annotations, and the diagnostic conversion
score. Both scores appear in `scores.csv`; missing judge scores are excluded
from the mean, not treated as zero.

GEMBA-ESA includes available references by default. Rows without a usable
reference are scored reference-free. Pass `--no-gemba-esa-use-ref` to omit
references for every row. Requests are greedy by default (8192 tokens for
annotations, 64 for scoring). On a vLLM-compatible endpoint that needs
explicit thinking control, pass `--gemba-esa-vllm-chat-template` to disable
thinking in both stages, or `--gemba-esa-thinking` to enable it only for
annotations. Use `--gemba-esa-max-tokens` to adjust the annotation budget
and `--gemba-esa-concurrency` to limit simultaneous requests per worker.

The same options work with `run` and can be combined with other `--metrics`.
Completed directions resume by the presence of score columns; use a separate
output directory (with the same input JSONLs) for a different judge setup.

### Run translate + score in one go

```bash
bouquet-eval run \
    --backend openai --model gpt-4o-mini \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --output-dir runs/gpt-4o-mini/
```

### Run all directions on an 8-GPU node

`bouquet-eval` itself doesn't fork or pin GPUs — that's better handled by the shell, so the same recipe works on one node or many. The trick is `--shard I/N`: each process runs only directions `[I::N]`, and atomic per-direction outputs guarantee that concurrent processes never collide. For a model that fits on one GPU (≲ 30B at bf16), launch one process per GPU and aggregate at the end:

```bash
OUT=runs/llama-3.1-8b-full
mkdir -p $OUT
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i bouquet-eval run \
    --backend vllm --model meta-llama/Llama-3.1-8B-Instruct \
    --all --shard $i/8 \
    --output-dir $OUT \
    > $OUT/shard_$i.log 2>&1 &
done
wait
bouquet-eval aggregate --output-dir $OUT
```

The same pattern works on Slurm (`srun --ntasks-per-node=8` + `--shard $SLURM_PROCID/$SLURM_NTASKS`) and across multiple nodes (have each node take a disjoint range of shard ranks; aggregate after `srun` finishes). Each shard process does both translation and scoring for its 1/N of the directions — MetricX loads once per shard and amortizes across all of that shard's rows.

#### Choosing TP vs sharding

Each shard process loads one full copy of the translation model. Pick by what fits on a single GPU at your inference dtype:

| Model size (bf16) | Recommended config (8-GPU node) |
|---|---|
| ≤ ~30B | 8 shards, `--tensor-parallel-size 1` |
| ~30–70B | 4 shards, `--tensor-parallel-size 2` |
| 70B+ or very long context | 2 shards, `--tensor-parallel-size 4` |
| >150B / 405B | 1 shard, `--tensor-parallel-size 8` |

Translation, scoring, and aggregate are all independently resumable at the direction level: if a shard dies midway you re-run it (or even change `N`) and only the missing directions get reprocessed. The dataset has ~1062 directions × 854 sentences; each direction is written as its own JSONL (translation) and as its own `<src>-<tgt>.scored.parquet` (scoring).

## CLI reference

```
bouquet-eval translate --output-dir DIR
                       [--all | --src-lang ... | --tgt-lang ... | --directions ...] [--shard I/N]
                       --backend {vllm,openai} --model NAME [--system-prompt ...] [--limit N]
                       [--level {sentence,paragraph}] [--tensor-parallel-size N] ...
bouquet-eval score     --output-dir DIR [--shard I/N]
                       [--all | --src-lang ... | --tgt-lang ... | --directions ...]
                       [--metrics chrf,metricx,glotlid] [--metricx-model ...]
bouquet-eval aggregate --output-dir DIR
bouquet-eval run       (translate args) + (score args) [--shard I/N]
bouquet-eval meta-score    --output-dir DIR [--metric chrfpp] [--with-ref-only]
                           [--all | --src-lang ... | --tgt-lang ... | --directions ...] [--shard I/N]
bouquet-eval metaevaluate  --output-dir DIR [--metric chrfpp]
bouquet-eval meta-run      (meta-score args; metaevaluates when unsharded)
bouquet-eval meta-reproduce [--output-dir meta_runs/omt-paper] [--tolerance 0.005]
```

Direction selection (any combination):

- `--all`: every direction in the dataset.
- `--src-lang eng_Latn --tgt-lang fra_Latn`: filter by source/target (each repeatable).
- `--directions eng_Latn-fra_Latn,eng_Latn-deu_Latn`: explicit list.

Useful flags:

- `--level {sentence,paragraph}`: choose the translation unit on `translate` or `run` (default: sentence).
- `--limit N`: take only the first N translation units per direction (handy for smoke tests).
- `--system-prompt "..."`: prepend a system message; default is empty.
- `--temperature 0 --seed 0`: greedy by default, for reproducibility.
- Sharding: `--shard I/N` makes a single process handle only directions `[I::N]`. Multi-GPU / multi-node parallelism is done by spawning N shard processes from the shell (see *Run all directions on an 8-GPU node* above) and calling `bouquet-eval aggregate` once they all finish.
- vLLM: `--tensor-parallel-size`, `--dtype`, `--max-model-len`, `--gpu-memory-utilization`, `--deterministic` (turns off some vLLM optimisations for tighter run-to-run reproducibility, at the cost of throughput).
- OpenAI: `--base-url`, `--api-key-env`, `--concurrency` (parallel HTTP requests).
- MetricX: `--metricx-model`, `--metricx-device`, `--metricx-qe`.

---

## Output layout

```
runs/<your-model>/
├── eng_Latn-fra_Latn.jsonl                 # translation, one row per sentence
├── eng_Latn-fra_Latn.scored.parquet        # scoring,    one row per sentence
├── eng_Latn-deu_Latn.jsonl
├── eng_Latn-deu_Latn.scored.parquet
├── ...
├── scores.csv                              # produced by `aggregate`: per-direction means
└── scored_rows.parquet                     # produced by `aggregate`: concatenated per-row
```

`scores.csv` has one row per direction: `src_lang`, `tgt_lang`, `n` (the number of
aggregated rows), and the mean of each metric. Check `n` to tell full-dataset runs
from downsampled or `--limit` runs.

Each translation JSONL row contains: `src_lang`, `tgt_lang`, `src_text`, `ref_text`, `mt_text`, plus `uniq_id` when the dataset provides a non-null ID. IDs are preserved in per-direction and aggregated scored outputs. Older translations without `uniq_id` remain valid for scoring, aggregation, and resume.

Each per-direction scored Parquet produced by `score` carries those columns plus the metric outputs. For example, ChrF++ adds `chrfpp`, and GEMBA-ESA adds `score_gemba_esa`, `score_gemba_esa_conversion`, and its annotations. `aggregate` concatenates all scored rows and emits per-direction means. The `score` command auto-runs `aggregate` for you when `--shard` is absent.

---

## Adding a new model to the leaderboard

1. Generate translations + scores. For a single GPU this is one command:
   ```bash
   bouquet-eval run --backend vllm --model <repo> --all --output-dir runs/<name>/
   ```
   For an 8-GPU node, use the shell-loop + shard pattern from *Run all directions on an 8-GPU node* above (one process per GPU, then `bouquet-eval aggregate --output-dir runs/<name>/`).
2. Open a PR against the [leaderboard repo](https://huggingface.co/spaces/facebook/bouquet) with `runs/<name>/scores.csv` and `runs/<name>/manifest.json` attached and the exact CLI commands in the description.
3. We might decide to rerun the published baseline on identical hardware to spot-check before merging.

The `manifest.json` written to every output dir records: `bouquet_eval` version, full `argv`, backend / model / translator spec / sampling params / system prompt, the verbatim prompt template, the dataset config, and the number of directions. Resumed runs (and individual shards) append a new entry rather than overwrite, so the manifest preserves the full history of what produced the outputs.

---


## Other datasets: local Parquet and the adapter interface

The default remains `facebook/bouquet`. For a local parallel dataset, use:

```bash
bouquet-eval translate \
    --dataset parquet \
    --dataset-path /checkpoint/omnilingual/omt/shared/data/benchmarks/flores_pooled/v=20260527 \
    --dataset-name flores_pooled_v20260527 \
    --dataset-split devtest --bidirectional \
    --languages-file scripts/flores_full/languages_64.txt \
    --backend vllm --model YOUR_MODEL --all \
    --output-dir /checkpoint/omnilingual/shared/omt/benchmark/flores-full/runs/YOUR_MODEL/devtest/
```

Required Parquet columns are `src_lang`, `tgt_lang`, `src_text`, `tgt_text`.
A directory containing `split=dev`, `split=devtest`, etc. is supported without
physical split columns; flat files must carry `split`. Only sentence-level
translation is supported by this adapter. `--bidirectional` swaps each row's
texts and language codes; don't use it when both directions are already explicit.
`--languages-file` contains one exact variety code per line (comments allowed).
Languages missing from the selected split are rejected rather than silently skipped.

Use **a separate output directory per model, dataset version, and split**.
Local-dataset resume verifies the saved source/reference/IDs and dataset identity
before skipping a direction. A mismatched split or limit fails without overwriting
outputs. Adding languages to the allow-list writes new directions alongside old ones.
IDs become `split:id`, and dataset/split/domain provenance survives scoring.
Concurrent shard workers append the run manifest under a file lock.

For named prompts, supply `--prompt-fn bouquet_eval.prompt:make_named_prompt`
and `--prompt-kwargs '{"names_file":"/path/to/language_names.json"}'`; this uses
the same BOUQuET template with a complete, explicit variety-name lookup.
Scoring and aggregation consume the saved translations as before, independently
of the dataset loader. Language-ID labels need a separately documented mapping
when the evaluation distinguishes dialects/regions that the LID model does not.

Programmatic callers can implement `DatasetAdapter` (`list_directions`,
`load_direction`, `metadata`) and pass `dataset=adapter` to `run_translation`.
`BouquetDataset` and `ParquetDataset` are exported from `bouquet_eval`.
The runner still accepts its original arguments unchanged.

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

### Option D: built-in adapters for HF encoder-decoder MT models

For convenience, `bouquet_eval.translators.hf_seq2seq` ships three opt-in
adapters that wrap Hugging Face `transformers` seq2seq models behind the
`Translator` Protocol. They are not registered as `--backend` values - load
them via `--translator` like any other custom translator:

```bash
# NLLB-200 (sets tokenizer.src_lang + forced_bos_token_id)
bouquet-eval run \
    --translator bouquet_eval.translators.hf_seq2seq:NLLBTranslator \
    --translator-kwargs '{"model":"facebook/nllb-200-3.3B","num_beams":5}' \
    --prompt-fn bouquet_eval.translators.hf_seq2seq:nllb_prompt \
    --all --output-dir runs/nllb-200-3.3B/

# MADLAD-400 (prepends "<2xx>" target-language token)
bouquet-eval run \
    --translator bouquet_eval.translators.hf_seq2seq:MadladTranslator \
    --translator-kwargs '{"model":"google/madlad400-10b-mt"}' \
    --prompt-fn bouquet_eval.translators.hf_seq2seq:madlad_prompt \
    --all --output-dir runs/madlad400-10b-mt/

# Aya-101 (instruction-tuned mT5-XXL; uses the default prompt fn)
bouquet-eval run \
    --translator bouquet_eval.translators.hf_seq2seq:AyaTranslator \
    --translator-kwargs '{"model":"CohereForAI/aya-101"}' \
    --all --output-dir runs/aya-101/
```

See the module docstring for details.

### Option E: TranslateGemma with a permissive text template

TranslateGemma's native template expects structured translation messages and a
fixed language-code lookup. This opt-in adapter renders the translation
instruction itself and passes a plain Gemma turn template to vLLM. It does not
change the built-in backends or require OMT.

```bash
bouquet-eval translate \
    --translator bouquet_eval.translators.translategemma:TranslateGemmaTranslator \
    --translator-kwargs '{"model":"google/translategemma-4b-it","max_model_len":2048,"max_tokens":512,"temperature":0,"seed":0}' \
    --prompt-fn bouquet_eval.translators.translategemma:translategemma_prompt \
    --all --output-dir /tmp/bouquet-translategemma-4b/
bouquet-eval score --output-dir /tmp/bouquet-translategemma-4b/
```

Use the 12B or 27B checkpoint by changing `model`. Pass vLLM settings such as
`tensor_parallel_size` inside `--translator-kwargs`; custom translators do not
receive the built-in backend flags. System prompts and reasoning parsers are
not supported by this adapter. The checkpoint's native generation configuration
supplies EOS/end-of-turn stopping.

A small exact-code alias table reproduces native language names/codes for verified
cases. Other languages retain their original BOUQuET names and codes, including
script and dialect distinctions, without substitution by a supported relative.
This bypasses template-level rejection, **not model-generated refusals**; those
remain in the outputs and scores. The alias table is not an official support list.
Use a fresh output directory for each prompt/model configuration and report this
custom prompting policy when comparing scores.

CPU tests require no model download. To additionally check token-for-token parity
with the native template, set `TRANSLATEGEMMA_TOKENIZER` to a locally cached
TranslateGemma tokenizer snapshot and run `pytest -m slow -k cached_native_token_parity`.

### Option F: native Llama API

This self-contained adapter uses the public `llama-api-client` SDK. Install
its optional dependencies with `uv sync --extra llama --extra dev` or:

```bash
python3 -m pip install 'bouquet-eval[llama]'
export LLAMA_API_KEY=...
bouquet-eval translate \
    --translator bouquet_eval.translators.llama_api:LlamaApiTranslator \
    --translator-kwargs '{"model":"Llama-3.3-70B-Instruct","max_tokens":4096,"concurrency":10}' \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --output-dir /tmp/bouquet-llama-api/
```

For a single-sentence model/parameter smoke test, use the module CLI instead
of the dataset pipeline:

```bash
python3 -m bouquet_eval.translators.llama_api \
    --model Llama-3.3-70B-Instruct \
    --text "Hello, how are you?" \
    --src-lang eng_Latn --tgt-lang fra_Latn \
    --temperature 0 --top-p none --top-k none --max-tokens 512
```

Only `--model` is required. The default sentence is "Hello, how are you?",
translated from English to French. Sampling flags accept `none` or `null` to
omit parameters. `--system-prompt`, `--timeout`, and `--max-retries` are also
supported; smoke tests default to one attempt and a 60-second timeout.
The command prints only the translation to stdout, reports errors to stderr,
and exits nonzero on errors or empty responses. It does not load a dataset,
score outputs, or write evaluation files.

The default BOUQuET translation prompt is used unchanged. Supply a custom
`--prompt-fn` as usual. All adapter settings, including `system_prompt`, belong
in `--translator-kwargs`; built-in flags such as `--temperature`, `--max-tokens`,
`--system-prompt`, and `--concurrency` are not forwarded to custom translators.

Defaults are `temperature=0`, `top_p=null`, `top_k=0`, `max_tokens=4096`,
`concurrency=10`, `max_retries=10`, and `timeout=3600` seconds. The engine progress
bar is disabled by default; set `show_progress=true` to enable it. The adapter's
`max_tokens` becomes the native API's `max_completion_tokens`. Set sampling
values to JSON `null` to omit unsupported parameters, for example
`"top_p":null,"top_k":null` for a model that only accepts `temperature`.
`top_p` is omitted by default so models that reject `temperature` together with
`top_p` can accept the request. Set either parameter to `null` to omit it;
explicit numeric values are sent unchanged. No API seed is sent.

Each batch starts with a sequential check of real inputs before using full
concurrency. The first nonempty successful response starts the remaining
requests; already attempted inputs are not repeated. If all first
`min(max_initial_failures, batch_size)` inputs fail after their retries, the
engine raises with the first error and does not submit the rest of the batch.
Empty or whitespace-only responses also count as startup failures.

`max_initial_failures` defaults to `3`. Change it inside `--translator-kwargs`,
or set it to JSON `null` to disable the check and retain the old empty-string
fallback for entirely failed batches. The smoke CLI accepts the same setting
as `--max-initial-failures`, including `none`/`null` to disable it. Checks apply
per batch; isolated failures after startup succeeds still become empty strings.

The runner writes direction files only after a translator call returns, so an
aborted batch creates no new translation files. A manifest may already exist,
and previously completed directions are left untouched. Existing runs with
empty translations are still considered completed by resume; retry them in a
fresh output directory. No existing run is automatically repaired or removed.

The local `LlamaApiConfig` and `LlamaApiEngine` handle authentication, retries,
response extraction, and ordered results without internal packages. The API key
is read from `LLAMA_API_KEY`, falling back to the `.llama_api_key` file in your
home directory. Empty keys are rejected. The engine also supports async callers
via `run_async(conversations)` and synchronous calls inside notebooks.

`max_retries` is the total attempt budget (including the first request); SDK
retries are disabled to avoid multiplying it. `timeout` covers generation and
retry backoff after acquiring a concurrency slot, not time queued for a slot.
**After startup succeeds, requests that still fail become empty translations
with a warning**; these remain in the saved outputs and are scored. Responses
are stripped only at their outer whitespace. Missing API keys and engine-level errors still
propagate. Use a fresh output directory per model/configuration.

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

> The default `LANG_NAMES` table in `src/bouquet_eval/prompt.py` is intentionally minimal and is **only** consulted by the default `build_prompt`. A custom prompt fn is responsible for whatever language-name lookup it needs.

---

## Meta-evaluation (judging the metrics)

The mirror image of the translation pipeline, but for **evaluation** metrics:
met-bouquet (`facebook/bouquet`, `met_bouquet_xstsrp`) ships human XSTS+R+P
judgments for machine translations, so we can score automatic metrics by how
well they track humans.

- `meta-score` computes one metric over met-bouquet rows and writes **one
  `<src>-<tgt>.<metric>.parquet` per direction** — each metric gets its own
  files, so new metrics are added (and resumed) independently.
- `metaevaluate` correlates each direction's metric scores with the human
  consensus (Spearman) and writes `metaeval.csv` (one row per direction),
  printing the overall mean and the per-resource-group means.
- `meta-run` composes both (metaevaluation is skipped under `--shard`, like
  `aggregate`); sharding works the same shell-loop way for GPU metrics.
- Use a fresh `--output-dir` per configuration: `metaevaluate` reads every
  `*.<metric>.parquet` in the directory, and resume does not distinguish files
  scored with `--limit` or `--no-with-ref-only` from full runs.

Reproduce the OMT paper Tables 8.5/8.6 for ChrF++:

```bash
bouquet-eval meta-reproduce --output-dir meta_runs/omt-paper
```

This scores all 144 reference-backed test directions and checks the numbers
within `--tolerance` (default 0.005). met-bouquet on the Hub has no revisions
and was partly re-annotated after the paper's freeze, so the expected numbers
are those of the current dataset: mean 0.4165 (paper 0.414); groups
high-high / low-high / high-low / low-low 0.418 / 0.430 / 0.424 / 0.397
(paper low-low 0.389; the other groups match).

Available metrics: `chrfpp`, and MetricX-24
(`google/metricx-24-hybrid-xl-v2p6-bfloat16`, needs a GPU) in three input
configurations, as in the OMT technical report:
`metricx_src` (source only, QE), `metricx_ref` (reference only) and
`metricx_both` (source + reference). MetricX is lower-is-better, so
`metaevaluate` negates it before correlating; higher is better for every
reported Spearman.

Evaluating a **new metric** is one registry entry in
`src/bouquet_eval/metaeval/metrics.py` (columns, scoring function, and whether
it needs references), then:

```bash
bouquet-eval meta-run --metric mymetric --all --output-dir meta_runs/mymetric/
```

Or plug it in **without touching the codebase**, like `--translator` for MT:
pass `--metric package.module:factory` (plus optional `--metric-kwargs` JSON),
where `factory(**kwargs)` returns a single-column `MetricSpec`. The files are
named after that column, and a `<column>.metric.json` card records the plug-in
and its kwargs, so `metaevaluate --metric <column>` works without importing it.
Keep factories cheap and load models lazily.

`bouquet_eval.metaeval.plugins.xcomet` is such a plug-in, set up like the OMT
report (`Unbabel/XCOMET-XL`, fp16, batch size 64), with `mode` `src`, `ref` or
`both`. `unbabel-comet` conflicts with the `vllm` extra, so give it its own env:

```bash
UV_PROJECT_ENVIRONMENT=.venv-xcomet uv sync --extra xcomet
.venv-xcomet/bin/bouquet-eval meta-run --all --output-dir meta_runs/xcomet_both/ \
    --metric bouquet_eval.metaeval.plugins.xcomet:make_xcomet --metric-kwargs '{"mode": "both"}'
```

---

## Metrics

- **ChrF++** (sacrebleu, `word_order=2`): per-sentence character n-gram F-score. Range `[0, 100]`.
- **MetricX-24-hybrid-xl** (default `google/metricx-24-hybrid-xl-v2p6`): a learned regression metric. Lower is better; range `[0, 25]`. By default uses both source and reference; pass `--metricx-qe` for reference-free.
- **GlotLID** (`cis-lmu/glotlid`): probability that the FastText LID model assigns the *expected* target language to the hypothesis. A small remap table aligns BOUQuET codes (e.g. `cmn_Hans`) to GlotLID's label space (e.g. `cmn_Hani`).
- **GlotLID × MetricX** (`glotlid_x_metricx`): a composite that `aggregate` computes from the two metrics as `glotlid_score * (1 - sqrt(metricx / 25))`. The rescaling maps a perfect MetricX of 0 to 1 and the worst of 25 to 0 (while compressing the high-error tail), so the product lives in `[0, 1]` and rewards both correct target-language ID and high translation quality. Only emitted when both `glotlid_score` and `metricx` are present.

If MetricX or XCOMET fails with `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`, the pip-installed
cuDNN is loading a sub-library from a different system-wide cuDNN. Setting
PyTorch's `TORCH_CUDNN_SDPA_DEPRIORITIZED=1` makes attention prefer its non-cuDNN
kernels and avoids the mismatch:

```bash
TORCH_CUDNN_SDPA_DEPRIORITIZED=1 bouquet-eval meta-run --metric metricx_both --all --output-dir meta_runs/metricx_both/
```

---

## Project layout

```
src/bouquet_eval/
├── cli.py            # argparse entry point: translate / score / run + meta-*
├── data.py           # HF dataset loader + direction enumeration
├── prompt.py         # zero-shot translation template + lang-name table
├── translate.py      # VllmChatTranslator + OpenAIChatTranslator
├── runner.py         # translate / score / aggregate orchestration
├── io.py             # atomic per-direction writes + resume
├── utils.py          # shared helpers (token-budget batching)
├── metrics/
│   ├── chrf.py
│   ├── metricx.py
│   └── glotlid.py
├── metaeval/
│   ├── data.py            # met-bouquet loader + direction enumeration
│   ├── metrics.py         # metric registry (one entry per metric)
│   ├── scoring.py         # per-(direction, metric) parquet scoring
│   ├── evaluate.py        # per-direction Spearman + resource groups
│   ├── resource_levels.py # language resource mapping (reference data)
│   └── plugins/
│       └── xcomet.py      # opt-in XCOMET plug-in (example of --metric pkg:factory)
└── translators/
    └── hf_seq2seq.py # opt-in HF seq2seq adapters (NLLB / MADLAD / Aya)
tests/
```

Heavy imports (vllm, torch, transformers) are lazy so `bouquet-eval --help` works on a CPU-only login node.

---

## License

MIT. See [`LICENSE`](LICENSE).

The `MetricXScorer` implementation is informed by
[`google-research/metricx`](https://github.com/google-research/metricx) (Apache-2.0).
The GlotLID model is from
[`cis-lmu/glotlid`](https://huggingface.co/cis-lmu/glotlid) (Apache-2.0).
The BOUQuET dataset is described at
[facebook/bouquet](https://huggingface.co/datasets/facebook/bouquet).
