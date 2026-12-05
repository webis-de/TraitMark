# Post-hoc Watermarking

Embed a statistical watermark into existing text and detect it later, without needing the original.

The tool paraphrases each sentence several times and picks the paraphrases whose sentence embeddings align with secret,
seeded key vectors. A detector that knows the seed tests whether a text shows this alignment more strongly than chance
would allow.

## Installation

Install [uv](https://docs.astral.sh/uv/) and run all commands from the repository root. `uv run` installs the project on
first use.

The default models are served by OpenAI. Set your API key:

```sh
export OPENAI_API_KEY='your-api-key'
```

## Quick start

```sh
uv run posthoc-watermarking embed input.txt watermarked.txt
uv run posthoc-watermarking detect watermarked.txt
```

`embed` writes the watermarked text and reports how detectable it is. `detect` prints a z-score, a p-value, and whether
the watermark was detected at the chosen significance level (`--alpha`, default 0.01).

Detection must use the same settings as embedding. In particular, `--seed`, `--scoring`, `--seeding`,
`--embedding-model`, `--dimensions` and `--language` must match.

Sentence embeddings are cached in `embedding-cache.sqlite` in the current working directory. Reusing the cache reduces
embedding requests and their cost, and preserves the same vectors across runs for reproducibility. Cache entries are
specific to the endpoint, model, dimensions, and input text. Use `--no-cache` to disable the cache.

Run `uv run posthoc-watermarking --help` for a list of commands and `<command> --help` for all their options.

## Choosing a method

Two options decide how the watermark works. The defaults suit most uses.

- `--scoring` decides what is scored:
    - `contrastive` (default) scores pairs of adjacent sentences.
    - `ordinary` scores single sentences.
    - `semstamp` and `semfield` are post-hoc adaptations of [SemStamp](https://arxiv.org/abs/2310.03991) and
      [SemField](https://arxiv.org/abs/2610.11848), included for comparison.
- `--seeding` decides how key vectors are assigned to sentences:
    - `fourier` (default) derives each key from the previous sentence's embedding, so the watermark can
      resynchronize after local edits.
    - `lsh` does the same with a hash of that embedding.
    - `positional` uses one fixed key per sentence position. It breaks when sentences are inserted or deleted,
      unless you detect with `--align`.

By default, embedding pushes the scores in whichever direction is easier for the document, and detection tests both
directions. Pass `--one-sided` to both `embed` and `detect` to always use the positive direction.

## Python API

The watermarking functionality is also exposed as a Python API:

```python
import posthoc_watermarking

api = posthoc_watermarking.ApiConfig(api_key='sk-...')
result = posthoc_watermarking.embed('First sentence. Second sentence. Third sentence. Fourth sentence.', api=api)
print(result.text)  # The watermarked text

detection = posthoc_watermarking.detect(result.text, api=api)
print(detection['rejected'], detection['p_value'])
```

`ApiConfig` uses the OpenAI API by default. Set `endpoint='...'` for a custom OpenAI-compatible API endpoint. Settings
shared by embedding and detection go into a `WatermarkConfig`. Pass the same one to both. Give the key directly with
`api_key` or in a file with `api_key_file`. Without either, `OPENAI_API_KEY` is used. Keys given directly are never
printed or saved:

```python
config = posthoc_watermarking.WatermarkConfig(scoring='contrastive', seeding='fourier', seed=1234)
api = posthoc_watermarking.ApiConfig(endpoint='http://localhost:8000/v1', api_key_file='openai.key')

result = posthoc_watermarking.embed(text, config, api=api, paraphrase_model='Qwen/Qwen3-8B', thinking_effort='none')
detection = posthoc_watermarking.detect(result.text, config, api=api)
```

**NOTE:** The default watermark key seed is `42`, which should definitely be changed with a custom `WatermarkConfig`.

The API calls map to the CLI endpoints as follows:

| Function                                   | Command                   | Returns                                    |
|--------------------------------------------|---------------------------|--------------------------------------------|
| `embed(text, config)`                      | `embed`                   | `Embedding` with `.text` and `.statistics` |
| `detect(text, config)`                     | `detect`                  | statistics `dict`                          |
| `embed_many(source, output, config)`       | `embed-many`              | statistics by document ID                  |
| `detect_many(source, output=None, config)` | `detect-many`             | statistics by document ID                  |
| `fit_embedding_transform(inputs, output)`  | `fit-embedding-transform` | the transform `dict`                       |

Each function takes the options of its command as keyword arguments, with the same names and defaults (for example
`candidates`, `beams` or `align`). The API functions are quiet by default. Pass `verbose=True` to see reports, summaries
and progress bars.

Every function also has an asynchronous variant ending in `_async`:

```python
detection = await posthoc_watermarking.detect_async(text, config, api=api, batch=True)
```

Pass `batch=True` to use the OpenAI Batch API. If a batch run is interrupted, calling the function again with the same
arguments reconnects to the submitted batches. Cancelling an asynchronous batch run stops it at its next status check.
The batches keep running on the server, and the next call with the same arguments picks them up.

## Processing collections

`embed-many` and `detect-many` take a directory of `.txt` files or a JSONL file with one document per line:

```text
{"id": "document-1", "text": "The text to watermark."}
```

```sh
uv run posthoc-watermarking embed-many texts.jsonl watermarked.jsonl
uv run posthoc-watermarking detect-many watermarked.jsonl results.csv
```

- Embedding a JSONL file writes JSONL. `embed-many` also writes a blind-detection CSV next to it (`watermarked.csv`).
- Detection writes one CSV row of statistics per document.
- Directory input with an output directory writes one file per document, keeping the relative paths.
- Both commands end with a summary across all documents. Omit the output of `detect-many` to only print the results.
- To print the summary of a saved CSV again, run `uv run posthoc-watermarking summary results.csv`.

Collection runs save their progress. If a run is interrupted, rerun the same command to resume it. Changing the input or
settings starts over, after asking for confirmation.

Use `-j` to set how many requests (or, for detection, worker processes) run in parallel.

## Using the OpenAI Batch API

Add `--batch` to submit requests through the cheaper, slower Batch API. This needs an output file. Rerunning the same
command reconnects to batches that were already submitted, and adding `--cancel` cancels them.

## Using local models

Any OpenAI-compatible server works if it supports the Responses API with structured outputs and the embeddings API.
Point the tool to it with `--endpoint` and choose matching models:

```sh
uv run posthoc-watermarking embed input.txt watermarked.txt \
  --endpoint http://localhost:8000/v1/ \
  --paraphrase-model Qwen/Qwen3-8B --embedding-model google/embeddinggemma-300m \
  --thinking-effort none
```

Qwen models usually need `--thinking-effort none`, as they tend to overthink the task.

To serve an embedding model and a paraphrase model on one endpoint with [vLLM](https://docs.vllm.ai/), install
the `inference` extra (Linux) and run:

```sh
uv run --extra inference posthoc-watermarking serve \
  --paraphrase-model Qwen/Qwen3-8B --embedding-model google/embeddinggemma-300m
```

Specify either model option or both. The endpoint is then available at `http://127.0.0.1:8000/v1`.
The embedding and paraphrase servers default to 10% and 80% of GPU memory, respectively;
see `serve --help` to change this. On Apple Silicon, install
[vLLM Metal](https://github.com/vllm-project/vllm-metal#installation) so that `vllm` is on your `PATH`, then run
`uv run posthoc-watermarking serve` without the extra.

The embedding server enables vLLM's dimension parameter so shorter embeddings can be requested. For models without
Matryoshka training, this truncates the native vector, which can reduce embedding quality. Requested dimensions cannot
exceed the model's output size. A custom `--hf-overrides` can override this setting.

The server also runs in Docker:

```sh
docker build -t watermark-inference .
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
  watermark-inference --paraphrase-model Qwen/Qwen3-8B --embedding-model google/embeddinggemma-300m
```

## Attacking watermarks

The `attack` and `attack-many` commands modify watermarked texts to test how robust the watermark is:

```sh
uv run posthoc-watermarking attack synonyms watermarked.txt attacked.txt
uv run posthoc-watermarking attack-many full-paraphrase watermarked.jsonl attacked.jsonl
uv run --extra attack posthoc-watermarking attack-many bigram watermarked.jsonl attacked.jsonl
```

| Attack                  | What it does                                                                    |
|-------------------------|---------------------------------------------------------------------------------|
| `bigram`                | Paraphrases each sentence to minimize bigram overlap (SemStamp paper's attack). |
| `full-paraphrase`       | Paraphrases each whole document with an LLM.                                    |
| `synonyms`              | Replaces a share of the words with WordNet synonyms.                            |
| `sentence-merges`       | Merges a share of the sentences with semicolons.                                |
| `remove-first-sentence` | Removes the first sentence.                                                     |

- Attacks that run local models (`bigram`, and `full-paraphrase --backend local`) need the `attack` extra and ideally a
  CUDA GPU.
- `synonyms` and `sentence-merges` take a `--rate`. Repeat it to write one output per rate, for example
  `--rate 0.1 --rate 0.25` writes `attacked-10.jsonl` and `attacked-25.jsonl`.
- Interrupted `attack-many` runs resume by skipping documents that are already in the output.

## Measuring text quality

BERTScore compares rewritten texts with their originals sentence by sentence (requires the `bertscore` extra):

```sh
uv run --extra bertscore posthoc-watermarking bertscore original.txt watermarked.txt
uv run --extra bertscore posthoc-watermarking bertscore-many originals.jsonl watermarked.jsonl -o scores.csv
```

`bertscore-many` matches documents by ID. Give it several candidate collections to get the mean and standard deviation
per document.

## Reading the results

- **Detection** reports the mean alignment score, a z-score, and a p-value. A p-value at or below `--alpha` means the
  watermark was detected.
- **Embedding** additionally reports whether the rewritten text is detectable without its original (blind detection).
  For positional seeding, it also reports how much the scores improved over the original text.

Detection gets more reliable with longer texts and more diverse paraphrases. The p-values are approximations. Before
relying on them, check how often unwatermarked texts are detected. For Fourier seeding, `--fourier-resamples 999`
calibrates the p-value against 999 random keys instead.

## Advanced: centering and whitening embeddings

Embedding spaces are often anisotropic. A transform fitted on separate calibration texts can center or center and whiten
the embeddings before scoring:

```sh
uv run posthoc-watermarking fit-embedding-transform calibration.jsonl -o transform.json
uv run posthoc-watermarking embed-many texts.jsonl watermarked.jsonl --embedding-transform transform.json
uv run posthoc-watermarking detect-many watermarked.jsonl results.csv --embedding-transform transform.json
```

## Development

```sh
uv run python -m unittest discover -s tests -t .
```

The tests mock all API calls, so they need neither API keys nor model servers.
