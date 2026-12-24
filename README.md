# TraitMark: Post-Hoc Text Watermarking

Embed a statistical watermark into existing text and detect it later, without needing the original.

The tool paraphrases each sentence several times and picks the paraphrases whose sentence embeddings align with secret,
seeded key vectors. A detector that knows the seed tests whether a text shows this alignment more strongly than chance
would allow.

This repository contains code and data for the paper **Leaving a Trait With TraitMark: Semantic Post-Hoc Text
Watermarking** (Bevendorff et al., 2026).

## Installation

Install [uv](https://docs.astral.sh/uv/) and run all commands from the repository root. `uv run` installs the project on
first use.

The default models are served by OpenAI. Set your API key:

```sh
export OPENAI_API_KEY='your-api-key'
```

## Quick Start

```sh
uv run traitmark embed input.txt watermarked.txt
uv run traitmark detect watermarked.txt
```

`embed` writes the watermarked text and reports how detectable it is. `detect` prints a Z-score, a p-value, and whether
the watermark was detected at the chosen significance level (`--alpha`, default: 0.01) for a set key (`--seed`, default:
`42`).

Detection must use the same settings as embedding. In particular, `--seed`, `--scoring`, `--seeding`,
`--embedding-model`, `--dimensions`, `--language`, `--segmenter` and `--resplit-long-sentences` must match.

Sentences are split with [PySBD](https://github.com/nipunsadvilkar/pySBD), which does not split inside quotations,
brackets or around double hyphens. In texts with unpaired quotation marks, such as quotations over several
paragraphs in older books, many sentences can thus be merged into one. `--resplit-long-sentences` splits sentences
of more than 500 characters again while ignoring these characters.

`--segmenter yasbd` splits sentences with [yasbd](https://github.com/speedyk-005/yasbd-lib) instead (requires the
`yasbd` extra, e.g. `uv run --extra yasbd traitmark ...`). It is several times faster than PySBD, especially on long
books, but splits differently, so texts must be detected with the segmenter they were embedded with. It merges
sentences for the same reasons and also between em and en dashes, which `--resplit-long-sentences` then ignores
as well. Reports record the segmenter and re-splitting with the language, e.g. `en+yasbd+resplit`.

In hard-wrapped text (most lines continued by a single line break and at most 100 characters long), line breaks
within paragraphs are taken for spaces, so that they do not end sentences. Rewritten sentences are wrapped to the
same width. Line breaks before list items stay, as do all of them in text with short or long lines, such as verses,
lists or paragraphs on separate lines.

**NOTE:** You should always set a strong and randomly chosen key via `--seed` for any sort of production use.

Sentence embeddings are cached in `embedding-cache.sqlite` in the current working directory. Reusing the cache reduces
embedding requests and their cost, and preserves the same vectors across runs for reproducibility. Cache entries are
specific to the endpoint, model, dimensions, and input text. Use `--no-cache` to disable the cache.

Run `uv run traitmark --help` for a list of commands and `<command> --help` for all their options.

## Choosing a Method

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
import traitmark

api = traitmark.ApiConfig(api_key='sk-...')
result = traitmark.embed(
    'First sentence. Second sentence. Third sentence. Fourth sentence.', api=api)
print(result.text)  # The watermarked text

detection = traitmark.detect(result.text, api=api)
print(detection['rejected'], detection['p_value'])
```

`ApiConfig` uses the OpenAI API by default. Set `endpoint='...'` for a custom OpenAI-compatible API endpoint. Settings
shared by embedding and detection go into a `WatermarkConfig`. Pass the same one to both. Give the key directly with
`api_key` or in a file with `api_key_file`. Without either, `OPENAI_API_KEY` is used. Keys given directly are never
printed or saved:

```python
config = traitmark.WatermarkConfig(scoring='contrastive', seeding='fourier', seed=1234)
api = traitmark.ApiConfig(endpoint='http://localhost:8000/v1', api_key_file='openai.key')

result = traitmark.embed(text, config, api=api, paraphrase_model='Qwen/Qwen3-8B',
                         thinking_effort='none')
detection = traitmark.detect(result.text, config, api=api)
```

**NOTE:** As for the CLI, the default watermark key seed here is also `42`, which should definitely be changed with a
custom `WatermarkConfig`.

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
detection = await traitmark.detect_async(text, config, api=api, batch=True)
```

Pass `batch=True` to use the OpenAI Batch API. If a batch run is interrupted, calling the function again with the same
arguments reconnects to the submitted batches. Cancelling an asynchronous batch run stops it at its next status check.
The batches keep running on the server, and the next call with the same arguments picks them up.

## Processing Collections

`embed-many` and `detect-many` take a directory of `.txt` files or a JSONL file with one document per line:

```text
{"id": "document-1", "text": "The text to watermark."}
```

```sh
uv run traitmark embed-many texts.jsonl watermarked.jsonl
uv run traitmark detect-many watermarked.jsonl results.csv
```

- `embed-many` also writes a blind-detection CSV report next to the watermarked output file (`watermarked.csv`).
- Directory input with an output directory writes one file per document, keeping the relative paths.
- Both commands end with a summary across all documents. Omit the output of `detect-many` to only print the results.
- To print the summary of a saved CSV again, run `uv run traitmark summary results.csv`.

Collection runs save their progress. If a run is interrupted, rerun the same command to resume it. Changing the input or
settings starts over, after asking for confirmation.

Use `-j` to set how many requests (or, for detection, worker processes) run in parallel.

### Using the OpenAI Batch API

Add `--batch` to submit requests through the cheaper, slower Batch API. This needs an output file. Rerunning the same
command reconnects to batches that were already submitted, and adding `--cancel` cancels them.

## Using Local Models

Any OpenAI-compatible server works if it supports the Responses API with structured outputs and the embeddings API.
Point the tool to it with `--endpoint` and choose matching models:

```sh
uv run traitmark embed input.txt watermarked.txt \
  --endpoint http://localhost:8000/v1/ \
  --paraphrase-model Qwen/Qwen3-8B --embedding-model google/embeddinggemma-300m
```

If the model exceeds the output token limit due to overthinking the task, try setting `--thinking-effort none`.

To serve an embedding model and a paraphrase model on one endpoint with [vLLM](https://docs.vllm.ai/), install the
`inference` extra (Linux) and run:

```sh
uv run --extra inference traitmark serve \
  --paraphrase-model Qwen/Qwen3-8B --embedding-model google/embeddinggemma-300m
```

Specify either model option or both. The endpoint is then available at `http://127.0.0.1:8000/v1`. The embedding and
paraphrase servers default to 10% and 80% of GPU memory, respectively. See `serve --help` to change this. The
paraphrase server runs up to 512 requests at once (`--paraphrase-max-num-seqs`). If vLLM runs out of memory while
starting with that many, it is restarted with half as many. On Apple Silicon, install
[vLLM Metal](https://github.com/vllm-project/vllm-metal#installation) so that `vllm` is on your `PATH`, then run
`uv run traitmark serve` without the extra.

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

## Attacking Watermarks

The `attack` and `attack-many` commands modify watermarked texts to test how robust the watermark is:

```sh
uv run traitmark attack synonyms watermarked.txt attacked.txt
uv run traitmark attack-many full-paraphrase watermarked.jsonl attacked.jsonl
uv run --extra attack traitmark attack-many bigram watermarked.jsonl attacked.jsonl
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

## Measuring Semantic Similarity

BERTScore compares rewritten texts with their originals sentence by sentence (requires the `bertscore` extra):

```sh
uv run --extra bertscore traitmark bertscore original.txt watermarked.txt
uv run --extra bertscore traitmark bertscore-many originals.jsonl watermarked.jsonl -o scores.csv
```

`bertscore-many` matches documents by ID. Give it several candidate collections to get the mean and standard deviation
per document.

## Advanced: Centering and Whitening Embeddings

Embedding spaces are often anisotropic. A transform fitted on separate calibration texts can center or center and whiten
the embeddings before scoring. This is needed especially for Fourier seeding with ordinary scoring.

```sh
uv run traitmark fit-embedding-transform calibration.jsonl -o transform.json
uv run traitmark embed-many texts.jsonl watermarked.jsonl --embedding-transform transform.json
uv run traitmark detect-many watermarked.jsonl results.csv --embedding-transform transform.json
```

## Datasets and Cached Embeddings

The News dataset and Brown corpus sample used in the paper can be found unter `data/news.jsonl` and `data/brown.jsonl`.
The other larger datasets, as well as the experimental results and cached embeddings can be found
on [Zenodo](https://doi.org/10.5281/zenodo.24984589).

Download the provided datasets and result batches and extract them to `data`. To reproduce the detection experiments,
download `embedding-cache.sqlite`, and put it in the current working directory. Experiments using the OpenAI API
need an OpenAI API key. However, as long as no paraphrases are requested and all sentences match a locally cached
embedding, no actual API requests will be made. For reproducing the detection experiments only, a dummy API key is
sufficient, therefore.

The OpenAI embedding cache is bound to the OpenAI API endpoint. The `embeddinggemma-300m` embeddings can be used with
any custom endpoint URL (including fake ones) as long as the model name is `embeddinggemma-300m`.

## Cite

If you use TraitMark and / or our software, please consider citing the TraitMark paper as follows:

```bibtex
@InProceedings{bevendorff:2026e,
  author =                   {Janek Bevendorff and Alexandra Kublikova and Henry Plutz and Benno Stein},
  doi =                      {10.48550/arXiv.2612.14891},
  journal =                  {CoRR},
  month =                    dec,
  title =                    {{Leaving a Trait With TraitMark: Semantic Post-Hoc Text Watermarking}},
  volume =                   {abs/2612.14891},
  year =                     2026
}
```
