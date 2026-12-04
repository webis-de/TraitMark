# Post-hoc Watermarking

Embed and detect a statistical watermark in existing text. The tool generates sentence paraphrases and selects
candidates whose embeddings align with seeded random key vectors. Detection checks that alignment without needing
the original text.

The default method scores consecutive sentence pairs (`contrastive`). The alternative scores individual sentences
(`ordinary`). Rewriting preserves sentence boundaries and whitespace between sentences.
Use `--pairing overlapping` with contrastive embedding and detection to score every adjacent pair.
The default with `--seeding positional` is `--pairing non-overlapping`. Overlapping scores share key vectors and the
detector accounts for their covariance in its null variance. Its p-value remains a normal approximation.

## Getting started

Install [uv](https://docs.astral.sh/uv/) and run commands from the repository root. `uv run` installs the project
and its dependencies automatically.

For OpenAI, set `OPENAI_API_KEY` or provide a key file with `--api-key`:

```sh
export OPENAI_API_KEY='your-api-key'
uv run posthoc-watermarking embed input.txt watermarked.txt
uv run posthoc-watermarking detect watermarked.txt
```

Use the same seed, scoring method, embedding model, dimensions, and
segmentation language when detecting. Changes to sentence order or boundaries can disrupt the watermark.
Use `--endpoint-embed` and `--api-key-embed FILE` to override the API endpoint and key for embedding requests.
Each omitted option uses the corresponding default API setting.

By default, embedding selects a positive or negative direction for the whole document, and detection tests
both tails. Use `--one-sided` on both embedding and detection to select positive-direction watermarking and
one-sided detection, including the `-many` commands.

`--seeding` chooses how key vectors are assigned. `--seeding positional` draws independent random vectors
in sentence order. The default is `fourier`.
All three seeding choices work with `ordinary` and `contrastive` scoring; SemStamp has its own partition-based scheme.
`--seeding lsh` hashes the previous emitted sentence's embedding with random hyperplanes to select the next key vector.
It uses overlapping adjacent pairs for contrastive scoring, and can recover synchronization after a local insertion or
boundary edit when unchanged context resumes. Candidates near hash boundaries are discarded; `--lsh-bits` and
`--lsh-margin` control the hash and boundary margin. `--seeding fourier` instead maps the previous sentence embedding
to a smooth key vector with random Fourier features. `--fourier-bandwidth` controls how quickly keys change as the
embedding changes. Both seeded modes use `--beams` during embedding.
For Fourier detection, `--fourier-resamples 999` calibrates the p-value against 999 randomly generated
Fourier key sequences. The default of 1 retains the normal approximation; the displayed Z-score remains approximate.
Add `--fourier-mc-method sign` to use the conditional null for ordinary or contrastive scoring.
Each draw flips one sign per Fourier feature across the whole document and independently flips
the first key's coordinates. Both methods use `--fourier-resamples` to set the number of draws.

`--scoring semstamp` provides a separate post-hoc adaptation of SemStamp (Hou et al., 2024a/b).
To replenish insufficient candidate pools, set `--max-candidate-sets` above its default of 1.

`--scoring semstamp` provides a post-hoc adaptation of SemStamp (Hou et al., 2024a/b).

`--scoring semfield` applies [SemField](https://arxiv.org/abs/2610.11848) to existing text.
It selects sentence rewrites using beam search by projecting the normalized sum of embeddings onto one shared Gaussian key
vector. The default locks the scoring direction from the first selected sentence, as in SemField-PL.
Use `--one-sided` to select in the positive direction. SemField uses its own key derivation. Use `--beams 1` for greedy selection.

Contrastive embedding uses beam search to optimize the document's detection score (`--beams`, default 5).
Use `--beams 1` for greedy selection.

Requests run immediately by default. Use `--batch` to submit requests through the OpenAI Batch API.
For collections, requests are combined across documents. Batch mode cannot be used with
`--max-candidate-sets` greater than 1. Batch mode requires an output file. Rerun the same command to reconnect
to submitted batches, or add `--cancel` to request their cancellation. When restarting a checkpoint with changed
settings, the previous tracked batches are cancelled first.

Use `--endpoint` and select suitable models to work with an OpenAI-compatible server:

```sh
uv run posthoc-watermarking embed input.txt watermarked.txt \
  --endpoint http://localhost:8000/v1/ \
  --paraphrase-model qwen-3.5-9b --embedding-model embeddinggemma-300m \
  --thinking-effort none
```

The server must support the Responses API with structured outputs and the embeddings API. Custom endpoints can be
used without a key when authentication is not required.

To serve both models locally on a supported Linux system, install the `inference` extra and run:

```sh
uv run --extra inference inference-server --embedding-model google/embeddinggemma-300m \
  --paraphrase-model Qwen/Qwen3-8B
```

The command starts one vLLM process per model and exposes both through `http://127.0.0.1:8000/v1`. Use the same
model names with `--embedding-model` and `--paraphrase-model` in the watermark command, set `--endpoint` to that
address. The selected generative model must support the structured output requests used by
the CLI. The embedding model must support the requested `--dimensions`.

Each backend defaults to 40% GPU memory utilization. Adjust `--embedding-gpu-memory-utilization` and
`--paraphrase-gpu-memory-utilization` for your hardware. Use repeated `--embedding-arg=...` or
`--paraphrase-arg=...` options to pass further vLLM arguments. `inference-server --help` lists ports and other
settings. Stopping the command stops both backend processes.

On Apple Silicon, install [vLLM Metal](https://github.com/vllm-project/vllm-metal#installation) separately so its
`vllm` command is available on `PATH`, then run `uv run inference-server` with models supported by that backend.
The `inference` extra installs vLLM on Linux. vLLM Metal's text embedding support is experimental, so check its
[supported model list](https://github.com/vllm-project/vllm-metal/blob/main/docs/supported_models.md) for your models.

Alternatively, build and run the Docker image based on the upstream vLLM image:

```sh
docker build -t watermark-inference .
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
  watermark-inference --embedding-model google/embeddinggemma-300m \
  --paraphrase-model Qwen/Qwen3-8B
```

The image runs `inference-server` as its entrypoint and uses the vLLM installation supplied by the base image.

*Note:* For Qwen models, specifically, `--thinking-effort` usually needs to be set to `none`, as the model tends to
overthink the task. Other models may tolerate the default of `low` or even benefit from higher effort.

For all available options and defaults:

```sh
uv run posthoc-watermarking --help
uv run posthoc-watermarking embed --help
```

## Processing multiple documents

`embed-many` and `detect-many` accept an input directory or JSONL file, followed by an output path:

```sh
uv run posthoc-watermarking embed-many texts/ watermarked/
mkdir -p reports
uv run posthoc-watermarking detect-many watermarked/ reports/
uv run posthoc-watermarking embed-many texts.jsonl watermarked.jsonl
uv run posthoc-watermarking detect-many watermarked.jsonl reports.csv
```

Omit the output path from `detect-many` to print the reports and summary without saving them. Runs without an
output path do not create a checkpoint for resuming. A file output contains CSV detection statistics. For directory
input, an existing output directory receives individual reports, while a new or existing file receives CSV.
To print the collection summary again from a saved CSV, run:

```sh
uv run posthoc-watermarking summarize-detection reports.csv
```

Use `--align` with `detect` or `detect-many` to recover positional watermarks after sentence insertions or
deletions. The search defaults to eight total edits, a maximum offset of five sentences, and 999 random comparison keys.
Use `--alignment-edits 6 --alignment-drift 2` to allow six edits while keeping the alignment within two sentences
of the original key positions. The reported p-value combines
a fixed path and an edit search, with 80% of the significance budget assigned to the fixed path. Use the same seed,
method, and pairing as when embedding.

Directories are searched recursively for `.txt` files, preserving relative paths in the output directory. JSONL
input requires unique IDs and one text per record. Watermarked JSONL output uses the same format.

```text
{"id": "document-1", "text": "The text to watermark."}
```

## Centering and whitening embeddings

Fit the transform on a separate JSONL corpus or directory of text files. Then pass the same transform to embedding
and detection. Use the same embedding model and dimensions for all three commands.

```sh
uv run posthoc-watermarking fit-embedding-transform calibration.jsonl -o transform.json --mode whiten
uv run posthoc-watermarking embed-many texts.jsonl watermarked.jsonl --embedding-transform transform.json
uv run posthoc-watermarking detect-many watermarked.jsonl reports.csv --embedding-transform transform.json
```

Use `--mode center` to subtract only the calibration mean. Whitening also rescales directions using a regularized
covariance estimate. Both modes normalize the resulting vectors to unit length. The option also works with
`embed`, `detect`, and `--batch`.
Use `-j` to control parallel sentence splitting and embedding requests, and `--embedding-batch-size` to set the
maximum number of sentences in each request.

## BERTScore

Compare a candidate with its reference using the optional `bertscore` extra:

```sh
uv run --extra bertscore posthoc-watermarking bertscore original.txt rewritten.txt
uv run --extra bertscore posthoc-watermarking bertscore-many originals.jsonl rewrites.jsonl scores.csv
```

Batch inputs can also be directories of text files. Documents are matched by ID or relative filename and unmatched
documents are skipped. Texts are split into English sentences and compared in order. Each document
pair must have the same number of sentences. The output reports the unweighted mean sentence precision, recall and
F1. Use `--model`, `--device` and `--batch-size` to configure inference. Scores are unrescaled. Sentences longer
than the model's token limit may be truncated.

## Paraphrase attacks

Install the optional local model dependencies with `uv sync --extra attack`, then run:

```sh
uv run --extra attack watermark-attack attack bigram watermarked.txt -o attacked.txt
uv run --extra attack watermark-attack attack-many bigram watermarked.jsonl attacked.jsonl
```

The attack follows the Pegasus variant of the SemStamp paper: it generates 25 beam candidates per sentence,
then minimizes OPT-token bigram overlap subject to a 10% relative BERTScore constraint. Models are downloaded
on first use. A CUDA GPU is recommended.
Use `--backend openai` to use OpenAI candidate generation instead of local Pegasus. Use `--beams`, `--candidates`,
`--threshold`, or `--device` to adjust options. Sentence splitting uses pySBD rather than the authors' NLTK tokenizer.
Sentences exceeding 60 Pegasus tokens are paraphrased in smaller chunks.

The attack processes each sentence separately and may change meaning. Review the output before use.

For a whole-document paraphrase, use `full-paraphrase`. OpenAI is the default backend and sends `Paraphrase: ` followed
by the document, using immediate requests and `gpt-6-luna` by default. A local Transformers model can be selected with
`--backend local` and `--paraphrase-model MODEL`:

```sh
uv run watermark-attack attack full-paraphrase input.txt -o attacked.txt
uv run watermark-attack attack-many full-paraphrase texts.jsonl attacked.jsonl \
  --endpoint http://localhost:8000/v1 --paraphrase-model MODEL
uv run --extra attack watermark-attack attack full-paraphrase input.txt -o attacked.txt \
  --backend local --paraphrase-model google/gemma-3-4b-it --device cuda
```

The `synonyms` and `sentence-merges` subcommands apply deterministic lexical attacks; configure their rate with
`--rate` and selection with `--seed`. Synonym replacement defaults to content words; use `--replace nouns` or
`--replace all` to change the eligible word category.
Repeat `--rate` to generate separate outputs; for example, `--rate 0.1 --rate 0.25` writes
`attacked-10.jsonl` and `attacked-25.jsonl` when the requested output is `attacked.jsonl`.

Use `--api-key FILE` or `OPENAI_API_KEY` for credentials, as with the main CLI. Single-file output requires
confirmation before overwriting unless `--yes` is supplied. Batch attacks save each result as it completes.
Rerunning skips IDs already in the output JSONL or files already in the output directory. Resume does not check
whether inputs or settings changed. Use a new output path to start over.
API batch attacks run up to 10 concurrent requests by default. Use `--n-jobs` to adjust this. Results may be
written in completion order. Local Pegasus attacks run sequentially.

Detection writes text reports for directory input and structured statistics for JSONL input. Both `-many` commands
print a final summary, including rejection rates across documents.

Interrupted runs retain checkpoints. Rerun the same command and choose whether to resume or restart. Resuming skips
completed documents and restarts the interrupted
document. Checkpoints are removed after successful completion. The `-many` commands process document collections
independently of whether the provider's Batch API is used.

## Understanding the results

Detection reports an alignment score, a two-sided p-value by default, and whether the null hypothesis is rejected at the
chosen
significance threshold. Embedding additionally reports:

- **Blind detection:** whether the rewritten text is detectable without its original.
- **Paired comparison:** whether scores changed relative to the original text.

A significant paired improvement does not necessarily imply successful blind detection. Results vary with document
length, paraphrase quality, and candidate diversity. Power estimates give approximate document lengths needed for
reliable detection under effects similar to those observed.

Seeded modes use dependent scores, so paired comparisons are descriptive and power estimates are omitted. The current
Fourier-seeding p-value calculation still uses the existing normal approximation; check its calibration on
unwatermarked texts before interpreting significance.

## Running tests

```sh
uv run python -m unittest discover -s tests -v
```

Tests use mocked API calls and temporary files, so they run without API keys or model servers.
