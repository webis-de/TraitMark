# Post-hoc Watermarking

Embed and detect a statistical watermark in existing text. The tool generates sentence paraphrases and selects
candidates whose embeddings align with seeded random key vectors. Detection checks that alignment without needing
the original text.

The default method scores consecutive sentence pairs (`contrastive`). The alternative scores individual sentences
(`ordinary`). Rewriting preserves sentence boundaries and whitespace between sentences.
Use `--pairing overlapping` with contrastive embedding and detection to score every adjacent pair.
The default without LSH is `--pairing non-overlapping`. Overlapping scores share key vectors and the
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

By default, embedding selects a positive or negative direction for the whole document, and detection tests
both tails. Use `--one-sided` on both embedding and detection to select positive-direction watermarking and
one-sided detection, including the `-many` commands.

Use `--lsh` on both commands for [SemStamp-style semantic anchoring](https://aclanthology.org/2024.naacl-long.226/):
the previous emitted sentence's embedding is hashed with random hyperplanes to select the next key vector.
Candidates close to hash boundaries are discarded. If none remain, the original sentence is kept. Defaults are
2 hash bits and a cosine margin of 0.01. Contrastive scoring then uses overlapping adjacent pairs, allowing
synchronization to recover after an insertion or boundary edit once unchanged sentence context resumes.
Paraphrasing and sentence splitting can still change hashes.
This adapts SemStamp's anchoring to projection scores rather than implementing its full generation algorithm.
LSH embedding also uses `--beams`. Detection uses only local sentence context.
To replenish insufficient candidate pools, set `--max-candidate-sets` above its default of 1.
Extra sets are requested only for sentences with too few distinct candidates that pass the boundary and margin checks.

`--scoring semstamp` provides a post-hoc adaptation of SemStamp (Hou et al., 2024a/b).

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

Use `--align` with `detect` or `detect-many` to recover positional watermarks after sentence insertions or
deletions. The search defaults to two total edits, a maximum offset of two sentences, and 999 random comparison keys.
Use `--alignment-edits 6 --alignment-drift 2` to allow six edits while keeping the alignment within two sentences
of the original key positions. The reported p-value combines
a fixed path and an edit search, with 80% of the significance budget assigned to the fixed path. Use the same seed,
method, and pairing as when embedding.

Directories are searched recursively for `.txt` files, preserving relative paths in the output directory. JSONL
input requires unique IDs and one text per record. Watermarked JSONL output uses the same format.

```text
{"id": "document-1", "text": "The text to watermark."}
```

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
uv run --extra attack watermark-attack attack watermarked.txt -o attacked.txt
uv run --extra attack watermark-attack attack-many watermarked.jsonl attacked.jsonl
```

The attack follows the Pegasus variant of the SemStamp paper: it generates 25 beam candidates per sentence,
then minimizes OPT-token bigram overlap subject to a 10% relative BERTScore constraint. Models are downloaded
on first use. A CUDA GPU is recommended.
Use `--beams`, `--threshold`, or `--device` to adjust the defaults. Sentence splitting uses pySBD rather than
the authors' NLTK tokenizer. Sentences exceeding 60 Pegasus tokens are paraphrased in smaller chunks.

The attack processes each sentence separately and may change meaning. Review the output before use.

For a whole-document API paraphrase instead, use `--method full`. It sends `Paraphrase: ` followed by the
document, using immediate requests and `gpt-6-luna` by default. The local model dependencies are not needed:

```sh
uv run watermark-attack attack input.txt -o attacked.txt --method full
uv run watermark-attack attack-many texts.jsonl attacked.jsonl --method full \
  --endpoint http://localhost:8000/v1 --paraphrase-model MODEL
```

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

With `--lsh`, blind detection accounts for reused key vectors and overlapping pairs in its null variance. P-values
use a normal approximation. Check calibration on unwatermarked texts. Paired comparisons are descriptive and
power estimates are omitted because the scores are dependent.

## Running tests

```sh
uv run python -m unittest discover -s tests -v
```

Tests use mocked API calls and temporary files, so they run without API keys or model servers.
