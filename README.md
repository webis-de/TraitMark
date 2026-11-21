# Post-hoc Watermarking

Embed and detect a statistical watermark in existing text. The tool generates sentence paraphrases and selects
candidates whose embeddings align with seeded random key vectors. Detection checks that alignment without needing
the original text.

The default method scores consecutive sentence pairs (`contrastive`); an alternative scores individual sentences
(`ordinary`). Rewriting preserves sentence boundaries and whitespace between sentences.

## Getting started

Install [uv](https://docs.astral.sh/uv/) and run commands from the repository root. `uv run` installs the project
and its dependencies automatically.

For OpenAI, set `OPENAI_API_KEY` or provide a key file with `--api-key`:

```sh
export OPENAI_API_KEY='your-api-key'
uv run posthoc-watermarking embed input.txt --no-batch
uv run posthoc-watermarking detect watermarked.txt --no-batch
```

`embed` writes `watermarked.txt` by default. Use the same seed, scoring method, embedding model, dimensions, and
segmentation language when detecting. Changes to sentence order or boundaries can disrupt the watermark.

By default, embedding selects a positive or negative direction for the whole document, and detection tests
both tails. Use `--one-sided` on both embedding and detection to select positive-direction watermarking and
one-sided detection, including the `-many` commands.

Use `--lsh` on both commands for [SemStamp-style semantic anchoring](https://aclanthology.org/2024.naacl-long.226/):
the previous emitted sentence's embedding is hashed with random hyperplanes to select the next key vector.
Candidates close to hash boundaries are discarded; if none remain, the original sentence is kept. Defaults are
3 hash bits and a cosine margin of 0.02. Contrastive scoring then uses overlapping adjacent pairs, allowing
synchronization to recover after an insertion or boundary edit once unchanged sentence context resumes.
Hashes can still change under paraphrasing or sentence splitting; this improves local recovery, not immunity to edits.
This adapts SemStamp's anchoring to projection scores rather than implementing its full generation algorithm.
LSH embedding also uses `--beams`; detection still uses only local sentence context.
To replenish insufficient candidate pools, set `--max-candidate-sets` above its default of 1.
Extra sets are requested only for sentences with too few distinct candidates that pass the boundary and margin checks.

Contrastive embedding uses beam search to optimize the document's detection score (`--beams`, default 5).
Use `--beams 1` for greedy selection.

By default, requests use the hosted OpenAI Batch API. The examples use `--no-batch` for immediate requests instead.

Use `--endpoint` and select suitable models to work with an OpenAI-compatible server:

```sh
uv run posthoc-watermarking embed input.txt --no-batch \
  --endpoint http://localhost:8000/v1/ \
  --paraphrase-model qwen-3.5-9b --embedding-model embeddinggemma-300m \
  --thinking-effort none
```

The server must support the Responses API with structured outputs and the embeddings API. Custom endpoints can be
used without a key when authentication is not required.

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
uv run posthoc-watermarking embed-many texts/ watermarked/ --no-batch
uv run posthoc-watermarking detect-many watermarked/ reports/ --no-batch
uv run posthoc-watermarking embed-many texts.jsonl watermarked.jsonl --no-batch
uv run posthoc-watermarking detect-many watermarked.jsonl reports.jsonl --no-batch
```

Directories are searched recursively for `.txt` files, preserving relative paths in the output directory. JSONL
input requires unique IDs and one text per record; watermarked JSONL output uses the same format:

```text
{"id": "document-1", "text": "The text to watermark."}
```

## Paraphrase attacks

Install the optional local model dependencies with `uv sync --extra attack`, then run:

```sh
uv run --extra attack watermark-attack attack watermarked.txt -o attacked.txt
uv run --extra attack watermark-attack attack-many watermarked.jsonl attacked.jsonl
```

The attack follows the Pegasus variant of the SemStamp paper: it generates 25 beam candidates per sentence,
then minimizes OPT-token bigram overlap subject to a 10% relative BERTScore constraint. Models are downloaded
on first use; a CUDA GPU is recommended.
Use `--beams`, `--threshold`, or `--device` to adjust the defaults. Sentence splitting uses pySBD rather than
the authors' NLTK tokenizer. Sentences exceeding 60 Pegasus tokens are rejected instead of silently truncated.

The attack processes each sentence separately and may change meaning; review output before use.

For a whole-document API paraphrase instead, use `--method api`. It sends `Paraphrase: ` followed by the
document, using immediate requests and `gpt-6-luna` by default. The local model dependencies are not needed:

```sh
uv run watermark-attack attack input.txt -o attacked.txt --method api
uv run watermark-attack attack-many texts.jsonl attacked.jsonl --method api \
  --endpoint http://localhost:8000/v1 --paraphrase-model MODEL
```

Use `--api-key FILE` or `OPENAI_API_KEY` for credentials, as with the main CLI. Single-file output requires
confirmation before overwriting unless `--yes` is supplied. Batch attacks save each result as it completes;
rerunning skips IDs already in the output JSONL or files already in the output directory. Resume does not check
whether inputs or settings changed; use a new output path to start over.
API batch attacks run up to 10 concurrent requests by default; use `--n-jobs` to adjust this. Results may be
written in completion order. Local Pegasus attacks run sequentially.

Detection writes text reports for directory input and structured statistics for JSONL input. Both `-many` commands
print a final summary, including rejection rates across documents.

Interrupted runs retain checkpoints. Rerun the same command to resume completed documents; the interrupted document
restarts. Checkpoints are removed after successful completion. The `-many` commands process document collections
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
remain a normal approximation; check calibration on unwatermarked texts. Paired comparisons are descriptive and
power estimates are omitted because the scores are dependent.

## Running tests

```sh
uv run python -m unittest discover -s tests -v
```

Tests use mocked API calls and temporary files; no API keys or model servers are required.
