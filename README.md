# Post-hoc Watermarking

Embed and detect a statistical watermark in existing text. The tool generates sentence paraphrases and selects
candidates whose embeddings align with seeded random directions. Detection checks that alignment without needing
the original text.

The default method scores consecutive sentence pairs (`contrastive`); an alternative scores individual sentences
(`ordinary`). Rewriting preserves sentence boundaries and whitespace between sentences. The `hybrid` method combines
both scores as a weighted sum (with default weight `--contrastive-weight 0.5`).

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

Contrastive and hybrid embedding use beam search to optimize the document's detection score (`--beams`, default 16).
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

## Running tests

```sh
uv run python -m unittest discover -s tests -v
```

Tests use mocked API calls and temporary files; no API keys or model servers are required.
