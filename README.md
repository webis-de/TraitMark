# Post-hoc Watermarking

Pass a UTF-8 text file and set `OPENAI_API_KEY` or supply `--api-key` with the path to a UTF-8 file containing the key.
The key file takes precedence over the environment variable.

```sh
uv run posthoc-watermarking embed input.txt
uv run posthoc-watermarking detect watermarked.txt
uv run posthoc-watermarking detect watermarked.txt --no-batch
uv run posthoc-watermarking embed input.txt --method ordinary --seed 123 --output-file rewritten.txt
uv run posthoc-watermarking detect rewritten.txt --method ordinary --seed 123
```

The defaults are 10 paraphrases per sentence, 128 dimensions, and English sentence segmentation. Use `--language` for
another PySBD language. Use `--paraphrase-model` to select a paraphrase model that supports the Batch API and Structured
Outputs. Use `--embedding-model` to select an embedding model that supports the requested dimensions. Random unit
vectors use seed 42 by default. Use `--seed` to override it.

By default, both commands use the OpenAI Batch API for embeddings, and `embed` first runs a separate batch stage to
generate paraphrases. Each stage uses a 24-hour completion window. The CLI prints the job IDs and polls every 10
seconds, showing completed and failed requests on stderr. The final statistics go to stdout. Pressing Ctrl-C exits the
CLI. Submitted jobs continue on OpenAI and can be found by their printed
IDs. [OpenAI Batch API guide](https://developers.openai.com/api/docs/guides/batch)

Pass `--no-batch` to either command to make immediate API requests for its paraphrasing and embedding stages.

With `--no-batch`, malformed paraphrasing outputs are retried up to two times (three attempts total). If every attempt
fails validation, the original sentence is used as its only candidate and processing continues. Retry and fallback
messages identify the sentence and validation failure. API errors still stop the run. Hosted Batch API outputs remain
strictly validated and do not use these immediate-request retries.

Paraphrasing requests set `reasoning.effort` to `none` to disable thinking on models that support it, including Qwen
through Ollama. Ollama maps this to low reasoning effort for GPT-OSS, which cannot disable thinking entirely.

With `embed --no-batch`, paraphrasing runs up to 4 requests concurrently while preserving sentence order. Set
`--n-jobs N` (or `-j N`) to adjust this limit, or `--n-jobs 1` for sequential requests. This option does not change
embedding requests or hosted Batch API jobs.

Use `--endpoint URL` on either command to select an API base URL. If omitted, the client uses `OPENAI_BASE_URL` when
set, or the default OpenAI endpoint. Custom endpoints must support the APIs used by the selected stages; pass
`--no-batch` when the endpoint does not provide the Batch API.

When `--endpoint` is set, requests can be unauthenticated: omit `--api-key` and unset `OPENAI_API_KEY` to send no
Authorization header. If a key is provided through either source, it is used normally.

The CLI writes the selected paraphrases to `watermarked.txt` in the current directory, preserving whitespace between
sentences. It checks sentence boundaries with the same splitter as `detect` and tries other candidates when a rewrite
would change them. If a sentence runs out of candidates, it uses the original text for that sentence. Use
`--output-file` to choose another destination.

The default models are `gpt-6-luna` and `text-embedding-3-small`. As local models, `gpt-oss-20b` we used
`embeddinggemma-300m` in our experiments.

## Reading the results

Choose the selection and scoring method with `--method`.

- `contrastive` (default) maximizes the contrast score for each consecutive, non-overlapping pair. The first candidate
  maximizes its projection onto the difference of the random vectors and the second minimizes its projection onto that
  difference. A final unpaired sentence is copied unchanged.
- `ordinary` maximizes each sentence's cosine similarity to its random vector and reports per-sentence statistics.

The mean delta is the average of the per-sentence or per-pair rewrite score minus the corresponding original score.
Observed standard deviations are sample standard deviations.

The expected original score is zero for each formula. The theoretical null SD is `1/sqrt(n)` for ordinary sentence
scores. For a contrast pair with original unit embeddings `e1` and `e2`, its null variance is `2 * ||e1 - e2||² / n`.
The contrastive method uses the square root of the mean of those variances. The last column reports the mean delta in
units of the corresponding null SD.

`embed` reports two test results at the selected `--alpha`. Blind detection reports the same one-sided one-sample z-test
as `detect`, using the rewritten text and the theoretical null. The two-sided paired t-test compares original and
rewrite scores for the same observations. Each result includes its test statistic, p-value, and rejection decision when
estimable.

`embed` also estimates the sentence counts needed for 80%, 90%, 95%, and 99% power for each test.

- **Paired improvement** compares originals and rewrites in a two-sided paired t-test. It uses the mean and sample
  standard deviation of their score differences.
- **Blind detection** estimates the power of the one-sided z-test used by `detect`. It uses the mean and sample standard
  deviation of the rewrite scores and the theoretical null SD for the rewritten text.

Each observation is one sentence in ordinary mode or one non-overlapping pair in contrastive mode. Counts round up to
whole observations, and contrastive counts include two sentences per pair. These planning estimates assume correctly
aligned random vectors, independent observations, and effects and variances similar to those observed.

Maximizing a projection over distinct candidate embeddings favors positive scores in expectation. Observed means and
deltas vary with the text, candidate pool, and random draw.

## Detecting a watermark

`detect` scores the supplied text directly using OpenAI embeddings. Use the same seed, method, embedding model,
dimensions, and sentence segmentation language as for `embed`. The seed regenerates the random vectors in sentence
order, so edits that change sentence boundaries or order can alter their alignment.

Detection reports the mean alignment score, its z-score under the random-vector null, and a one-sided p-value from a
normal approximation. It rejects the null when the p-value is at or below `--alpha`. The test looks for positive
alignment, the expected direction of the watermark. The approximation can be less accurate with few scores or
low-dimensional embeddings.

## Processing document collections

`embed-many` and `detect-many` take an input directory or a JSONL file and require `-o` / `--output`. They accept the
same API and scoring options as `embed` and `detect`; `embed-many` also accepts paraphrasing options such as `-j` /
`--n-jobs`. These document batches are separate from the provider's Batch API: use `--no-batch` for immediate requests
on endpoints such as KubeAI.

```sh
uv run posthoc-watermarking embed-many texts/ -o watermarked/ --no-batch
uv run posthoc-watermarking detect-many watermarked/ -o reports/ --no-batch
uv run posthoc-watermarking embed-many texts.jsonl -o watermarked.jsonl --no-batch
uv run posthoc-watermarking detect-many watermarked.jsonl -o reports.jsonl --no-batch
```

Directory inputs include `.txt` files recursively, in sorted order. Output directories preserve the relative file paths.
`embed-many` writes rewritten texts; `detect-many` writes text reports. Directory document IDs are paths relative to
the input directory, such as `chapter-1/section.txt`; absolute input paths are not used as output IDs. Keep the output
directory outside the input directory.

JSONL input contains one object per line, with exactly `id` (a string or integer) and `text` (a string). IDs must be
unique; blank lines are ignored. Outputs preserve input order and ID types. Embedding output uses the same format:

```
{"id": "document-1", "text": "The text to watermark."}
```

Detection JSONL output contains `id` and `report` instead. Each report also begins with the input ID. Each document is
embedded and scored independently, resetting the random seed for that document; use the same scoring settings during
detection.

Progress is committed after each complete document to a SQLite checkpoint inside the output directory
(`.~embed-batch.sqlite3` or `.~detect-batch.sqlite3`) or beside the output JSONL (`.~OUTPUT.embed-batch.sqlite3` or
`.~OUTPUT.detect-batch.sqlite3`). Rerun the same command to resume automatically. Completed documents are skipped and
missing or partial exports are restored from the checkpoint. Checkpoints and SQLite auxiliary files are deleted
automatically after successful completion and retained after errors or interruption. They contain generated texts and
reports, but no API keys. Only one process can use a checkpoint at a time. Completed runs cannot restore deleted outputs
after their checkpoints have been removed.

An interrupted document restarts from the beginning. With the hosted Batch API, already submitted jobs may continue
remotely and are not reattached on resume. Changes to input content, IDs, order, endpoint, models, or scoring settings
require a new output destination; credentials, `--n-jobs`, and `--no-batch` can change when resuming.

## Running tests

From the repository root, run the full suite with Python's built-in `unittest` runner:

```sh
uv run python -m unittest discover -s tests -v
```

To run one test module:

```sh
uv run python -m unittest discover -s tests -p 'test_document_batches.py' -v
```

`uv run` installs the project dependencies as needed. No additional test framework, API keys, or running model
servers are required. API calls are mocked; filesystem tests use temporary directories.
