# Post-hoc Watermarking

Pass a UTF-8 text file and set `OPENAI_API_KEY` or supply `--api-key` with the path to a UTF-8 file containing the key. The key file takes precedence over the environment variable.

```sh
uv run posthoc-watermarking embed input.txt
uv run posthoc-watermarking detect watermarked.txt
uv run posthoc-watermarking detect watermarked.txt --no-batch
uv run posthoc-watermarking embed input.txt --method ordinary --seed 123 --output-file rewritten.txt
uv run posthoc-watermarking detect rewritten.txt --method ordinary --seed 123
```

The defaults are 10 paraphrases per sentence, 128 dimensions, and English sentence segmentation. Use `--language` for another PySBD language. Use `--paraphrase-model` to select a paraphrase model that supports the Batch API and Structured Outputs. Use `--embedding-model` to select an embedding model that supports the requested dimensions. Random unit vectors use seed 42 by default. Use `--seed` to override it.

By default, both commands use the OpenAI Batch API for embeddings, and `embed` first runs a separate batch stage to generate paraphrases. Each stage uses a 24-hour completion window. The CLI prints the job IDs and polls every 10 seconds, showing completed and failed requests on stderr. The final statistics go to stdout. Pressing Ctrl-C exits the CLI. Submitted jobs continue on OpenAI and can be found by their printed IDs. [OpenAI Batch API guide](https://developers.openai.com/api/docs/guides/batch)

Pass `--no-batch` to either command to make immediate API requests for its paraphrasing and embedding stages.

The CLI writes the selected paraphrases to `watermarked.txt` in the current directory, preserving whitespace between sentences. Use `--output-file` to choose another destination.

The default models are `gpt-5-nano` and `text-embedding-3-small`. OpenAI lists December 11, 2026 as the shutdown date for `gpt-5-nano` and recommends `--model gpt-6-luna` as its replacement. [OpenAI pricing](https://developers.openai.com/api/docs/pricing) · [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)

## Reading the results

Choose the selection and scoring method with `--method`.

- `contrastive` (default) maximizes the contrast score for each consecutive, non-overlapping pair. The first candidate maximizes its projection onto the difference of the random vectors and the second minimizes its projection onto that difference. A final unpaired sentence is copied unchanged.
- `ordinary` maximizes each sentence's cosine similarity to its random vector and reports per-sentence statistics.

The mean delta is the average of the per-sentence or per-pair rewrite score minus the corresponding original score. Observed standard deviations are sample standard deviations.

The expected original score is zero for each formula. The theoretical null SD is `1/sqrt(n)` for ordinary sentence scores. For a contrast pair with original unit embeddings `e1` and `e2`, its null variance is `2 * ||e1 - e2||² / n`. The contrastive method uses the square root of the mean of those variances. The last column reports the mean delta in units of the corresponding null SD.

The power analysis estimates the sentence counts needed for 80%, 90%, 95%, and 99% power in a two-sided paired t-test. The significance level defaults to 0.01 and can be changed with `--alpha`. The analysis standardizes the mean of the observed rewrite-minus-original differences by their sample standard deviation. Each observation is one sentence in ordinary mode or one non-overlapping pair in contrastive mode. Counts round up to whole observations, and contrastive counts include two sentences per pair. The estimates assume independent observations and an effect size similar to the observed one.

Maximizing a projection over distinct candidate embeddings favors positive scores in expectation. Observed means and deltas vary with the text, candidate pool, and random draw.

## Detecting a watermark

`detect` scores the supplied text directly using OpenAI embeddings. Use the same seed, method, embedding model, dimensions, and sentence segmentation language as for `embed`. The seed regenerates the random vectors in sentence order, so edits that change sentence boundaries or order can alter their alignment.

Detection reports the mean alignment score, its z-score under the random-vector null, and a one-sided p-value from a normal approximation. It rejects the null when the p-value is at or below `--alpha`, which defaults to 0.01. The test looks for positive alignment, the expected direction of the watermark. The approximation can be less accurate with few scores or low-dimensional embeddings.
