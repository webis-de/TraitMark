import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched, chain
from pathlib import Path
from statistics import fmean, stdev

import click
import pysbd
from openai import OpenAI, OpenAIError
from pysbd.utils import TextSpan
from scipy.stats import f, ncf
from statsmodels.stats.power import TTestPower
from tqdm import tqdm

from .batches import BatchRequest, run_batches
from .paraphrasing import generate_paraphrases


DEFAULT_MODEL = "gpt-5-nano"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 32

type Vector = Sequence[float]


@dataclass
class Sentence:
    original: Vector
    candidates: list[Vector]
    direction: Vector


def unit(vector: Vector) -> Vector:
    norm = math.hypot(*vector)
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("Cannot normalize a zero or non-finite vector.")
    return tuple(value / norm for value in vector)


def difference(left: Vector, right: Vector) -> Vector:
    return tuple(a - b for a, b in zip(left, right, strict=True))


def random_direction(rng: random.Random, dimensions: int) -> Vector:
    return unit([rng.gauss(0, 1) for _ in range(dimensions)])


def contrast_null_variance(embedding_difference: Vector, dimensions: int) -> float:
    return 2 * math.sumprod(embedding_difference, embedding_difference) / dimensions


def embed_vectors(
    client: OpenAI, texts: Sequence[str], model: str, dimensions: int, *, no_batch: bool = False
) -> list[Vector]:
    requests = (
        BatchRequest(
            f"embeddings-{index}",
            {"model": model, "input": inputs, "dimensions": dimensions, "encoding_format": "float"},
            input_count=len(inputs),
        )
        for index, inputs in enumerate(batched(texts, EMBEDDING_BATCH_SIZE), start=1)
    )

    def parse_embeddings(body: dict, input_count: int) -> list[Vector]:
        items = sorted(body["data"], key=lambda item: item["index"])
        if [item["index"] for item in items] != list(range(input_count)):
            raise ValueError("Embedding response did not contain one vector per input.")
        if any(len(item["embedding"]) != dimensions for item in items):
            raise ValueError(f"Expected embeddings with {dimensions} dimensions.")
        return [unit(item["embedding"]) for item in items]

    if not no_batch:
        results = run_batches(client, "/v1/embeddings", "Embedding", requests, parse_embeddings)
        return list(chain.from_iterable(results))

    vectors = []
    with tqdm(total=len(texts), desc="Embedding", unit="text") as progress:
        for request in requests:
            try:
                response = client.embeddings.create(**request.body)
                vectors.extend(parse_embeddings(response.model_dump(), request.input_count))
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Embedding request {request.custom_id}: {exc}") from exc
            progress.update(request.input_count)
    return vectors


def report_row(
    label: str, original: list[float], rewritten: list[float], null_sd: float, delta: float
) -> None:
    original_sd = f"{stdev(original):.6f}" if len(original) > 1 else "n/a"
    rewritten_sd = f"{stdev(rewritten):.6f}" if len(rewritten) > 1 else "n/a"
    scaled_delta = f"{delta / null_sd:+.6f}" if null_sd else "n/a"
    click.echo(
        f"{label:<33} {len(original):>6} {fmean(original):>13.6f} {original_sd:>12} "
        f"{fmean(rewritten):>13.6f} {rewritten_sd:>12} {delta:>13.6f} "
        f"{null_sd:>10.6f} {scaled_delta:>12}"
    )


def required_observations(
    analysis: TTestPower, effect: float, alpha: float, target: float
) -> int | None:
    def power_at(observations: int) -> float:
        power = analysis.power(effect, observations, alpha)
        if math.isfinite(power):
            return power
        # Squaring the t statistic gives the equivalent noncentral F test.
        df = observations - 1
        return ncf.sf(f.isf(alpha, 1, df), 1, df, effect * effect * observations)

    # Statsmodels evaluates sample sizes as floats. Search within the exact integer range.
    lower, upper = 1, 2
    while power_at(upper) < target and upper < 2**53:
        lower, upper = upper, upper * 2
    if not power_at(upper) >= target:
        return None
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if power_at(middle) >= target:
            upper = middle
        else:
            lower = middle
    return upper


def report_power(
    deltas: list[float], mean_delta: float, sentences_per_observation: int, alpha: float
) -> None:
    click.echo(f"\nPower analysis (two-sided paired t-test, alpha = {alpha})")
    if len(deltas) < 2:
        click.echo("Required sentence counts are unavailable with fewer than two score differences.")
        return

    delta_sd = stdev(deltas)
    click.echo(f"SD of paired differences = {delta_sd:.6f}")
    if delta_sd == 0:
        click.echo("Required sentence counts are unavailable with zero variance in paired differences.")
        return

    effect = mean_delta / delta_sd
    click.echo(f"Standardized paired effect (d_z) = {effect:+.6f}")
    if effect == 0:
        click.echo("A zero mean difference has no finite sample size for these power targets.")
        return

    magnitude = abs(effect)
    analysis = TTestPower()
    show_pairs = sentences_per_observation == 2
    header = f"{'Target power':<14} {'Required sentences':>18}"
    if show_pairs:
        header += f" {'Required pairs':>16}"
    click.echo(header)
    for target in (0.80, 0.90, 0.95, 0.99):
        observations = required_observations(analysis, magnitude, alpha, target)
        sentences = observations * sentences_per_observation if observations is not None else "n/a"
        row = f"{target:<14.0%} {sentences:>18}"
        if show_pairs:
            row += f" {observations if observations is not None else 'n/a':>16}"
        click.echo(row)


@dataclass
class Selection:
    label: str
    indexes: list[int]
    original_scores: list[float]
    rewritten_scores: list[float]
    null_sd: float


def select_ordinary(sentences: list[Sentence], dimensions: int) -> Selection:
    indexes = []
    original_scores = []
    rewritten_scores = []
    for sentence in sentences:
        scores = [math.sumprod(vector, sentence.direction) for vector in sentence.candidates]
        selected = max(range(len(scores)), key=scores.__getitem__)
        indexes.append(selected)
        original_scores.append(math.sumprod(sentence.original, sentence.direction))
        rewritten_scores.append(scores[selected])
    return Selection(
        "Sentence / ordinary", indexes, original_scores, rewritten_scores, 1 / math.sqrt(dimensions)
    )


def select_contrastive(sentences: list[Sentence], dimensions: int) -> Selection:
    indexes = []
    original_scores = []
    rewritten_scores = []
    null_variances = []
    for first, second in batched(sentences, 2):
        direction = difference(first.direction, second.direction)
        original_difference = difference(first.original, second.original)
        # The pair objective is separable into a maximum and a minimum projection.
        first_scores = [math.sumprod(vector, direction) for vector in first.candidates]
        second_scores = [math.sumprod(vector, direction) for vector in second.candidates]
        best_first = max(range(len(first_scores)), key=first_scores.__getitem__)
        best_second = min(range(len(second_scores)), key=second_scores.__getitem__)
        indexes.extend((best_first, best_second))
        original_scores.append(math.sumprod(original_difference, direction))
        rewritten_scores.append(first_scores[best_first] - second_scores[best_second])
        null_variances.append(contrast_null_variance(original_difference, dimensions))
    null_sd = math.sqrt(fmean(null_variances)) if null_variances else 0.0
    return Selection("Contrast pair / contrastive", indexes, original_scores, rewritten_scores, null_sd)


def report(selection: Selection, unpaired: bool, sentences_per_observation: int, alpha: float) -> None:
    if selection.original_scores:
        deltas = [
            new - old
            for old, new in zip(selection.original_scores, selection.rewritten_scores, strict=True)
        ]
        mean_delta = fmean(deltas)
        click.echo("Theoretical original mean = 0.")
        click.echo(
            f"{'Score / selection':<33} {'Count':>6} {'Original mean':>13} {'Original SD':>12} "
            f"{'Rewrite mean':>13} {'Rewrite SD':>12} {'Mean delta':>13} "
            f"{'Null SD':>10} {'Delta / SD':>12}"
        )
        report_row(
            selection.label, selection.original_scores, selection.rewritten_scores,
            selection.null_sd, mean_delta,
        )
        report_power(deltas, mean_delta, sentences_per_observation, alpha)
    else:
        click.echo("No complete sentence pairs to score.")
    if unpaired:
        click.echo("The final unpaired sentence was copied unchanged.")


def read_sentences(text_file: Path, language: str) -> tuple[str, list[TextSpan]]:
    try:
        with text_file.open(encoding="utf-8-sig", newline="") as source:
            text = source.read()
    except (OSError, UnicodeError) as exc:
        raise click.ClickException(f"Could not read {text_file}: {exc}") from exc
    try:
        segmenter = pysbd.Segmenter(language=language, char_span=True)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--language") from exc
    spans = [span for span in segmenter.segment(text) if span.sent.strip()]
    if not spans:
        raise click.ClickException("The input contains no sentences.")
    return text, spans


def read_api_key(api_key_file: Path | None) -> str | None:
    if api_key_file is None:
        return None
    try:
        api_key = api_key_file.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise click.BadParameter(
            "Could not read the key file as UTF-8.", param_hint="--api-key"
        ) from exc
    if not api_key:
        raise click.BadParameter("The key file is empty.", param_hint="--api-key")
    return api_key


def validate_alpha(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    if not 0 < value < 1:
        raise click.BadParameter("Must be strictly between 0 and 1.")
    return value


def text_options(command):
    """Options needed to score a text with the same settings in either command."""
    options = (
        click.argument("text_file", type=click.Path(exists=True, dir_okay=False, path_type=Path)),
        click.option(
            "-m", "--method", type=click.Choice(["ordinary", "contrastive"]),
            default="contrastive", show_default=True, help="Watermark scoring method.",
        ),
        click.option(
            "-k", "--api-key", "api_key_file",
            type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
            metavar="FILE",
            help="Read the OpenAI API key from FILE. Defaults to OPENAI_API_KEY.",
        ),
        click.option(
            "-e", "--embedding-model", default=DEFAULT_EMBEDDING_MODEL, show_default=True,
            help="Embedding model that supports the dimensions parameter.",
        ),
        click.option("--no-batch", is_flag=True, help="Use immediate requests instead of the Batch API."),
        click.option(
            "-d", "--dimensions", type=click.IntRange(min=1), default=128, show_default=True,
            help="Dimension of the embeddings and random vectors.",
        ),
        click.option(
            "-l", "--language", default="en", show_default=True,
            help="PySBD sentence segmentation language code.",
        ),
        click.option(
            "-s", "--seed", type=int, default=42, show_default=True, help="Seed for the random vectors.",
        ),
        click.option(
            "-a", "--alpha", type=float, default=0.05, show_default=True, callback=validate_alpha,
            help="Significance level for power analysis or detection.",
        ),
    )
    for option in reversed(options):
        command = option(command)
    return command


@click.group()
def main() -> None:
    """Embed or detect a watermark in a UTF-8 text file."""


@main.command()
@text_options
@click.option(
    "-o", "--output-file", type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default="watermarked.txt", show_default=True, help="Write the selected paraphrases to FILE.",
    metavar="FILE",
)
@click.option(
    "-p", "--paraphrase-model",
    default=DEFAULT_MODEL, show_default=True,
    help="Paraphrase model with Structured Outputs support.",
)
@click.option(
    "-c", "--candidates", type=click.IntRange(min=1), default=10, show_default=True,
    help="Number of paraphrases per sentence.",
)
def embed(
    text_file: Path,
    method: str,
    output_file: Path,
    api_key_file: Path | None,
    paraphrase_model: str,
    embedding_model: str,
    candidates: int,
    dimensions: int,
    language: str,
    seed: int,
    alpha: float,
    no_batch: bool,
) -> None:
    """Watermark TEXT_FILE and report the change in scores."""
    text, spans = read_sentences(text_file, language)
    unpaired = method == "contrastive" and len(spans) % 2 == 1
    if unpaired:
        spans.pop()
    sentences = [span.sent.strip() for span in spans]
    api_key = read_api_key(api_key_file)

    try:
        if output_file.exists() and any(
            output_file.samefile(path) for path in (text_file, api_key_file) if path is not None
        ):
            raise click.BadParameter(
                "Choose an output file distinct from the input and API key files.",
                param_hint="--output-file",
            )
    except OSError as exc:
        raise click.ClickException(f"Could not check output file {output_file}: {exc}") from exc

    rng = random.Random(seed)
    embedded = []
    paraphrases = []
    try:
        if sentences:
            with OpenAI(api_key=api_key) as client:
                paraphrases = generate_paraphrases(
                    client, sentences, paraphrase_model, candidates, no_batch=no_batch
                )
                texts = [
                    text
                    for sentence, rewrites in zip(sentences, paraphrases, strict=True)
                    for text in (sentence, *rewrites)
                ]
                vectors = embed_vectors(client, texts, embedding_model, dimensions, no_batch=no_batch)
                for original, *alternatives in batched(vectors, candidates + 1):
                    embedded.append(Sentence(original, alternatives, random_direction(rng, dimensions)))
    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    select = select_ordinary if method == "ordinary" else select_contrastive
    selection = select(embedded, dimensions)
    try:
        with click.open_file(output_file.absolute(), "wb", atomic=True) as destination:
            cursor = 0
            for span, rewrites, selected in zip(spans, paraphrases, selection.indexes, strict=True):
                start = span.end - len(span.sent.lstrip())
                destination.write(text[cursor:start].encode("utf-8"))
                destination.write(rewrites[selected].encode("utf-8"))
                cursor = span.start + len(span.sent.rstrip())
            destination.write(text[cursor:].encode("utf-8"))
    except OSError as exc:
        raise click.ClickException(f"Could not write {output_file}: {exc}") from exc

    report(selection, unpaired, 1 if method == "ordinary" else 2, alpha)


@main.command()
@text_options
def detect(
    text_file: Path,
    method: str,
    api_key_file: Path | None,
    embedding_model: str,
    dimensions: int,
    language: str,
    seed: int,
    alpha: float,
    no_batch: bool,
) -> None:
    """Measure watermark alignment in TEXT_FILE."""
    _, spans = read_sentences(text_file, language)
    unpaired = method == "contrastive" and len(spans) % 2 == 1
    if unpaired:
        spans.pop()
    if not spans:
        click.echo("No complete sentence pairs to score.")
        return

    sentences = [span.sent.strip() for span in spans]
    api_key = read_api_key(api_key_file)
    try:
        with OpenAI(api_key=api_key) as client:
            vectors = embed_vectors(client, sentences, embedding_model, dimensions, no_batch=no_batch)
    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    rng = random.Random(seed)
    directions = (random_direction(rng, dimensions) for _ in sentences)
    if method == "ordinary":
        scores = [
            math.sumprod(vector, direction)
            for vector, direction in zip(vectors, directions, strict=True)
        ]
        null_variance = 1 / dimensions
    else:
        scores = []
        null_variances = []
        for (first, second), (r_first, r_second) in zip(
            batched(vectors, 2), batched(directions, 2), strict=True
        ):
            embedding_difference = difference(first, second)
            scores.append(math.sumprod(embedding_difference, difference(r_first, r_second)))
            null_variances.append(contrast_null_variance(embedding_difference, dimensions))
        null_variance = fmean(null_variances)

    mean = fmean(scores)
    sample_sd = f"{stdev(scores):.6f}" if len(scores) > 1 else "n/a"
    null_mean_sd = math.sqrt(null_variance / len(scores))
    unit_label = "sentence" if method == "ordinary" else "pair"
    click.echo(f"Method = {method}, seed = {seed}")
    click.echo(f"Scored {unit_label} count = {len(scores)}")
    click.echo(f"Mean score = {mean:.6f}")
    click.echo(f"Sample score SD = {sample_sd}")
    click.echo("Null mean score = 0")
    click.echo(f"Null SD of the mean = {null_mean_sd:.6f}")
    click.echo(f"Alpha = {alpha}")
    if null_mean_sd:
        z_score = mean / null_mean_sd
        p_value = 0.5 * math.erfc(z_score / math.sqrt(2))
        click.echo(f"Z-score = {z_score:+.6f}")
        click.echo(f"One-sided p-value (normal approximation) = {p_value:.6g}")
        click.echo(f"Reject the null hypothesis = {'yes' if p_value <= alpha else 'no'}")
    else:
        click.echo("Z-score and p-value are unavailable with zero null variance.")
    if unpaired:
        click.echo("The final unpaired sentence was excluded from detection.")
