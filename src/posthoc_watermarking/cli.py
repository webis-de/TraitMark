# Copyright 2026 Janek Bevendorff
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import random
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from heapq import nlargest
from itertools import batched, chain, islice
from pathlib import Path
from statistics import fmean, stdev

import click
import pysbd
from openai import APIStatusError, DefaultHttpxClient, OpenAI, OpenAIError
from pysbd.utils import TextSpan
from scipy.stats import f, ncf, t
from statsmodels.stats.power import TTestPower, normal_sample_size_one_tail
from tqdm import tqdm

from .batches import BatchRequest, ContentRejected, MAX_CONTENT_ATTEMPTS, is_content_rejection, run_batches
from .detection import detection_statistics, render_detection
from .document_batches import confirm_overwrite, register_many_commands
from .lsh import SemanticLSH, metadata as lsh_metadata
from .paraphrasing import generate_paraphrases

DEFAULT_MODEL = 'gpt-6-luna'
DEFAULT_EMBEDDING_MODEL = 'text-embedding-3-small'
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
        raise ValueError('Cannot normalize a zero or non-finite vector.')
    return tuple(value / norm for value in vector)


def difference(left: Vector, right: Vector) -> Vector:
    return tuple(a - b for a, b in zip(left, right, strict=True))


def random_direction(rng: random.Random, dimensions: int) -> Vector:
    return unit([rng.gauss(0, 1) for _ in range(dimensions)])


def contrast_null_variance(embedding_difference: Vector, dimensions: int) -> float:
    return 2 * math.sumprod(embedding_difference, embedding_difference) / dimensions


def embed_vectors(
        client: OpenAI, texts: Sequence[str], model: str, dimensions: int, *, no_batch: bool = False
) -> list[Vector | None]:
    requests = (
        BatchRequest(
            f'embeddings-{index}',
            {'model': model, 'input': inputs, 'dimensions': dimensions, 'encoding_format': 'float'},
            input_count=len(inputs),
        )
        for index, inputs in enumerate(batched(texts, EMBEDDING_BATCH_SIZE), start=1)
    )

    def parse_embeddings(body: dict, input_count: int) -> list[Vector | None]:
        if is_content_rejection(body):
            raise ContentRejected()
        items = sorted(body['data'], key=lambda item: item['index'])
        if [item['index'] for item in items] != list(range(input_count)):
            raise ValueError('Embedding response did not contain one vector per input.')
        if any(len(item['embedding']) != dimensions for item in items):
            raise ValueError(f'Expected embeddings with {dimensions} dimensions.')
        return [unit(item['embedding']) for item in items]

    def immediate(request: BatchRequest, attempted: int = 0) -> list[Vector | None]:
        if attempted and request.input_count > 1:
            # Isolate inputs from a rejected request while keeping their original positions.
            return [
                immediate(BatchRequest(f'{request.custom_id}/{index}', {**request.body, 'input': (text,)}),
                          attempted)[0]
                for index, text in enumerate(request.body['input'], start=1)
            ]
        for attempt in range(attempted + 1, MAX_CONTENT_ATTEMPTS + 1):
            try:
                response = client.embeddings.create(**request.body)
                return parse_embeddings(response.model_dump(), request.input_count)
            except ContentRejected:
                pass
            except APIStatusError as exc:
                if not is_content_rejection(exc):
                    raise ValueError(f'Embedding request {request.custom_id}: {exc}') from exc
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Embedding request {request.custom_id}: {exc}') from exc
            if request.input_count > 1:
                return immediate(request, attempt)
        click.echo(f'Embedding request {request.custom_id}: provider declined the content. '
                   f'Skipping after {MAX_CONTENT_ATTEMPTS} attempts.', err=True)
        return [None]

    def recover(request: BatchRequest, failure: ValueError) -> list[Vector | None]:
        if not isinstance(failure, ContentRejected):
            raise failure
        return immediate(request, attempted=1)

    if not no_batch:
        results = run_batches(client, '/v1/embeddings', 'Embedding', requests, parse_embeddings, recover=recover)
        return list(chain.from_iterable(results))

    vectors = []
    with tqdm(total=len(texts), desc='Embedding', unit='text') as progress:
        for request in requests:
            vectors.extend(immediate(request))
            progress.update(request.input_count)
    return vectors


def report_row(
        label: str, original: list[float], rewritten: list[float], null_sd: float, delta: float
) -> None:
    original_sd = f'{stdev(original):.6f}' if len(original) > 1 else 'n/a'
    rewritten_sd = f'{stdev(rewritten):.6f}' if len(rewritten) > 1 else 'n/a'
    scaled_delta = f'{delta / null_sd:+.6f}' if null_sd else 'n/a'
    click.echo(
        f'{label:<33} {len(original):>6} {fmean(original):>13.6f} {original_sd:>12} '
        f'{fmean(rewritten):>13.6f} {rewritten_sd:>12} {delta:>13.6f} '
        f'{null_sd:>10.6f} {scaled_delta:>12}'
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
    while power_at(upper) < target and upper < 2 ** 53:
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


def report_power_table(
        required_count: Callable[[float], int | None], sentences_per_observation: int
) -> None:
    show_pairs = sentences_per_observation == 2
    header = f'{'Target power':<14} {'Required sentences':>18}'
    if show_pairs:
        header += f' {'Required pairs':>16}'
    click.echo(header)
    for target in (0.80, 0.90, 0.95, 0.99):
        observations = required_count(target)
        sentences = observations * sentences_per_observation if observations is not None else 'n/a'
        row = f'{target:<14.0%} {sentences:>18}'
        if show_pairs:
            row += f' {observations if observations is not None else 'n/a':>16}'
        click.echo(row)


def report_paired_power(
        deltas: list[float], mean_delta: float, sentences_per_observation: int, alpha: float
) -> None:
    click.echo(f'\nPaired improvement power (original vs. rewrite, two-sided t-test, alpha = {alpha})')
    if len(deltas) < 2:
        click.echo('Required sentence counts are unavailable with fewer than two score differences.')
        return

    delta_sd = stdev(deltas)
    click.echo(f'SD of paired differences = {delta_sd:.6f}')
    if delta_sd == 0:
        click.echo('Required sentence counts are unavailable with zero variance in paired differences.')
        return

    effect = mean_delta / delta_sd
    click.echo(f'Standardized paired effect (d_z) = {effect:+.6f}')
    if effect == 0:
        click.echo('A zero mean difference has no finite sample size for these power targets.')
        return

    magnitude = abs(effect)
    analysis = TTestPower()
    report_power_table(
        lambda target: required_observations(analysis, magnitude, alpha, target),
        sentences_per_observation,
    )


def report_detection_power(
        scores: list[float], null_sd: float, sentences_per_observation: int, alpha: float,
        two_sided: bool = True,
) -> None:
    alternative = 'two-sided' if two_sided else 'one-sided'
    click.echo(f'\nBlind detection power (rewrite vs. zero, {alternative} z-test, alpha = {alpha})')
    if len(scores) < 2 or not null_sd:
        click.echo('Required sentence counts need at least two scores and positive null variance.')
        return

    mean = fmean(scores)
    observed_sd = stdev(scores)
    if (mean == 0 if two_sided else mean <= 0) or not observed_sd:
        direction = 'nonzero' if two_sided else 'positive'
        click.echo(f'Required sentence counts need a {direction} mean rewrite score and positive score variance.')
        return

    click.echo(f'Null SD per detection score = {null_sd:.6f}')

    def required_count(target: float) -> int | None:
        # For two-sided detection, planning for the signal's tail alone is conservative.
        estimate = normal_sample_size_one_tail(
            diff=abs(mean) if two_sided else mean, power=target, alpha=alpha / 2 if two_sided else alpha,
            std_null=null_sd, std_alternative=observed_sd
        )
        return max(1, math.ceil(estimate)) if math.isfinite(estimate) else None

    report_power_table(required_count, sentences_per_observation)


@dataclass
class Selection:
    label: str
    indexes: list[int]
    original_scores: list[float]
    rewritten_scores: list[float]
    null_sd: float
    rewrite_null_sd: float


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
    null_sd = 1 / math.sqrt(dimensions)
    return Selection('Sentence / ordinary', indexes, original_scores, rewritten_scores, null_sd, null_sd)


def contrast_pair_score(
        first: Vector, second: Vector, direction: Vector, dimensions: int,
) -> tuple[float, float]:
    delta = difference(first, second)
    return math.sumprod(delta, direction), contrast_null_variance(delta, dimensions)


def select_contrastive(sentences: list[Sentence], dimensions: int, beams: int = 1) -> Selection:
    if beams < 1:
        raise ValueError('Beam count must be positive.')
    indexes, original_scores, rewritten_scores = [], [], []
    null_variances, rewrite_null_variances = [], []
    for first, second in batched(sentences, 2):
        direction = difference(first.direction, second.direction)
        # The pair objective adds the first projection and subtracts the second.
        best_first = max(range(len(first.candidates)),
                         key=lambda i: math.sumprod(first.candidates[i], direction))
        best_second = min(range(len(second.candidates)),
                          key=lambda i: math.sumprod(second.candidates[i], direction))
        indexes.extend((best_first, best_second))
        score, variance = contrast_pair_score(first.original, second.original, direction, dimensions)
        original_scores.append(score)
        null_variances.append(variance)
        score, variance = contrast_pair_score(first.candidates[best_first], second.candidates[best_second],
                                              direction, dimensions)
        rewritten_scores.append(score)
        rewrite_null_variances.append(variance)
    null_sd = math.sqrt(fmean(null_variances)) if null_variances else 0.
    rewrite_null_sd = math.sqrt(fmean(rewrite_null_variances)) if rewrite_null_variances else 0.
    selection = Selection('Contrast pair / contrastive', indexes, original_scores, rewritten_scores,
                          null_sd, rewrite_null_sd)
    if beams == 1 or not sentences:
        return selection

    def strength(path):
        total, variance, _ = path
        return total / math.sqrt(variance) if variance else -math.inf

    paths = [(0., 0., ())]
    for first, second in batched(sentences, 2):
        direction = difference(first.direction, second.direction)
        options = []
        for a, first_vector in enumerate(first.candidates):
            for b, second_vector in enumerate(second.candidates):
                score, variance = contrast_pair_score(first_vector, second_vector, direction, dimensions)
                options.append((a, b, score, variance))
        paths = nlargest(beams, (
            (total + score, variance + pair_variance, (*indexes, a, b))
            for total, variance, indexes in paths
            for a, b, score, pair_variance in options
        ), key=strength)

    # Pruning is approximate. Always retain the raw-score optimum.
    baseline = (sum(selection.rewritten_scores), sum(rewrite_null_variances), tuple(selection.indexes))
    _, _, best = max([baseline, *paths], key=strength)
    selection.indexes = list(best)
    scores, variances = [], []
    for (first, second), (a, b) in zip(batched(sentences, 2), batched(best, 2), strict=True):
        direction = difference(first.direction, second.direction)
        score, variance = contrast_pair_score(first.candidates[a], second.candidates[b], direction, dimensions)
        scores.append(score)
        variances.append(variance)
    selection.rewritten_scores = scores
    selection.rewrite_null_sd = math.sqrt(fmean(variances))
    return selection


def report_detection(
        scores: list[float], null_sd: float, method: str, seed: int, alpha: float, two_sided: bool = True,
) -> dict:
    statistics = detection_statistics(scores, null_sd, method, seed, alpha, two_sided=two_sided)
    click.echo(render_detection(statistics), nl=False)
    return statistics


def report_paired_test(deltas: list[float], mean_delta: float, alpha: float) -> dict:
    statistics = {
        'count': len(deltas), 'mean_delta': mean_delta if deltas else None,
        'delta_sd': stdev(deltas) if len(deltas) > 1 else None,
        'd_z': None, 't_statistic': None, 'p_value': None, 'rejected': None,
    }
    if len(deltas) < 2:
        click.echo('Paired t-test requires at least two score differences.')
        return statistics
    delta_sd = stdev(deltas)
    if not delta_sd:
        click.echo('Paired t-test is unavailable with zero variance in paired differences.')
        return statistics

    degrees_of_freedom = len(deltas) - 1
    statistic = mean_delta / (delta_sd / math.sqrt(len(deltas)))
    p_value = 2 * t.sf(abs(statistic), degrees_of_freedom)
    statistics.update(d_z=mean_delta / delta_sd, t_statistic=statistic,
                      p_value=float(p_value), rejected=bool(p_value <= alpha))
    click.echo(f'T-statistic = {statistic:+.6f} (df = {degrees_of_freedom})')
    click.echo(f'Two-sided p-value = {p_value:.6g}')
    click.echo(f'Reject equal mean scores = {'yes' if p_value <= alpha else 'no'}')
    return statistics


def report_embedding(selection: Selection, unpaired: bool, method: str, seed: int, alpha: float,
                     two_sided: bool = True, skipped: int = 0, *, lsh: bool = False,
                     lsh_bits: int = 3, lsh_margin: float = .02) -> dict:
    statistics = {
        'blind_detection': detection_statistics([], 0., method, seed, alpha, two_sided=two_sided),
        'paired_comparison': None, 'original_mean': None, 'rewritten_mean': None,
        'unpaired_sentence_copied': unpaired,
    }
    if selection.original_scores:
        statistics.update(original_mean=fmean(selection.original_scores),
                          rewritten_mean=fmean(selection.rewritten_scores))
        sentences_per_observation = 1 if method == 'ordinary' else 2

        deltas = [
            new - old
            for old, new in zip(selection.original_scores, selection.rewritten_scores, strict=True)
        ]
        mean_delta = fmean(deltas)
        paired_description = ('descriptive; dependent LSH scores' if lsh
                              else f'two-sided paired t-test, alpha = {alpha}')
        click.echo(f'\nPaired comparison (rewrite vs. original, {paired_description})')
        click.echo(
            f'{'Score / selection':<33} {'Count':>6} {'Original mean':>13} {'Original SD':>12} '
            f'{'Rewrite mean':>13} {'Rewrite SD':>12} {'Mean delta':>13} '
            f'{'Null SD':>10} {'Delta / SD':>12}'
        )
        report_row(
            selection.label, selection.original_scores, selection.rewritten_scores,
            selection.null_sd, mean_delta,
        )
        if lsh:
            statistics['paired_comparison'] = {
                'count': len(deltas), 'mean_delta': mean_delta,
                'delta_sd': stdev(deltas) if len(deltas) > 1 else None,
                'd_z': None, 't_statistic': None, 'p_value': None, 'rejected': None,
            }
            click.echo('Paired t-test and power estimates are unavailable for dependent LSH scores.')
        else:
            statistics['paired_comparison'] = report_paired_test(deltas, mean_delta, alpha)
            report_paired_power(deltas, mean_delta, sentences_per_observation, alpha)
        alternative = 'two-sided' if two_sided else 'one-sided'
        click.echo(f'\nBlind detection (rewrite vs. theoretical null, {alternative} one-sample z-test)')
        if lsh:
            statistics['blind_detection'] = detection_statistics(
                selection.rewritten_scores, selection.rewrite_null_sd, method, seed, alpha, two_sided=two_sided,
            )
            statistics['blind_detection'].update(lsh_metadata(lsh_bits, lsh_margin, method))
            click.echo(render_detection(statistics['blind_detection']), nl=False)
            click.echo('Blind power estimates are unavailable for dependent LSH scores.')
        else:
            statistics['blind_detection'] = report_detection(
                selection.rewritten_scores, selection.rewrite_null_sd, method, seed, alpha, two_sided=two_sided,
            )
            report_detection_power(
                selection.rewritten_scores, selection.rewrite_null_sd, sentences_per_observation, alpha,
                two_sided=two_sided,
            )
    elif not skipped:
        click.echo('No complete sentence pairs to score.')
    if skipped:
        unit_label = 'sentence' if method == 'ordinary' else 'adjacent pair' if lsh else 'pair'
        statistics['blind_detection']['unavailable_score_count'] = skipped
        click.echo(f'Unavailable embeddings left {skipped} {unit_label} score(s) uncounted.')
    if unpaired:
        click.echo('The final unpaired sentence was copied unchanged.')
    if lsh:
        statistics['blind_detection'].update(lsh_metadata(lsh_bits, lsh_margin, method))
    return statistics


def sentence_spans(segmenter: pysbd.Segmenter, text: str) -> list[TextSpan]:
    return [span for span in segmenter.segment(text) if span.sent.strip()]


def sentence_bounds(span: TextSpan) -> tuple[int, int]:
    return span.end - len(span.sent.lstrip()), span.start + len(span.sent.rstrip())


def render_rewrites(
        text: str, spans: list[TextSpan], rewrites: list[str]
) -> tuple[str, list[tuple[int, int]]]:
    parts = []
    bounds = []
    cursor = offset = 0
    for span, rewrite in zip(spans, rewrites, strict=True):
        start, end = sentence_bounds(span)
        separator = text[cursor:start]
        parts.extend((separator, rewrite))
        offset += len(separator)
        bounds.append((offset, offset + len(rewrite)))
        offset += len(rewrite)
        cursor = end
    parts.append(text[cursor:])
    return ''.join(parts), bounds


def reselect_boundary_rewrites(
        changed: list[int], expected: list[tuple[int, int]], actual: list[tuple[int, int]],
) -> set[int]:
    mismatched = set(expected) - set(actual)
    indexes_to_reselect = {index for index in changed if expected[index] in mismatched}
    if not indexes_to_reselect:
        # If only unchanged sentences lost their boundaries, try the closest rewrites on either side.
        for index, bounds in enumerate(expected):
            if bounds in mismatched:
                neighbor = bisect_left(changed, index)
                indexes_to_reselect.update(changed[max(0, neighbor - 1):neighbor + 1])
    return indexes_to_reselect


def observation_count(sentence_count: int, method: str, lsh: bool) -> int:
    if method == 'ordinary':
        return sentence_count
    return max(0, sentence_count - 1) if lsh else sentence_count // 2


def choose_rewrites(
        text: str, spans: list[TextSpan], embedded: list[Sentence | None], paraphrases: list[list[str]],
        method: str, dimensions: int, language: str, two_sided: bool = True,
        beams: int = 16,
) -> tuple[str, Selection]:
    if two_sided:
        choices = []
        for sign in (1, -1):
            # One sign for the whole document: each branch filters its own candidate copies.
            branch = [Sentence(item.original, list(item.candidates), tuple(sign * value for value in item.direction))
                      if item is not None else None for item in embedded]
            rendered, selection = choose_rewrites(
                text, spans, branch, [list(items) for items in paraphrases], method, dimensions, language,
                two_sided=False, beams=beams,
            )
            selection.original_scores = [sign * value for value in selection.original_scores]
            selection.rewritten_scores = [sign * value for value in selection.rewritten_scores]
            choices.append((rendered, selection))

        def strength(choice):
            selection = choice[1]
            if not selection.rewritten_scores or not selection.rewrite_null_sd:
                return -math.inf
            return abs(fmean(selection.rewritten_scores)) / selection.rewrite_null_sd

        return max(choices, key=strength)
    segmenter = pysbd.Segmenter(language=language, char_span=True)
    originals = [span.sent.strip() for span in spans]
    available = {index: sentence for index, sentence in enumerate(embedded) if sentence is not None}
    if method != 'ordinary':
        # Skip each incomplete pair in place, keeping the original pairing for later sentences.
        available = {index: sentence for index, sentence in available.items() if (index ^ 1) in available}
    for index in range(len(embedded)):
        if index not in available:
            paraphrases[index] = [originals[index]]
    scored = list(available.values())
    discarded = 0
    while True:
        if method == 'ordinary':
            selection = select_ordinary(scored, dimensions)
        else:
            selection = select_contrastive(scored, dimensions, beams=beams)
        selected = dict(zip(available, selection.indexes, strict=True))
        selection.indexes = [selected.get(index, 0) for index in range(len(embedded))]
        rewrites = [
            candidates[index]
            for candidates, index in zip(paraphrases, selection.indexes, strict=True)
        ]
        changed = [index for index, rewrite in enumerate(rewrites) if rewrite != originals[index]]
        if changed:
            rendered, expected = render_rewrites(text, spans, rewrites + originals[len(rewrites):])
            actual = [sentence_bounds(span) for span in sentence_spans(segmenter, rendered)]
        else:
            # Reuse the source verbatim, even if its segmentation spans overlap.
            rendered, expected, actual = text, [], []
        if actual == expected:
            if discarded:
                click.echo(f'Skipped {discarded} candidates to preserve sentence boundaries.', err=True)
            return rendered, selection

        rewrite_indexes_to_reselect = reselect_boundary_rewrites(changed, expected, actual)
        for index in rewrite_indexes_to_reselect:
            choice = selection.indexes[index]
            paraphrases[index].pop(choice)
            available[index].candidates.pop(choice)
            discarded += 1
            if not paraphrases[index]:
                paraphrases[index].append(originals[index])
                available[index].candidates.append(available[index].original)
        if not rewrite_indexes_to_reselect:
            # Even an extra span can leave every expected boundary present.
            for index in changed:
                paraphrases[index] = [originals[index]]
                available[index].candidates = [available[index].original]
            discarded += len(changed)


def choose_lsh_rewrites(
        text: str, spans: list[TextSpan], embedded: list[Sentence | None], paraphrases: list[list[str]],
        method: str, dimensions: int, language: str, seed: int, bits: int, margin: float, two_sided: bool,
        beams: int = 16,
) -> tuple[str, Selection]:
    hasher = SemanticLSH(seed, dimensions, bits, margin)
    segmenter = pysbd.Segmenter(language=language, char_span=True)
    originals = [span.sent.strip() for span in spans]
    original_vectors = [item.original if item is not None else None for item in embedded]
    original_scores, null_sd = hasher.score(original_vectors, method)
    label = 'Sentence / LSH ordinary' if method == 'ordinary' else 'Adjacent pair / LSH contrastive'
    if any(item is None for item in embedded):
        click.echo('Kept original text because an embedding needed for LSH selection is unavailable.', err=True)
        return text, Selection(label, [-1] * len(embedded), original_scores, original_scores.copy(),
                               null_sd, null_sd)
    choices = []
    for sign in ((1, -1) if two_sided else (1,)):
        texts = [list(items) for items in paraphrases]
        vectors = [list(item.candidates) for item in embedded if item is not None]
        discarded = 0
        while True:
            indexes, chosen, fallback = hasher.select(original_vectors, vectors, method, sign, beams=beams)
            rewrites = [originals[i] if index == -1 else texts[i][index] for i, index in enumerate(indexes)]
            changed = [index for index, rewrite in enumerate(rewrites) if rewrite != originals[index]]
            if changed:
                rendered, expected = render_rewrites(text, spans, rewrites)
                actual = [sentence_bounds(span) for span in sentence_spans(segmenter, rendered)]
            else:
                rendered, expected, actual = text, [], []
            if actual == expected:
                scores, rewrite_sd = hasher.score(chosen, method)
                selection = Selection(label, indexes, original_scores, scores, null_sd, rewrite_sd)
                strength = abs(fmean(scores)) / rewrite_sd if scores and rewrite_sd else -math.inf
                choices.append((strength, rendered, selection, fallback, discarded))
                break
            for i in reselect_boundary_rewrites(changed, expected, actual) or changed:
                texts[i].pop(indexes[i])
                vectors[i].pop(indexes[i])
                discarded += 1
    _, rendered, selection, fallback, discarded = max(choices, key=lambda item: item[0])
    if discarded:
        click.echo(f'Skipped {discarded} candidates to preserve sentence boundaries.', err=True)
    if fallback:
        click.echo(f'Used {fallback} original sentences because no candidates passed the LSH margin.', err=True)
    return rendered, selection


def replenish_candidates(
        client, text, spans, paraphrases, embedded, *, candidates, max_candidate_sets,
        paraphrase_model, embedding_model, dimensions, language, no_batch, n_jobs, thinking_effort,
        hasher=None,
):
    '''Top up only deficient pools, retaining distinct candidates across sets.'''
    segmenter = pysbd.Segmenter(language=language, char_span=True)
    originals = [span.sent.strip() for span in spans]
    boundary_cache = {}

    def usable_count(index):
        usable = set()
        for candidate, vector in zip(paraphrases[index], embedded[index].candidates, strict=True):
            if candidate == originals[index] or candidate in usable or (hasher and not hasher.stable(vector)):
                continue
            key = (index, candidate)
            if key not in boundary_cache:
                rewrites = originals.copy()
                rewrites[index] = candidate
                rendered, expected = render_rewrites(text, spans, rewrites)
                actual = [sentence_bounds(span) for span in sentence_spans(segmenter, rendered)]
                boundary_cache[key] = actual == expected
            if boundary_cache[key]:
                usable.add(candidate)
        return len(usable)

    for round_number in range(2, max_candidate_sets + 1):
        pending = [i for i, item in enumerate(embedded) if item is not None and usable_count(i) < candidates]
        if not pending:
            break
        click.echo(f'Requesting candidate set {round_number}/{max_candidate_sets} '
                   f'for {len(pending)} sentences with too few usable candidates.', err=True)
        extra = generate_paraphrases(
            client, [originals[i] for i in pending], paraphrase_model, candidates,
            no_batch=no_batch, n_jobs=n_jobs, thinking_effort=thinking_effort,
        )
        additions = []
        for index, alternatives in zip(pending, extra, strict=True):
            seen = {originals[index], *paraphrases[index]}
            for candidate in alternatives:
                if candidate not in seen:
                    seen.add(candidate)
                    additions.append((index, candidate))
        if not additions:
            continue
        vectors = embed_vectors(client, [candidate for _, candidate in additions], embedding_model,
                                dimensions, no_batch=no_batch)
        for (index, candidate), vector in zip(additions, vectors, strict=True):
            if vector is not None:
                paraphrases[index].append(candidate)
                embedded[index].candidates.append(vector)


def read_sentences(text_file: Path, language: str) -> tuple[str, list[TextSpan]]:
    try:
        with text_file.open(encoding='utf-8-sig', newline='') as source:
            text = source.read()
    except (OSError, UnicodeError) as exc:
        raise click.ClickException(f'Could not read {text_file}: {exc}') from exc
    try:
        segmenter = pysbd.Segmenter(language=language, char_span=True)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint='--language') from exc
    spans = sentence_spans(segmenter, text)
    if not spans:
        raise click.ClickException('The input contains no sentences.')
    return text, spans


def read_api_key(api_key_file: Path | None) -> str | None:
    if api_key_file is None:
        return None
    try:
        api_key = api_key_file.read_text(encoding='utf-8-sig').strip()
    except (OSError, UnicodeError) as exc:
        raise click.BadParameter(
            'Could not read the key file as UTF-8.', param_hint='--api-key'
        ) from exc
    if not api_key:
        raise click.BadParameter('The key file is empty.', param_hint='--api-key')
    return api_key


def api_client(api_key: str | None, endpoint: str | None) -> OpenAI:
    key = api_key or os.environ.get('OPENAI_API_KEY')
    if endpoint and not key:
        # The SDK requires a credential: remove its header before sending requests.
        def remove_authorization(request):
            request.headers.pop('Authorization', None)

        return OpenAI(
            api_key='not-needed', base_url=endpoint,
            http_client=DefaultHttpxClient(event_hooks={'request': [remove_authorization]}),
        )
    return OpenAI(api_key=key, base_url=endpoint)


def validate_alpha(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    if not 0 < value < 1:
        raise click.BadParameter('Must be strictly between 0 and 1.')
    return value


def validate_lsh_margin(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    if not 0 <= value <= 1:
        raise click.BadParameter('Must be a finite value between 0 and 1.')
    return value


def text_options(command):
    '''Options needed to score a text with the same settings in either command.'''
    options = (
        click.argument('text_file', type=click.Path(exists=True, dir_okay=False, path_type=Path)),
        click.option('-m', '--method', type=click.Choice(['ordinary', 'contrastive']),
                     default='contrastive', show_default=True, help='Watermark scoring method.'),
        click.option('-k', '--api-key', 'api_key_file',
                     type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
                     metavar='FILE', help='Read the OpenAI API key from FILE. Defaults to OPENAI_API_KEY.'),
        click.option('--endpoint', help='API base URL. Defaults to OPENAI_BASE_URL or the OpenAI endpoint.'),
        click.option('-e', '--embedding-model', default=DEFAULT_EMBEDDING_MODEL, show_default=True,
                     help='Embedding model that supports the dimensions parameter.'),
        click.option('--one-sided', 'two_sided', is_flag=True, flag_value=False, default=True,
                     help='Embed in the positive direction and use one-sided blind detection '
                          '(default: two-sided).'),
        click.option('--lsh', is_flag=True,
                     help='Use previous-sentence semantic hashes for local seed synchronization.'),
        click.option('--lsh-bits', type=click.IntRange(1, 64), default=3, show_default=True,
                     help='Number of semantic hash hyperplanes with --lsh.'),
        click.option('--lsh-margin', type=click.FloatRange(0., 1.), default=.02, show_default=True,
                     callback=validate_lsh_margin,
                     help='Minimum absolute cosine to hash hyperplanes for rewrite candidates with --lsh.'),
        click.option('--no-batch', is_flag=True, help='Use immediate requests instead of the Batch API.'),
        click.option('-y', '--yes', is_flag=True, help='Overwrite existing output files without asking.'),
        click.option('-d', '--dimensions', type=click.IntRange(min=1), default=128, show_default=True,
                     help='Dimension of the embeddings and random vectors.'),
        click.option('-l', '--language', default='en', show_default=True,
                     help='PySBD sentence segmentation language code.'),
        click.option('-s', '--seed', type=int, default=42, show_default=True,
                     help='Seed for the random vectors.'),
        click.option('-a', '--alpha', type=float, default=0.01, show_default=True, callback=validate_alpha,
                     help='Significance level for power analysis or detection.'),
    )
    for option in reversed(options):
        command = option(command)
    return command


@click.group()
def main() -> None:
    '''Embed or detect a watermark in a UTF-8 text file.'''


@main.command()
@text_options
@click.option('-o', '--output-file', type=click.Path(dir_okay=False, writable=True, path_type=Path),
              default='watermarked.txt', show_default=True, help='Write the selected paraphrases to FILE.',
              metavar='FILE')
@click.option('-p', '--paraphrase-model', default=DEFAULT_MODEL, show_default=True,
              help='Paraphrase model with Structured Outputs support.')
@click.option('-c', '--candidates', type=click.IntRange(min=1), default=10, show_default=True,
              help='Number of paraphrases per sentence.')
@click.option('--max-candidate-sets', type=click.IntRange(min=1), default=1, show_default=True,
              help='Maximum candidate sets per sentence.')
@click.option('--beams', type=click.IntRange(min=1), default=5, show_default=True,
              help='Candidate sequences retained during contrastive or LSH embedding.')
@click.option('-j', '--n-jobs', type=click.IntRange(min=1), default=10, show_default=True,
              help='Maximum simultaneous paraphrasing requests with --no-batch.')
@click.option('--thinking-effort', type=click.Choice(['none', 'minimal', 'low', 'medium', 'high', 'xhigh']),
              default='low', show_default=True, help='Paraphrasing reasoning effort.')
def embed(
        text_file: Path,
        method: str,
        output_file: Path,
        api_key_file: Path | None,
        endpoint: str | None,
        paraphrase_model: str,
        embedding_model: str,
        candidates: int,
        max_candidate_sets: int,
        n_jobs: int,
        thinking_effort: str,
        dimensions: int,
        language: str,
        seed: int,
        alpha: float,
        no_batch: bool,
        yes: bool = False,
        two_sided: bool = True,
        lsh: bool = False,
        lsh_bits: int = 3,
        lsh_margin: float = .02,
        beams: int = 16,
) -> dict:
    '''Watermark TEXT_FILE and report the change in scores.'''
    text, spans = read_sentences(text_file, language)
    unpaired = not lsh and method != 'ordinary' and len(spans) % 2 == 1
    scored_spans = spans[:-1] if unpaired else spans
    sentences = [span.sent.strip() for span in scored_spans]
    api_key = read_api_key(api_key_file)

    try:
        if output_file.exists() and any(
                output_file.samefile(path) for path in (text_file, api_key_file) if path is not None
        ):
            raise click.BadParameter(
                'Choose an output file distinct from the input and API key files.',
                param_hint='--output-file',
            )
    except OSError as exc:
        raise click.ClickException(f'Could not check output file {output_file}: {exc}') from exc

    if output_file.exists():
        confirm_overwrite(f'Overwrite {output_file}?', yes)

    rng = random.Random(seed)
    embedded = []
    paraphrases = []
    try:
        if sentences:
            with api_client(api_key, endpoint) as client:
                paraphrases = generate_paraphrases(
                    client, sentences, paraphrase_model, candidates,
                    no_batch=no_batch, n_jobs=n_jobs, thinking_effort=thinking_effort,
                )
                texts = [
                    text
                    for sentence, rewrites in zip(sentences, paraphrases, strict=True)
                    for text in (sentence, *rewrites)
                ]
                vectors = embed_vectors(client, texts, embedding_model, dimensions, no_batch=no_batch)
                remaining_vectors = iter(vectors)
                for index, alternatives in enumerate(paraphrases):
                    original = next(remaining_vectors)
                    direction = (0.,) * dimensions if lsh else random_direction(rng, dimensions)
                    valid = [(candidate, vector) for candidate, vector in zip(
                        alternatives, islice(remaining_vectors, len(alternatives)), strict=True
                    ) if vector is not None]
                    if original is None:
                        embedded.append(None)
                    else:
                        if not valid:
                            valid = [(sentences[index], original)]
                        paraphrases[index] = [candidate for candidate, _ in valid]
                        embedded.append(Sentence(original, [vector for _, vector in valid], direction))
                if max_candidate_sets > 1:
                    replenish_candidates(
                        client, text, spans, paraphrases, embedded,
                        candidates=candidates, max_candidate_sets=max_candidate_sets,
                        paraphrase_model=paraphrase_model, embedding_model=embedding_model,
                        dimensions=dimensions, language=language, no_batch=no_batch, n_jobs=n_jobs,
                        thinking_effort=thinking_effort,
                        hasher=SemanticLSH(seed, dimensions, lsh_bits, lsh_margin) if lsh else None,
                    )
    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if lsh:
        rendered, selection = choose_lsh_rewrites(
            text, spans, embedded, paraphrases, method, dimensions, language,
            seed, lsh_bits, lsh_margin, two_sided, beams=beams,
        )
    else:
        rendered, selection = choose_rewrites(
            text, spans, embedded, paraphrases, method, dimensions, language, two_sided=two_sided,
            beams=beams,
        )
    try:
        with click.open_file(output_file.absolute(), 'wb', atomic=True) as destination:
            destination.write(rendered.encode('utf-8'))
    except OSError as exc:
        raise click.ClickException(f'Could not write {output_file}: {exc}') from exc

    observations = observation_count(len(sentences), method, lsh)
    return report_embedding(selection, unpaired, method, seed, alpha, two_sided=two_sided,
                            skipped=observations - len(selection.original_scores),
                            lsh=lsh, lsh_bits=lsh_bits, lsh_margin=lsh_margin)


@main.command()
@text_options
def detect(
        text_file: Path,
        method: str,
        api_key_file: Path | None,
        endpoint: str | None,
        embedding_model: str,
        dimensions: int,
        language: str,
        seed: int,
        alpha: float,
        no_batch: bool,
        yes: bool = False,
        render: bool = True,
        two_sided: bool = True,
        lsh: bool = False,
        lsh_bits: int = 3,
        lsh_margin: float = .02,
) -> dict:
    '''Measure watermark alignment in TEXT_FILE.'''
    _, spans = read_sentences(text_file, language)
    unpaired = not lsh and method != 'ordinary' and len(spans) % 2 == 1
    if unpaired:
        spans.pop()
    if not spans:
        statistics = detection_statistics([], 0., method, seed, alpha, unpaired, two_sided=two_sided)
        statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
        if render:
            click.echo(render_detection(statistics), nl=False)
        return statistics

    sentences = [span.sent.strip() for span in spans]
    api_key = read_api_key(api_key_file)
    try:
        with api_client(api_key, endpoint) as client:
            vectors = embed_vectors(client, sentences, embedding_model, dimensions, no_batch=no_batch)
    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if lsh:
        scores, null_sd = SemanticLSH(seed, dimensions, lsh_bits, lsh_margin).score(vectors, method)
        statistics = detection_statistics(scores, null_sd, method, seed, alpha, two_sided=two_sided)
        statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
        statistics.update(lsh_metadata(lsh_bits, lsh_margin, method))
        observations = observation_count(len(sentences), method, lsh)
        if len(scores) != observations:
            statistics['unavailable_score_count'] = observations - len(scores)
        if render:
            click.echo(render_detection(statistics), nl=False)
        return statistics
    rng = random.Random(seed)
    directions = (random_direction(rng, dimensions) for _ in sentences)
    if method == 'ordinary':
        scores = [
            math.sumprod(vector, direction)
            for vector, direction in zip(vectors, directions, strict=True)
            if vector is not None
        ]
        null_sd = 1 / math.sqrt(dimensions)
    else:
        scores = []
        null_variances = []
        for (first, second), (r_first, r_second) in zip(
                batched(vectors, 2), batched(directions, 2), strict=True
        ):
            if first is None or second is None:
                continue
            score, variance = contrast_pair_score(first, second, difference(r_first, r_second), dimensions)
            scores.append(score)
            null_variances.append(variance)
        null_sd = math.sqrt(fmean(null_variances)) if null_variances else 0.

    statistics = detection_statistics(scores, null_sd, method, seed, alpha, unpaired, two_sided=two_sided)
    statistics.update(embedding_model=embedding_model, dimensions=dimensions, language=language)
    observations = observation_count(len(sentences), method, lsh)
    if len(scores) != observations:
        statistics['unavailable_score_count'] = observations - len(scores)
    if render:
        click.echo(render_detection(statistics), nl=False)
    return statistics


register_many_commands(main, embed, detect)
