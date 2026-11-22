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
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import nlargest
from itertools import batched
from statistics import fmean

type Vector = Sequence[float]


@dataclass
class Sentence:
    original: Vector
    candidates: list[Vector]
    direction: Vector


def unit(vector: Vector) -> Vector:
    """Normalize a vector to unit length."""

    norm = math.hypot(*vector)
    if norm == 0 or not math.isfinite(norm):
        raise ValueError('Cannot normalize a zero or non-finite vector.')
    return tuple(value / norm for value in vector)


def difference(left: Vector, right: Vector) -> Vector:
    """Subtract one vector from another."""

    return tuple(a - b for a, b in zip(left, right, strict=True))


def random_direction(rng: random.Random, dimensions: int) -> Vector:
    """Generate a random unit key vector."""

    return unit([rng.gauss(0, 1) for _ in range(dimensions)])


def contrast_null_variance(embedding_difference: Vector, dimensions: int) -> float:
    """Calculate the null variance of a contrastive pair score."""

    return 2 * math.sumprod(embedding_difference, embedding_difference) / dimensions


@dataclass
class Selection:
    label: str
    indexes: list[int]
    original_scores: list[float]
    rewritten_scores: list[float]
    null_sd: float
    rewrite_null_sd: float
    boundary_skipped: int = 0
    lsh_margin_fallbacks: int = 0


def select_ordinary(sentences: list[Sentence], dimensions: int) -> Selection:
    """Select the best candidate for each sentence."""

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
    """Score a sentence pair and compute its null variance."""

    delta = difference(first, second)
    return math.sumprod(delta, direction), contrast_null_variance(delta, dimensions)


def select_contrastive(sentences: list[Sentence], dimensions: int, beams: int = 1) -> Selection:
    """Select candidates for non-overlapping contrastive pairs."""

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

    baseline = (sum(rewritten_scores), sum(rewrite_null_variances), tuple(indexes))
    best = search_contrastive(sentences, dimensions, beams, baseline)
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


def search_contrastive(sentences, dimensions, beams, baseline):
    """Search candidate combinations for stronger contrastive scores."""

    def strength(path):
        """Measure the watermark strength of a candidate selection."""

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
    return max([baseline, *paths], key=strength)[2]


def score_vectors(vectors, directions, method, dimensions):
    """Score embeddings against their key vectors."""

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
    return scores, null_sd


def grouped_scores(vectors, directions, anchors, method, dimensions):
    """Score sentences or overlapping pairs, grouping contributions by key vector."""

    coefficients = defaultdict(lambda: [0.] * dimensions)
    scores = []
    if method == 'ordinary':
        observations = ((vector, direction, ((anchor, vector),))
                        for vector, direction, anchor in zip(vectors, directions, anchors, strict=True)
                        if vector is not None and direction is not None)
    else:
        def pairs():
            """Yield valid adjacent-pair scores and key contributions."""

            for i in range(1, len(vectors)):
                if any(value is None for value in (vectors[i - 1], vectors[i], directions[i - 1], directions[i])):
                    continue
                delta = difference(vectors[i - 1], vectors[i])
                direction = difference(directions[i - 1], directions[i])
                yield delta, direction, ((anchors[i - 1], delta), (anchors[i], tuple(-x for x in delta)))
        observations = pairs()
    for vector, direction, contributions in observations:
        scores.append(math.sumprod(vector, direction))
        for anchor, contribution in contributions:
            for i, value in enumerate(contribution):
                coefficients[anchor][i] += value
    variance = sum(math.sumprod(value, value) for value in coefficients.values()) / dimensions
    return scores, math.sqrt(variance / len(scores)) if scores else 0.


def select_overlapping(sentences, dimensions, beams):
    """Search candidate sequences with the same grouped null variance used in detection."""

    if not sentences:
        return Selection('Adjacent pairs / contrastive', [], [], [], 0., 0.)
    directions = [item.direction if item is not None else None for item in sentences]
    anchors = list(range(len(sentences)))
    paths = [((), ())]
    for position, item in enumerate(sentences):
        alternatives = enumerate(item.candidates) if item is not None else [(0, None)]
        alternatives = list(alternatives)
        expanded = [(indexes + (index,), vectors + (vector,))
                    for indexes, vectors in paths for index, vector in alternatives]
        def rank(path):
            """Rank a candidate path by its current watermark strength."""

            scores, sd = grouped_scores(path[1], directions[:position + 1], anchors[:position + 1],
                                        'contrastive', dimensions)
            if scores and sd:
                return sum(scores) / (sd * math.sqrt(len(scores)))
            return math.sumprod(path[1][-1], directions[position]) if path[1][-1] is not None else 0.
        paths = nlargest(beams, expanded, key=rank)
    indexes, vectors = max(paths, key=rank)
    originals = [item.original if item is not None else None for item in sentences]
    original_scores, original_sd = grouped_scores(originals, directions, anchors, 'contrastive', dimensions)
    scores, sd = grouped_scores(vectors, directions, anchors, 'contrastive', dimensions)
    return Selection('Adjacent pairs / contrastive', list(indexes), original_scores, scores, original_sd, sd)
