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
from itertools import batched
from statistics import fmean

import numpy as np

from .numba_kernels import disjoint_indexes, overlapping_indexes

type Vector = Sequence[float]


@dataclass
class Sentence:
    original: Vector
    candidates: list[Vector]
    key_vector: Vector


def unit(vector: Vector) -> Vector:
    """Normalize a vector to unit length."""

    norm = math.hypot(*vector)
    if norm == 0 or not math.isfinite(norm):
        raise ValueError('Cannot normalize a zero or non-finite vector.')
    return tuple(value / norm for value in vector)


def difference(left: Vector, right: Vector) -> Vector:
    """Subtract one vector from another."""

    return tuple(a - b for a, b in zip(left, right, strict=True))


def random_key_vector(rng: random.Random, dimensions: int) -> Vector:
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


def semfield_key_vector(seed: int, dimensions: int) -> Vector:
    """Draw the shared, unnormalized Gaussian key vector for SemField."""

    rng = random.Random(seed)
    return tuple(rng.gauss(0., 1.) for _ in range(dimensions))


def semfield_scores(vectors: list[Vector | None], key_vector: Vector) -> tuple[list[float], float]:
    """Return sentence projections and the effective null SD for their mean."""

    present = [vector for vector in vectors if vector is not None]
    if not present:
        return [], 0.
    aggregate = [math.fsum(column) for column in zip(*present, strict=True)]
    # The variance of the sum includes all cross-sentence terms from the shared key.
    null_sd = math.hypot(*aggregate) / math.sqrt(len(present))
    return [math.sumprod(vector, key_vector) for vector in present], null_sd


def select_semfield(sentences: list[Sentence], key_vector: Vector, one_sided: bool) -> Selection:
    """Greedily maximize the prospective normalized document projection."""

    indexes = []
    chosen = []
    aggregate = (0.,) * len(key_vector)
    direction = 1
    for sentence in sentences:
        lock_polarity = not one_sided and not indexes
        best_score = -math.inf
        for index, candidate in enumerate(sentence.candidates):
            prospective = tuple(a + b for a, b in zip(aggregate, candidate, strict=True))
            norm = math.hypot(*prospective)
            projection = math.sumprod(prospective, key_vector) / norm if norm else 0.
            score = abs(projection) if lock_polarity else direction * projection
            if index == 0 or score > best_score:
                best_score, best_index = score, index
                best_aggregate, best_projection = prospective, projection
        if lock_polarity and best_projection < 0:
            direction = -1
        aggregate = best_aggregate
        indexes.append(best_index)
        chosen.append(sentence.candidates[best_index])

    originals, null_sd = semfield_scores([sentence.original for sentence in sentences], key_vector)
    rewrites, rewrite_null_sd = semfield_scores(chosen, key_vector)
    return Selection('Sentence / SemField', indexes, originals, rewrites, null_sd, rewrite_null_sd)


def select_ordinary(sentences: list[Sentence], dimensions: int) -> Selection:
    """Select the best candidate for each sentence."""

    indexes = []
    original_scores = []
    rewritten_scores = []
    for sentence in sentences:
        scores = [math.sumprod(vector, sentence.key_vector) for vector in sentence.candidates]
        selected = max(range(len(scores)), key=scores.__getitem__)
        indexes.append(selected)
        original_scores.append(math.sumprod(sentence.original, sentence.key_vector))
        rewritten_scores.append(scores[selected])
    null_sd = 1 / math.sqrt(dimensions)
    return Selection('Sentence / ordinary', indexes, original_scores, rewritten_scores, null_sd, null_sd)


def contrast_pair_score(
        first: Vector, second: Vector, contrast_vector: Vector, dimensions: int,
) -> tuple[float, float]:
    """Score a sentence pair and compute its null variance."""

    delta = difference(first, second)
    return math.sumprod(delta, contrast_vector), contrast_null_variance(delta, dimensions)


def select_contrastive(sentences: list[Sentence], dimensions: int, beams: int = 1) -> Selection:
    """Select candidates for non-overlapping contrastive pairs."""

    if beams < 1:
        raise ValueError('Beam count must be positive.')
    indexes, original_scores, rewritten_scores = [], [], []
    null_variances, rewrite_null_variances = [], []
    for first, second in batched(sentences, 2):
        contrast_vector = difference(first.key_vector, second.key_vector)
        # The pair objective adds the first projection and subtracts the second.
        best_first = max(range(len(first.candidates)),
                         key=lambda i: math.sumprod(first.candidates[i], contrast_vector))
        best_second = min(range(len(second.candidates)),
                          key=lambda i: math.sumprod(second.candidates[i], contrast_vector))
        indexes.extend((best_first, best_second))
        score, variance = contrast_pair_score(first.original, second.original, contrast_vector, dimensions)
        original_scores.append(score)
        null_variances.append(variance)
        score, variance = contrast_pair_score(first.candidates[best_first], second.candidates[best_second],
                                              contrast_vector, dimensions)
        rewritten_scores.append(score)
        rewrite_null_variances.append(variance)
    null_sd = math.sqrt(fmean(null_variances)) if null_variances else 0.
    rewrite_null_sd = math.sqrt(fmean(rewrite_null_variances)) if rewrite_null_variances else 0.
    selection = Selection('Contrast pair / contrastive', indexes, original_scores, rewritten_scores,
                          null_sd, rewrite_null_sd)
    if beams == 1 or not sentences:
        return selection

    best = disjoint_indexes(*pack_candidates(sentences, dimensions), beams).tolist()
    scores, variances = [], []
    for (first, second), (a, b) in zip(batched(sentences, 2), batched(best, 2), strict=True):
        contrast_vector = difference(first.key_vector, second.key_vector)
        score, variance = contrast_pair_score(first.candidates[a], second.candidates[b], contrast_vector, dimensions)
        scores.append(score)
        variances.append(variance)
    # Pruning is approximate. Compare against the raw-score optimum using the
    # same scoring functions as the final report, keeping the baseline on ties.
    def strength(scores, variances):
        variance = sum(variances)
        return sum(scores) / math.sqrt(variance) if variance else -math.inf

    if strength(scores, variances) > strength(rewritten_scores, rewrite_null_variances):
        selection.indexes = best
        selection.rewritten_scores = scores
        selection.rewrite_null_sd = math.sqrt(fmean(variances))
    return selection


def pack_candidates(sentences, dimensions):
    """Pack the variable number of candidates per sentence for the kernels."""

    counts = np.array([len(item.candidates) if item is not None else 0 for item in sentences])
    candidates = np.zeros((len(sentences), max(1, int(counts.max())), dimensions))
    keys = np.zeros((len(sentences), dimensions))
    for i, item in enumerate(sentences):
        if item is not None:
            candidates[i, :counts[i]] = item.candidates
            keys[i] = item.key_vector
    return candidates, counts, keys


def score_vectors(vectors, key_vectors, scoring, dimensions):
    """Score embeddings against their key vectors."""

    if scoring == 'ordinary':
        scores = [
            math.sumprod(vector, key_vector)
            for vector, key_vector in zip(vectors, key_vectors, strict=True)
            if vector is not None
        ]
        null_sd = 1 / math.sqrt(dimensions)
    else:
        scores = []
        null_variances = []
        for (first, second), (r_first, r_second) in zip(
                batched(vectors, 2), batched(key_vectors, 2), strict=True
        ):
            if first is None or second is None:
                continue
            score, variance = contrast_pair_score(first, second, difference(r_first, r_second), dimensions)
            scores.append(score)
            null_variances.append(variance)
        null_sd = math.sqrt(fmean(null_variances)) if null_variances else 0.
    return scores, null_sd


def grouped_scores(vectors, key_vectors, anchors, scoring, dimensions):
    """Score sentences or overlapping pairs, grouping contributions by key vector."""

    coefficients = defaultdict(lambda: [0.] * dimensions)
    scores = []
    if scoring == 'ordinary':
        observations = ((vector, key_vector, ((anchor, vector),))
                        for vector, key_vector, anchor in zip(vectors, key_vectors, anchors, strict=True)
                        if vector is not None and key_vector is not None)
    else:
        def pairs():
            """Yield valid adjacent-pair scores and key contributions."""

            for i in range(1, len(vectors)):
                if any(value is None for value in (vectors[i - 1], vectors[i], key_vectors[i - 1], key_vectors[i])):
                    continue
                delta = difference(vectors[i - 1], vectors[i])
                contrast_vector = difference(key_vectors[i - 1], key_vectors[i])
                yield delta, contrast_vector, ((anchors[i - 1], delta), (anchors[i], tuple(-x for x in delta)))
        observations = pairs()
    for vector, scoring_vector, contributions in observations:
        scores.append(math.sumprod(vector, scoring_vector))
        for anchor, contribution in contributions:
            for i, value in enumerate(contribution):
                coefficients[anchor][i] += value
    variance = sum(math.sumprod(value, value) for value in coefficients.values()) / dimensions
    return scores, math.sqrt(variance / len(scores)) if scores else 0.


def select_overlapping(sentences, dimensions, beams):
    """Search candidate sequences with the same grouped null variance used in detection."""

    if not sentences:
        return Selection('Adjacent pairs / contrastive', [], [], [], 0., 0.)
    if beams < 1:
        raise ValueError('Beam count must be positive.')
    if any(item is not None and not item.candidates for item in sentences):
        raise ValueError('Each sentence must have at least one candidate.')
    key_vectors = [item.key_vector if item is not None else None for item in sentences]
    anchors = list(range(len(sentences)))
    indexes = overlapping_indexes(*pack_candidates(sentences, dimensions), beams).tolist()
    vectors = [item.candidates[index] if item is not None else None
               for item, index in zip(sentences, indexes, strict=True)]
    originals = [item.original if item is not None else None for item in sentences]
    original_scores, original_sd = grouped_scores(originals, key_vectors, anchors, 'contrastive', dimensions)
    scores, sd = grouped_scores(vectors, key_vectors, anchors, 'contrastive', dimensions)
    return Selection('Adjacent pairs / contrastive', indexes, original_scores, scores, original_sd, sd)
