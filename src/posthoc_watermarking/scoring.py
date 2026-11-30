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

from .numba_kernels import disjoint_indexes, overlapping_indexes, semfield_indexes, semfield_projections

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
    vectors_array = np.asarray(present, dtype=np.float64)
    key = np.asarray(key_vector, dtype=np.float64)
    if vectors_array.shape != (len(present), len(key)):
        raise ValueError('SemField embeddings and key vector must have matching dimensions.')
    scores, null_sd = semfield_projections(vectors_array, key)
    return scores.tolist(), null_sd


def select_semfield(sentences: list[Sentence], key_vector: Vector, one_sided: bool, beams: int = 1) -> Selection:
    """Greedily maximize the prospective normalized document projection."""

    if beams < 1:
        raise ValueError('Beam count must be positive.')
    if not sentences:
        return Selection('Sentence / SemField', [], [], [], 0., 0.)
    if any(not sentence.candidates for sentence in sentences):
        raise ValueError('Each sentence must have at least one candidate.')
    candidates, counts, _ = pack_candidates(sentences, len(key_vector))
    indexes = semfield_indexes(candidates, counts, np.asarray(key_vector, dtype=np.float64), one_sided, beams).tolist()
    chosen = [sentence.candidates[index] for sentence, index in zip(sentences, indexes, strict=True)]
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

    delta = difference(second, first)
    return math.sumprod(delta, contrast_vector), contrast_null_variance(delta, dimensions)


def select_contrastive(sentences: list[Sentence], dimensions: int, beams: int = 1) -> Selection:
    """Select candidates for non-overlapping contrastive pairs."""

    if beams < 1:
        raise ValueError('Beam count must be positive.')
    indexes, original_scores, rewritten_scores = [], [], []
    null_variances, rewrite_null_variances = [], []
    for first, second in batched(sentences, 2):
        contrast_vector = difference(second.key_vector, first.key_vector)
        # The pair objective subtracts the first projection and adds the second.
        best_first = min(range(len(first.candidates)),
                         key=lambda i: math.sumprod(first.candidates[i], contrast_vector))
        best_second = max(range(len(second.candidates)),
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
        contrast_vector = difference(second.key_vector, first.key_vector)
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
            score, variance = contrast_pair_score(first, second, difference(r_second, r_first), dimensions)
            scores.append(score)
            null_variances.append(variance)
        null_sd = math.sqrt(fmean(null_variances)) if null_variances else 0.
    return scores, null_sd


def grouped_scores(vectors, key_vectors, anchors, scoring, dimensions, coordinate_contributions=None):
    """Score observations and optionally collect Fourier terms by coordinate.

    The optional buffers collect the start key (anchor 0) and the remaining
    keys separately because they have independent coordinate signs.
    """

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
                delta = difference(vectors[i], vectors[i - 1])
                contrast_vector = difference(key_vectors[i], key_vectors[i - 1])
                yield delta, contrast_vector, ((anchors[i - 1], tuple(-x for x in delta)), (anchors[i], delta))
        observations = pairs()
    for vector, scoring_vector, contributions in observations:
        scores.append(math.sumprod(vector, scoring_vector))
        for anchor, contribution in contributions:
            for i, value in enumerate(contribution):
                coefficients[anchor][i] += value
    variance = sum(math.sumprod(value, value) for value in coefficients.values()) / dimensions
    if coordinate_contributions is not None:
        for anchor, coefficient in coefficients.items():
            terms = coordinate_contributions[0 if anchor == 0 else 1]
            for i, (value, key_value) in enumerate(zip(coefficient, key_vectors[anchor], strict=True)):
                terms[i] += value * key_value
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
