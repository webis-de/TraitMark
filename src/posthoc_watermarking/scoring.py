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

"""Watermark scores, their null variances, and candidate selection for positional key vectors.

A sentence's score is the projection of its embedding onto a secret key vector:

* *ordinary*: ``y . k`` per sentence. For a random unit key in ``d`` dimensions and a unit
  embedding, this projection has mean zero and variance ``1 / d``.
* *contrastive*: ``(y_r - y_l) . (k_r - k_l)`` per sentence pair. Both keys are independent,
  so the null variance is ``2 |y_r - y_l|^2 / d``.
* *SemField*: projections onto one shared, unnormalized Gaussian key.

The ``select_*`` functions pick, per sentence, the paraphrase candidate that pushes the score
in the watermark direction. Heavy beam searches run in :mod:`.numba_kernels`.
"""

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

    # delta . k_r and delta . k_l each have variance |delta|^2 / d under a random unit key,
    # and the two keys are independent, so their difference has twice that variance.
    return 2 * math.sumprod(embedding_difference, embedding_difference) / dimensions


def _ordinary_null_sd(dimensions: int) -> float:
    """Return the null SD of one unit embedding projected onto a random unit key."""

    return 1 / math.sqrt(dimensions)


def _mean_null_sd(variances: list[float]) -> float:
    """Return the per-observation null SD from individual null variances, or zero without observations."""

    return math.sqrt(fmean(variances)) if variances else 0.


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
    null_sd = _ordinary_null_sd(dimensions)
    return Selection('Sentence / ordinary', indexes, original_scores, rewritten_scores, null_sd, null_sd)


def contrast_pair_score(
        first: Vector, second: Vector, contrast_vector: Vector, dimensions: int,
) -> tuple[float, float]:
    """Score a sentence pair and compute its null variance."""

    delta = difference(second, first)
    return math.sumprod(delta, contrast_vector), contrast_null_variance(delta, dimensions)


def _pair_z_score(scores: list[float], variances: list[float]) -> float:
    """Return the z-score of summed pair scores, or ``-inf`` with zero variance."""

    variance = sum(variances)
    return sum(scores) / math.sqrt(variance) if variance else -math.inf


def _greedy_contrastive(sentences: list[Sentence], dimensions: int) -> tuple[list, list, list, list, list]:
    """Optimize each disjoint pair independently by its raw score.

    :return: Candidate indexes, original pair scores, rewritten pair scores, and both null variance lists.
    """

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
    return indexes, original_scores, rewritten_scores, null_variances, rewrite_null_variances


def _rescore_pairs(sentences: list[Sentence], indexes: list[int], dimensions: int) -> tuple[list[float], list[float]]:
    """Score the chosen candidates of each disjoint pair and return scores and null variances."""

    scores, variances = [], []
    for (first, second), (a, b) in zip(batched(sentences, 2), batched(indexes, 2), strict=True):
        contrast_vector = difference(second.key_vector, first.key_vector)
        score, variance = contrast_pair_score(first.candidates[a], second.candidates[b], contrast_vector, dimensions)
        scores.append(score)
        variances.append(variance)
    return scores, variances


def select_contrastive(sentences: list[Sentence], dimensions: int, beams: int = 1) -> Selection:
    """Select candidates for non-overlapping contrastive pairs."""

    if beams < 1:
        raise ValueError('Beam count must be positive.')
    indexes, original_scores, rewritten_scores, null_variances, rewrite_null_variances = \
        _greedy_contrastive(sentences, dimensions)
    selection = Selection('Contrast pair / contrastive', indexes, original_scores, rewritten_scores,
                          _mean_null_sd(null_variances), _mean_null_sd(rewrite_null_variances))
    if beams == 1 or not sentences:
        return selection

    # The greedy choice maximizes raw scores but ignores that variances also depend on the
    # candidates. The beam search ranks whole paths by z-score instead.
    best = disjoint_indexes(*pack_candidates(sentences, dimensions), beams).tolist()
    scores, variances = _rescore_pairs(sentences, best, dimensions)
    # Pruning is approximate. Compare against the raw-score optimum using the
    # same scoring functions as the final report, keeping the baseline on ties.
    if _pair_z_score(scores, variances) > _pair_z_score(rewritten_scores, rewrite_null_variances):
        selection.indexes = best
        selection.rewritten_scores = scores
        selection.rewrite_null_sd = math.sqrt(fmean(variances))
    return selection


def pack_candidates(sentences, dimensions):
    """Pack the variable number of candidates per sentence for the kernels.

    Returns a zero-padded ``(sentences, max candidates, dimensions)`` array, the number of valid
    candidates per row, and the key vectors. Missing sentences (``None``) get a count of zero.
    """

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
        return scores, _ordinary_null_sd(dimensions)

    # Disjoint pairs (0, 1), (2, 3), ...; a pair with a missing embedding is skipped.
    scores = []
    null_variances = []
    for (first, second), (r_first, r_second) in zip(batched(vectors, 2), batched(key_vectors, 2), strict=True):
        if first is None or second is None:
            continue
        score, variance = contrast_pair_score(first, second, difference(r_second, r_first), dimensions)
        scores.append(score)
        null_variances.append(variance)
    return scores, _mean_null_sd(null_variances)


def _ordinary_observations(vectors, key_vectors, anchors):
    """Yield ``(vector, scoring vector, key contributions)`` for each scorable sentence."""

    return ((vector, key_vector, ((anchor, vector),))
            for vector, key_vector, anchor in zip(vectors, key_vectors, anchors, strict=True)
            if vector is not None and key_vector is not None)


def _adjacent_pair_observations(vectors, key_vectors, anchors):
    """Yield ``(delta, contrast vector, key contributions)`` for each complete adjacent pair.

    The pair score ``delta . (k_i - k_{i-1})`` contributes ``-delta`` to the left key and
    ``+delta`` to the right key.
    """

    for i in range(1, len(vectors)):
        if any(value is None for value in (vectors[i - 1], vectors[i], key_vectors[i - 1], key_vectors[i])):
            continue
        delta = difference(vectors[i], vectors[i - 1])
        contrast_vector = difference(key_vectors[i], key_vectors[i - 1])
        yield delta, contrast_vector, ((anchors[i - 1], tuple(-x for x in delta)), (anchors[i], delta))


def grouped_scores(vectors, key_vectors, anchors, scoring, dimensions, coordinate_contributions=None):
    """Score observations and optionally collect Fourier terms by coordinate.

    The optional buffers collect the start key (anchor 0) and the remaining
    keys separately because they have independent coordinate signs.
    """

    # Conditional on the text, the summed score is linear in the keys: sum_a c_a . k_a, where
    # c_a collects every embedding (or embedding difference) multiplied with the key of anchor a.
    # Positions sharing an anchor share a key, so their coefficients must be summed first.
    # With independent random unit keys the variance of the sum is sum_a |c_a|^2 / d.
    coefficients = defaultdict(lambda: [0.] * dimensions)
    scores = []
    if scoring == 'ordinary':
        observations = _ordinary_observations(vectors, key_vectors, anchors)
    else:
        observations = _adjacent_pair_observations(vectors, key_vectors, anchors)
    for vector, scoring_vector, contributions in observations:
        scores.append(math.sumprod(vector, scoring_vector))
        for anchor, contribution in contributions:
            for i, value in enumerate(contribution):
                coefficients[anchor][i] += value
    variance = sum(math.sumprod(value, value) for value in coefficients.values()) / dimensions
    if coordinate_contributions is not None:
        # Per-coordinate terms c_a[i] * k_a[i] of the score sum, for the Fourier sign-flip test.
        for anchor, coefficient in coefficients.items():
            terms = coordinate_contributions[0 if anchor == 0 else 1]
            for i, (value, key_value) in enumerate(zip(coefficient, key_vectors[anchor], strict=True)):
                terms[i] += value * key_value
    # Report the variance of the sum as an effective per-observation SD, matching the
    # convention that detection divides the null SD by sqrt(count) for the mean.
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
    # Positional keys: every sentence has its own key, so the anchor is just the position.
    anchors = list(range(len(sentences)))
    indexes = overlapping_indexes(*pack_candidates(sentences, dimensions), beams).tolist()
    vectors = [item.candidates[index] if item is not None else None
               for item, index in zip(sentences, indexes, strict=True)]
    originals = [item.original if item is not None else None for item in sentences]
    original_scores, original_sd = grouped_scores(originals, key_vectors, anchors, 'contrastive', dimensions)
    scores, sd = grouped_scores(vectors, key_vectors, anchors, 'contrastive', dimensions)
    return Selection('Adjacent pairs / contrastive', indexes, original_scores, scores, original_sd, sd)
