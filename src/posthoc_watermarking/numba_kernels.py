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

"""Compiled numerical kernels for calibration, alignment and beam search.

The kernels fall into three groups:

* **Fourier calibration** counts how often random Fourier key schedules (or random
  sign flips of a fixed score decomposition) score at least as high as the observed
  key. These counts become plus-one Monte Carlo p-values.
* **Alignment** scores the best monotone sentence-to-key alignment with a bounded
  number of insertions and deletions, for the observed key and for random keys.
* **Beam search** picks one rewrite candidate per sentence so that the watermark
  z-score of the whole document is as large as possible.

Unless a kernel says otherwise, floating-point sums are accumulated in the same order
as the equivalent Python code, so results are reproducible bit for bit. Several
kernels interleave *independent* sums (different samples or alignment offsets) to
hide floating-point latency; each individual sum still runs in its original order.
"""

import math
from functools import cache

import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------------------
# Fourier calibration
# ---------------------------------------------------------------------------

@njit(inline='always')
def byte_sign_table(contributions, width):
    """Precompute the signed partial sum of every 8-bit sign pattern.

    ``table[byte, pattern]`` is the sum of ``±contributions[8 * byte + bit]`` over
    the eight bits of ``pattern`` (``+`` where the bit is set). Bits past the end of
    ``contributions`` contribute nothing, so padding bits are ignored.
    """

    count = len(contributions)
    table = np.zeros((width, 256))
    for byte in range(width):
        for pattern in range(256):
            total = 0.
            for bit in range(8):
                i = 8 * byte + bit
                if i < count:
                    total += (2 * ((pattern >> bit) & 1) - 1) * contributions[i]
            table[byte, pattern] = total
    return table


@njit(inline='always')
def signed_hit(score, threshold, one_sided):
    """Return 1 if ``score`` is at least as extreme as ``threshold``, else 0."""

    return 1 if (score if one_sided else abs(score)) >= threshold else 0


@njit(cache=True, nogil=True)
def fourier_sign_hits(contributions, packed_signs, one_sided):
    """Count random sign patterns whose score is at least as extreme as the observed one.

    The observed score is ``sum(contributions)``. A null sample flips each
    contribution independently: ``sum(s_i * c_i)`` with ``s_i`` in {-1, +1}.

    Instead of unpacking every bit, each sample sums one precomputed table entry
    per byte (8 contributions at once). The observed score is summed the same way,
    so the all-plus pattern still ties with it exactly. Compared with a plain
    sequential sum, scores can differ in the last bits, which only matters for
    exact ties between continuous values.

    :param contributions: Per-coordinate score contributions, shape (n,).
    :param packed_signs: Random bits, shape (samples, ceil(n / 8)). Bit ``i % 8`` of
                         byte ``i // 8`` (little bit order) is 1 for ``s_i = +1``.
                         Padding bits beyond ``n`` are ignored.
    :param one_sided: Compare signed scores when true, absolute scores otherwise.
    :return: Number of samples at least as extreme as the observed score.
    """

    samples, width = packed_signs.shape
    table = byte_sign_table(contributions, width)
    observed = 0.
    for byte in range(width):
        observed += table[byte, 255]
    threshold = observed if one_sided else abs(observed)

    hits = 0
    # Four samples at a time in separate registers, so their additions overlap.
    blocked = samples - samples % 4
    for first in range(0, blocked, 4):
        t0 = t1 = t2 = t3 = 0.
        for byte in range(width):
            row = table[byte]
            t0 += row[packed_signs[first, byte]]
            t1 += row[packed_signs[first + 1, byte]]
            t2 += row[packed_signs[first + 2, byte]]
            t3 += row[packed_signs[first + 3, byte]]
        hits += signed_hit(t0, threshold, one_sided) + signed_hit(t1, threshold, one_sided)
        hits += signed_hit(t2, threshold, one_sided) + signed_hit(t3, threshold, one_sided)
    for sample in range(blocked, samples):
        total = 0.
        for byte in range(width):
            total += table[byte, packed_signs[sample, byte]]
        hits += signed_hit(total, threshold, one_sided)
    return hits


@njit(cache=True, fastmath={'reassoc', 'contract'})
def fourier_projection(frequency, context):
    """Dot product of one frequency vector with one context (vectorized, reassociated)."""

    result = 0.
    for d in range(len(frequency)):
        result += frequency[d] * context[d]
    return result


@njit(inline='always')
def normalize_start_key(keys, starts, sample):
    """Write the unit-length start key of ``sample`` into ``keys[0]``."""

    norm = 0.
    for d in range(keys.shape[1]):
        norm += starts[sample, d] ** 2
    norm = math.sqrt(norm)
    for d in range(keys.shape[1]):
        keys[0, d] = starts[sample, d] / norm


@njit(inline='always')
def normalize_key(keys, i):
    """Scale ``keys[i]`` to unit length unless it is all zeros."""

    norm = 0.
    for d in range(keys.shape[1]):
        norm += keys[i, d] ** 2
    norm = math.sqrt(norm)
    if norm:
        for d in range(keys.shape[1]):
            keys[i, d] /= norm


@njit(inline='always')
def fourier_sequence_score(vectors, present, keys, contrastive):
    """Score one document against one key schedule.

    Ordinary scoring sums ``x_i . k_i`` over sentences whose key is defined, i.e.
    whose predecessor embedding exists. Contrastive scoring sums
    ``(x_i - x_{i-1}) . (k_i - k_{i-1})`` over adjacent pairs where both
    embeddings and both keys exist.
    """

    length, dimensions = vectors.shape
    score = 0.
    for i in range(length):
        if contrastive:
            if i == 0 or not present[i] or not present[i - 1] or (i > 1 and not present[i - 2]):
                continue
            for d in range(dimensions):
                score += (vectors[i, d] - vectors[i - 1, d]) * (keys[i, d] - keys[i - 1, d])
        elif present[i] and (i == 0 or present[i - 1]):
            for d in range(dimensions):
                score += vectors[i, d] * keys[i, d]
    return score


@njit(cache=True, nogil=True)
def fourier_comparison_hits(vectors, present, frequencies, phases, starts, contrastive, one_sided, observed):
    """Count random Fourier key sequences scoring at least as high as observed.

    Each sample draws a fresh Fourier feature map. Sentence ``i > 0`` gets the key
    ``normalize(cos(W x_{i-1} + b))``; sentence 0 gets a normalized Gaussian start key.

    :param vectors: Sentence embeddings, shape (length, dimensions).
    :param present: Boolean mask for available embeddings, shape (length,).
    :param frequencies: Fourier frequency matrices ``W``, shape (samples, dimensions, dimensions).
    :param phases: Fourier phases ``b``, shape (samples, dimensions).
    :param starts: Nonzero Gaussian start vectors, shape (samples, dimensions).
    :param contrastive: Score adjacent embedding and key differences.
    :param one_sided: Compare signed scores when true, absolute scores otherwise.
    :param observed: Observed score threshold, absolute for a two-sided test.

    :return: Number of comparison scores at least as large as the threshold.
    """

    length, dimensions = vectors.shape
    hits = 0
    # Rows whose predecessor is missing are never read by the score, so stale
    # values from an earlier sample are harmless.
    keys = np.zeros((length, dimensions))
    for sample in range(len(starts)):
        normalize_start_key(keys, starts, sample)
        for i in range(1, length):
            if not present[i - 1]:
                continue
            for k in range(dimensions):
                keys[i, k] = math.cos(phases[sample, k] + fourier_projection(frequencies[sample, k], vectors[i - 1]))
            normalize_key(keys, i)
        score = fourier_sequence_score(vectors, present, keys, contrastive)
        hits += (score if one_sided else abs(score)) >= observed
    return hits


@njit(cache=True, nogil=True)
def fourier_projected_hits(vectors, present, projections, phases, starts, contrastive, one_sided, observed):
    """Like :func:`fourier_comparison_hits`, but with the projections ``W x`` sampled directly.

    For short documents it is cheaper to sample the Gaussian projections of the
    observed contexts than the full frequency matrices. The kernel then only has to
    apply the cosine and score the sequence; its run time is dominated by ``cos``.

    :param vectors: Sentence embeddings, shape (length, dimensions).
    :param present: Boolean mask for available embeddings, shape (length,).
    :param projections: Frequency projections onto preceding sentence embeddings,
                        shape (samples, dimensions, length - 1).
    :param phases: Fourier phases, shape (samples, dimensions).
    :param starts: Nonzero Gaussian start vectors, shape (samples, dimensions).
    :param contrastive: Score adjacent embedding and key differences.
    :param one_sided: Compare signed scores when true, absolute scores otherwise.
    :param observed: Observed score threshold, absolute for a two-sided test.

    :return: Number of comparison scores at least as large as the threshold.
    """

    length, dimensions = vectors.shape
    keys = np.zeros((length, dimensions))
    hits = 0
    for sample in range(len(starts)):
        normalize_start_key(keys, starts, sample)
        for i in range(1, length):
            if not present[i - 1]:
                continue
            for k in range(dimensions):
                keys[i, k] = math.cos(projections[sample, k, i - 1] + phases[sample, k])
            normalize_key(keys, i)
        score = fourier_sequence_score(vectors, present, keys, contrastive)
        hits += (score if one_sided else abs(score)) >= observed
    return hits


@cache
def warm_fourier():
    """Compile Fourier calibration before starting collection worker processes."""

    fourier_projected_hits(np.ones((2, 2)), np.ones(2, dtype=np.bool_), np.zeros((1, 2, 1)),
                           np.zeros((1, 2)), np.ones((1, 2)), False, False, 0.)
    fourier_comparison_hits(np.ones((2, 2)), np.ones(2, dtype=np.bool_), np.zeros((1, 2, 2)),
                            np.zeros((1, 2)), np.ones((1, 2)), False, False, 0.)


@cache
def warm_fourier_sign():
    """Compile the packed sign sampler before starting collection workers."""

    fourier_sign_hits(np.zeros(2), np.zeros((1, 1), dtype=np.uint8), False)


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------
#
# Text sentence ``i`` may be matched with key position ``j = i + offset`` where
# ``|offset| <= drift``. Match scores live in a band of shape
# (length, 2 * drift + 1) whose column ``offset + drift`` holds the score of that offset.


@cache
def warm_alignment():
    """Populate the on-disk cache before multiple scoring processes start."""

    vectors = np.zeros((1, 1))
    scores = np.empty((1, 3))
    present = np.ones(1, dtype=np.bool_)
    band_scores(vectors, present, np.ones((2, 1)), scores, 1, False, False)
    comparison_hits(vectors, present, np.ones((1, 2, 1)), 1, 1, 1., False, False, False, 0.)


@njit(inline='always')
def normalize_rows(vectors):
    """Scale every row of ``vectors`` to unit length in place (rows must be nonzero)."""

    for row in vectors:
        squared_norm = 0.
        for value in row:
            squared_norm += value * value
        norm = math.sqrt(squared_norm)
        for d in range(len(row)):
            row[d] /= norm


@njit(inline='always')
def key_components(key_vectors, components, contrastive):
    """Store what each key position contributes to a match score.

    ``components[j]`` is ``k_j``, or ``k_j - k_{j-1}`` for contrastive scoring
    (row 0 is unused then). Computing differences once per key avoids redoing them
    for each of the ``2 * drift + 1`` sentences that can match a key position.
    """

    count, dimensions = key_vectors.shape
    for j in range(1 if contrastive else 0, count):
        for d in range(dimensions):
            component = key_vectors[j, d]
            if contrastive:
                component = component - key_vectors[j - 1, d]
            components[j, d] = component


@njit(inline='always')
def fill_band(vectors, present, components, scores, drift, contrastive, overlapping):
    """Fill the alignment band from precomputed key components.

    Each band entry is a plain dot product summed in ascending dimension order.
    Four key positions are processed together in separate accumulators so their
    additions can overlap; this does not change any individual sum.
    """

    length, dimensions = vectors.shape
    scores.fill(0.)
    # Non-overlapping contrastive pairs end at odd key positions only, and a
    # contrastive pair can never end at key position 0.
    step = 2 if contrastive and not overlapping else 1
    for i in range(length):
        if not present[i]:
            continue
        first = max(0, i - drift)
        if contrastive:
            first = max(first, 1)
            if step == 2 and first % 2 == 0:
                first += 1
        stop = i + drift + 1
        vector = vectors[i]
        j = first
        while j + 3 * step < stop:
            a, b, c, e = components[j], components[j + step], components[j + 2 * step], components[j + 3 * step]
            s0 = s1 = s2 = s3 = 0.
            for d in range(dimensions):
                value = vector[d]
                s0 += value * a[d]
                s1 += value * b[d]
                s2 += value * c[d]
                s3 += value * e[d]
            column = j - i + drift
            scores[i, column] = s0
            scores[i, column + step] = s1
            scores[i, column + 2 * step] = s2
            scores[i, column + 3 * step] = s3
            j += 4 * step
        while j < stop:
            row = components[j]
            score = 0.
            for d in range(dimensions):
                score += vector[d] * row[d]
            scores[i, j - i + drift] = score
            j += step


@njit(cache=True, nogil=True)
def band_scores(vectors, present, key_vectors, scores, drift, contrastive, overlapping):
    """Fill the match scores for offsets in the alignment band.

    :param vectors: Observed vectors, shape (length, dimensions).
                    Contrastive scoring expects differences of adjacent embeddings.
    :param present: Boolean mask identifying available observed vectors.
    :param key_vectors: Unit key vectors, shape (length + drift, dimensions).
    :param scores: Output array of shape (length, 2 * drift + 1), overwritten in place.
                   Column offset + drift represents that key offset.
    :param drift: Maximum absolute offset from the observed position.
    :param contrastive: Score adjacent differences of key vectors.
    :param overlapping: Include every adjacent pair when contrastive is true.
    """

    components = np.empty(key_vectors.shape)
    key_components(key_vectors, components, contrastive)
    fill_band(vectors, present, components, scores, drift, contrastive, overlapping)


@njit(cache=True, nogil=True)
def best_band_score(scores, work, edits, drift, gap_cost, sign, contrastive):
    """Score the best path using rolling dynamic programming rows.

    The DP state ``(gaps, offset, adjacent)`` before text sentence ``i`` holds the best
    score so far, where ``gaps`` counts insertions and deletions used, ``offset`` is
    the current key position minus ``i``, and ``adjacent`` says whether the previous
    step was a match (needed for a contrastive pair to count). From each state:

    * **match** sentence ``i`` with its key and move to sentence ``i + 1`` (same offset);
    * **insertion**: skip sentence ``i`` (next row, offset - 1, costs one gap);
    * **deletion**: skip a key position (same row, offset + 1, costs one gap).

    Deletions write into the current row at ``gaps + 1``, which the ``gaps`` loop
    visits later, so chained deletions are handled in a single pass. Each gap moves
    the offset by one, so ``offset`` and ``gaps`` always share their parity and only
    every second offset needs to be visited.

    :param scores: Match scores, shape (length, 2 * drift + 1).
    :param work: Scratch array of shape (2, edits + 1, 2 * drift + 1, 2),
                 overwritten in place. The last axis records match adjacency.
    :param edits: Maximum number of insertions and deletions.
    :param drift: Maximum absolute offset between text and key positions.
    :param gap_cost: Penalty per insertion or deletion.
    :param sign: Score direction, either 1 or -1.
    :param contrastive: Require adjacent matches to score a pair.

    :return: Maximum signed score after subtracting gap penalties.
    """

    current, following = work[0], work[1]
    current.fill(-math.inf)
    current[0, drift, 0] = 0.
    for i in range(len(scores)):
        following.fill(-math.inf)
        for gaps in range(edits + 1):
            radius = min(gaps, drift)
            lower = max(-i, -radius)  # key positions cannot be negative
            first = lower + (gaps - lower) % 2
            for offset in range(first, radius + 1, 2):
                column = offset + drift
                for adjacent in (1, 0):
                    value = current[gaps, column, adjacent]
                    if value == -math.inf:
                        continue
                    score = sign * scores[i, column] if adjacent or not contrastive else 0.
                    following[gaps, column, 1] = max(following[gaps, column, 1], value + score)
                    if gaps < edits:
                        skipped = value - gap_cost
                        if offset > -drift:  # insertion
                            following[gaps + 1, column - 1, 0] = max(following[gaps + 1, column - 1, 0], skipped)
                        if offset < drift:  # deletion
                            current[gaps + 1, column + 1, 0] = max(current[gaps + 1, column + 1, 0], skipped)
        current, following = following, current
    return current.max()


@njit(cache=True, nogil=True)
def comparison_hits(vectors, present, keys, edits, drift, gap_cost, contrastive, overlapping, one_sided, observed):
    """Normalize and score a block of independent Gaussian comparison keys.

    :param vectors: Observed vectors, shape (length, dimensions).
    :param present: Boolean mask identifying available observed vectors.
    :param keys: Gaussian samples, shape (samples, length + drift, dimensions).
                 Each key vector is normalized in place and must have nonzero norm.
    :param edits: Maximum number of insertions and deletions.
    :param drift: Maximum absolute offset between text and key positions.
    :param gap_cost: Penalty per insertion or deletion.
    :param contrastive: Score adjacent differences instead of individual vectors.
    :param overlapping: Include every adjacent pair when contrastive is true.
    :param one_sided: Search only the positive score direction.
    :param observed: Real key's best penalized alignment score.
    :return: Count of searched scores at least as large as the observed score.
    """

    band = np.empty((len(vectors), 2 * drift + 1))
    work = np.empty((2, edits + 1, 2 * drift + 1, 2))
    components = np.empty(keys.shape[1:])
    search_hits = 0
    for key in keys:
        normalize_rows(key)
        key_components(key, components, contrastive)
        fill_band(vectors, present, components, band, drift, contrastive, overlapping)
        score = best_band_score(band, work, edits, drift, gap_cost, 1, contrastive)
        if not one_sided:
            score = max(score, best_band_score(band, work, edits, drift, gap_cost, -1, contrastive))
        search_hits += score >= observed
    return search_hits


@njit(cache=True, nogil=True, parallel=True)
def parallel_comparison_hits(vectors, present, keys, edits, drift, gap_cost, contrastive, overlapping, one_sided,
                             observed, workers):
    """Score disjoint blocks of keys with independent scratch space.

    :param vectors: Observed vectors, shape (length, dimensions).
    :param present: Boolean mask identifying available observed vectors.
    :param keys: Gaussian samples, shape (samples, length + drift, dimensions),
                 normalized in place. Every key vector must have nonzero norm.
    :param edits: Maximum number of insertions and deletions.
    :param drift: Maximum absolute offset between text and key positions.
    :param gap_cost: Penalty per insertion or deletion.
    :param contrastive: Score adjacent differences instead of individual vectors.
    :param overlapping: Include every adjacent pair when contrastive is true.
    :param one_sided: Search only the positive score direction.
    :param observed: Real key's best penalized alignment score.
    :param workers: Number of disjoint blocks to distribute across Numba threads.

    :return: Count of searched scores at least as large as the observed score.
    """

    search_hits = 0
    for worker in prange(workers):
        start = worker * len(keys) // workers
        end = (worker + 1) * len(keys) // workers
        search_hits += comparison_hits(vectors, present, keys[start:end], edits, drift, gap_cost, contrastive,
                                       overlapping, one_sided, observed)
    return search_hits


# ---------------------------------------------------------------------------
# Beam search
# ---------------------------------------------------------------------------
#
# All beam kernels keep, per sentence, at most ``beams`` partial paths sorted by
# descending rank. ``choices[i, slot]`` is the candidate picked at sentence ``i``
# by the path in ``slot`` and ``parents[i, slot]`` the slot of its prefix at
# sentence ``i - 1``. Ties keep the earlier path, so results are deterministic.


@njit(inline='always')
def beam_slot(states, filled, rank):
    """Find the insertion point after any ties.

    :param states: Beam states sorted by descending rank in column zero.
    :param filled: Number of populated rows in states.
    :param rank: Rank to insert.

    :return: Zero-based insertion index, after existing equal ranks.
    """

    slot = filled
    while slot > 0 and rank > states[slot - 1, 0]:
        slot -= 1
    return slot


@njit(inline='always')
def shift_down(array, slot, filled, beams):
    """Move entries ``slot..filled-1`` of a 1D beam array down by one.

    The last entry falls off when the beam is already full.
    """

    for dest in range(min(filled, beams - 1), slot, -1):
        array[dest] = array[dest - 1]


@njit(inline='always')
def shift_rows(array, slot, filled, beams):
    """Like :func:`shift_down`, for the rows of a 2D beam state array."""

    for dest in range(min(filled, beams - 1), slot, -1):
        for field in range(array.shape[1]):
            array[dest, field] = array[dest - 1, field]


@njit(inline='always')
def trace_back(choices, parents):
    """Follow parent links from the best final path to recover one choice per sentence."""

    length = len(choices)
    indexes = np.empty(length, dtype=np.int64)
    slot = 0
    for i in range(length - 1, -1, -1):
        indexes[i] = choices[i, slot]
        slot = parents[i, slot]
    return indexes


@njit(cache=True, nogil=True)
def disjoint_indexes(candidates, counts, key_vectors, beams):
    """Find the best beam using sums of disjoint pair scores and variances.

    Sentences are scored in pairs (0, 1), (2, 3), ... A pair's score is
    ``(y_r - y_l) . (k_r - k_l)`` and its null variance ``2 |y_r - y_l|^2 / d``.
    Paths are ranked by the z-score ``sum(score) / sqrt(sum(variance))``.

    :param candidates: Candidate vectors, shape (sentences, max candidates, dimensions).
                       The number of sentences must be even.
    :param counts: Number of valid candidates for each sentence.
    :param key_vectors: Key vectors, shape (sentences, dimensions).
    :param beams: Positive maximum number of paths retained at each pair.

    :return: Array of selected candidate indexes, one per sentence.
    """

    length, width, dimensions = candidates.shape
    pairs = length // 2
    # Score and variance of every candidate combination of the current pair.
    options = np.empty((width * width, 2))
    choices = np.empty((pairs, beams), dtype=np.int64)
    parents = np.empty_like(choices)
    # Each beam stores its rank, score sum, and null variance sum.
    current = np.zeros((beams, 3))
    following = np.empty_like(current)
    active = 1

    for pair in range(pairs):
        left = 2 * pair
        right = left + 1
        second_count = counts[right]
        for a in range(counts[left]):
            for b in range(second_count):
                score = squared = 0.
                for d in range(dimensions):
                    delta = candidates[right, b, d] - candidates[left, a, d]
                    score += delta * (key_vectors[right, d] - key_vectors[left, d])
                    squared += delta * delta
                option = a * second_count + b
                options[option, 0] = score
                options[option, 1] = 2. * squared / dimensions

        filled = 0
        for parent in range(active):
            for option in range(counts[left] * second_count):
                score = current[parent, 1] + options[option, 0]
                variance = current[parent, 2] + options[option, 1]
                rank = score / math.sqrt(variance) if variance > 0. else -math.inf
                slot = beam_slot(following, filled, rank)
                if slot == beams:
                    continue
                shift_rows(following, slot, filled, beams)
                shift_down(choices[pair], slot, filled, beams)
                shift_down(parents[pair], slot, filled, beams)
                following[slot, 0] = rank
                following[slot, 1] = score
                following[slot, 2] = variance
                choices[pair, slot] = option
                parents[pair, slot] = parent
                filled = min(filled + 1, beams)
        current, following = following, current
        active = filled

    # A pair choice encodes both candidates as ``left * count(right) + right``.
    indexes = np.empty(length, dtype=np.int64)
    slot = 0
    for pair in range(pairs - 1, -1, -1):
        right = 2 * pair + 1
        indexes[right - 1], indexes[right] = divmod(choices[pair, slot], counts[right])
        slot = parents[pair, slot]
    return indexes


@njit(cache=True, nogil=True)
def overlapping_indexes(candidates, counts, key_vectors, beams):
    """Keep beam scores incrementally and reconstruct the winning candidate indexes.

    Overlapping pairs (0, 1), (1, 2), ... share sentences, so sentence ``i - 1``
    appears in two pair differences. Its key coefficient in the null variance is
    ``(y_{i-2} - y_{i-1}) + (y_i - y_{i-1})``, which is only final once sentence
    ``i`` has been chosen. The state therefore tracks the finished part of the
    variance separately from the trailing, still mutable coefficient.

    :param candidates: Candidate vectors, shape (sentences, max candidates, dimensions).
                       Rows with a zero count represent missing embeddings.
    :param counts: Number of valid candidates for each sentence.
    :param key_vectors: Key vectors, shape (sentences, dimensions).
    :param beams: Positive maximum number of paths retained at each position.

    :return: Array of selected candidate indexes, one per sentence. Missing sentences receive index zero.
    """

    length, _, dimensions = candidates.shape
    choices = np.empty((length, beams), dtype=np.int64)
    parents = np.empty((length, beams), dtype=np.int64)
    # Each state stores rank, score sum, squared norm of all finished key
    # coefficients, and the squared norm of the last (still mutable) coefficient.
    current = np.zeros((beams, 4))
    following = np.empty_like(current)
    active = 1

    for i in range(length):
        filled = 0
        for parent in range(active):
            # A missing sentence still advances every path, with a placeholder choice.
            for choice in range(max(1, counts[i])):
                total = current[parent, 1]
                finished = current[parent, 2]
                tail_squared = 0.
                if i > 0 and counts[i] and counts[i - 1]:
                    last = choices[i - 1, parent]
                    has_previous_pair = i > 1 and counts[i - 2] > 0
                    earlier = choices[i - 2, parents[i - 1, parent]] if has_previous_pair else 0
                    coefficient_squared = pair_score = 0.
                    for d in range(dimensions):
                        left = candidates[i - 1, last, d]
                        delta = candidates[i, choice, d] - left
                        incoming = candidates[i - 2, earlier, d] - left if has_previous_pair else 0.
                        coefficient = incoming + delta
                        coefficient_squared += coefficient * coefficient
                        tail_squared += delta * delta
                        pair_score += delta * (key_vectors[i, d] - key_vectors[i - 1, d])
                    finished += coefficient_squared
                    total += pair_score
                else:
                    # No pair ends here, so the previous trailing coefficient is final.
                    finished += current[parent, 3]
                variance = (finished + tail_squared) / dimensions

                if variance > 0.:
                    rank = total / math.sqrt(variance)
                else:
                    # No pair yet: prefer candidates aligned with their own key.
                    rank = 0.
                    if counts[i]:
                        for d in range(dimensions):
                            rank += candidates[i, choice, d] * key_vectors[i, d]

                slot = beam_slot(following, filled, rank)
                if slot == beams:
                    continue
                shift_rows(following, slot, filled, beams)
                shift_down(choices[i], slot, filled, beams)
                shift_down(parents[i], slot, filled, beams)
                following[slot, 0] = rank
                following[slot, 1] = total
                following[slot, 2] = finished
                following[slot, 3] = tail_squared
                choices[i, slot] = choice
                parents[i, slot] = parent
                filled = min(filled + 1, beams)
        current, following = following, current
        active = filled

    return trace_back(choices, parents)


@njit(cache=True, nogil=True)
def fourier_indexes(candidates, derived_keys, start_key, enabled, states, choices, parents, counts,
                    start, contrastive, sign):
    """Continue Fourier beam search from the first changed candidate pool.

    Keys depend on the previously chosen sentence (``derived_keys[i - 1, choice]``),
    so the key of sentence ``i`` is only known once the path prefix is fixed. All
    beam rows are kept per sentence so a retry after a boundary failure can resume
    from the first sentence whose candidates changed.

    :param candidates: Sentence candidate vectors with stable indexes.
    :param derived_keys: Key derived from each candidate for the next sentence.
    :param start_key: Key for the first sentence.
    :param enabled: Boolean mask of candidates available at each sentence.
    :param states: Per-sentence beam rows storing rank, score sum, squared
                   coefficient norm, and squared norm of the trailing coefficient.
    :param choices: Candidate indexes for each retained beam state.
    :param parents: Predecessor beam indexes for traceback.
    :param counts: Number of retained paths at each sentence.
    :param start: First sentence to recompute. Earlier rows remain valid.
    :param contrastive: Whether to score overlapping adjacent pairs.
    :param sign: Scoring direction.
    :return: Candidate indexes along the strongest path.
    """

    length, width, dimensions = candidates.shape
    beams = states.shape[1]
    for i in range(start, length):
        following = states[i]
        active = counts[i - 1] if i else 1
        filled = 0
        for parent in range(active):
            total = squared_norm = previous_tail = 0.
            key = start_key
            if i:
                _, total, squared_norm, previous_tail = states[i - 1, parent]
                last = choices[i - 1, parent]
                key = derived_keys[i - 1, last]
                previous_key = start_key
                if i > 1:
                    earlier = choices[i - 2, parents[i - 1, parent]]
                    previous_key = derived_keys[i - 2, earlier]
            for choice in range(width):
                if not enabled[i, choice]:
                    continue
                vector = candidates[i, choice]
                contribution = combined_squared = tail = 0.
                if contrastive and i:
                    # Only the previous coefficient changes. All earlier ones are final.
                    for d in range(dimensions):
                        left = candidates[i - 1, last, d]
                        delta = vector[d] - left
                        incoming = candidates[i - 2, earlier, d] - left if i > 1 else 0.
                        combined = incoming + delta
                        combined_squared += combined * combined
                        tail += delta * delta
                        contribution += delta * (key[d] - previous_key[d])
                    # Replace the provisional trailing coefficient by its final value.
                    next_squared = max(0., (squared_norm + (combined_squared - previous_tail)) + tail)
                elif contrastive:
                    next_squared = 0.
                else:
                    for d in range(dimensions):
                        contribution += vector[d] * key[d]
                        tail += vector[d] * vector[d]
                    next_squared = squared_norm + tail

                next_total = total + contribution
                rank = -math.inf
                if next_squared > 0.:
                    rank = sign * next_total / math.sqrt(next_squared / dimensions)
                elif contrastive and i == 0:
                    # The first contrastive sentence has no pair yet; rank by key alignment.
                    projection = 0.
                    for d in range(dimensions):
                        projection += vector[d] * key[d]
                    rank = sign * projection

                slot = beam_slot(following, filled, rank)
                if slot == beams:
                    continue
                shift_rows(following, slot, filled, beams)
                shift_down(choices[i], slot, filled, beams)
                shift_down(parents[i], slot, filled, beams)
                following[slot, 0] = rank
                following[slot, 1] = next_total
                following[slot, 2] = next_squared
                following[slot, 3] = tail
                choices[i, slot] = choice
                parents[i, slot] = parent
                filled = min(filled + 1, beams)
        counts[i] = filled
        if not filled:
            return np.empty(0, dtype=np.int64)

    return trace_back(choices, parents)


@njit(cache=True, nogil=True)
def semfield_indexes(candidates, counts, key_vector, one_sided, beams):
    """Select sentence rewrites using beam search under a shared Gaussian key.

    A path is ranked by the cosine between the running sum of its sentence vectors
    and the key. In two-sided mode the first sentence fixes the direction (sign)
    that the rest of the path tries to strengthen.

    :param candidates: Candidate vectors, shape (sentences, max candidates, dimensions).
    :param counts: Number of valid candidates per sentence.
    :param key_vector: Shared Gaussian key vector.
    :param one_sided: Favor positive projections.
    :param beams: Maximum number of partial paths retained.
    :return: Selected candidate index per sentence.
    """

    length, _, dimensions = candidates.shape
    choices = np.empty((length, beams), dtype=np.int64)
    parents = np.empty_like(choices)
    # Running vector sum of each retained path.
    current = np.zeros((beams, dimensions))
    following = np.empty_like(current)
    directions = np.ones(beams)
    next_directions = np.empty(beams)
    ranks = np.empty((beams, 1))
    active = 1
    for i in range(length):
        filled = 0
        for parent in range(active):
            for choice in range(counts[i]):
                projection = squared_norm = 0.
                for d in range(dimensions):
                    value = current[parent, d] + candidates[i, choice, d]
                    projection += value * key_vector[d]
                    squared_norm += value * value
                projection = projection / math.sqrt(squared_norm) if squared_norm else 0.
                direction = directions[parent]
                if i == 0 and not one_sided:
                    direction = -1. if projection < 0. else 1.
                rank = direction * projection
                slot = beam_slot(ranks, filled, rank)
                if slot == beams:
                    continue
                shift_rows(ranks, slot, filled, beams)
                shift_rows(following, slot, filled, beams)
                shift_down(next_directions, slot, filled, beams)
                shift_down(choices[i], slot, filled, beams)
                shift_down(parents[i], slot, filled, beams)
                ranks[slot, 0] = rank
                for d in range(dimensions):
                    following[slot, d] = current[parent, d] + candidates[i, choice, d]
                next_directions[slot] = direction
                choices[i, slot] = choice
                parents[i, slot] = parent
                filled = min(filled + 1, beams)
        current, following = following, current
        directions, next_directions = next_directions, directions
        active = filled

    return trace_back(choices, parents)


@njit(cache=True, nogil=True)
def semfield_projections(vectors, key_vector):
    """Project sentence embeddings and estimate their shared-key null deviation.

    Under a random key the summed score has standard deviation ``|sum(x_i)|``; this
    returns it divided by ``sqrt(length)`` so it matches the per-sentence convention.
    The aggregate uses compensated (Neumaier) summation because nearly opposite
    embeddings can cancel and leave a tiny, otherwise inaccurate residual.

    :param vectors: Available sentence vectors, shape (sentences, dimensions).
    :param key_vector: Shared Gaussian key vector.
    :return: Per-sentence projections and effective null SD for detection.
    """

    length, dimensions = vectors.shape
    aggregate = np.zeros(dimensions)
    corrections = np.zeros(dimensions)
    scores = np.zeros(length)
    for i in range(length):
        for d in range(dimensions):
            value = vectors[i, d]
            scores[i] += value * key_vector[d]
            previous = aggregate[d]
            total = previous + value
            # Preserve small residuals when nearly opposite embeddings cancel.
            corrections[d] += ((previous - total) + value if abs(previous) >= abs(value)
                               else (value - total) + previous)
            aggregate[d] = total

    norm = 0.
    for d in range(dimensions):
        norm = math.hypot(norm, aggregate[d] + corrections[d])
    return scores, norm / math.sqrt(length)
