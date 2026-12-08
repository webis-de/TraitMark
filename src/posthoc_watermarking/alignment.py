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

"""Edit-tolerant detection for positional keys.

Insertions and deletions shift sentences against their positional keys. Detection therefore
searches a banded alignment between observed sentences ``i`` and key positions ``j`` that
maximizes the signed score minus a cost per gap. Because the best path is selected after looking
at the scores, its z-score is optimistic; the p-value instead comes from running the identical
search with random comparison keys (a Monte Carlo rank test).
"""

import math
import multiprocessing
import random
import signal
from contextlib import nullcontext
from statistics import fmean

import numpy as np
from numba import config, get_num_threads, set_num_threads

from .defaults import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_GAP_COST
from .detection import detection_statistics, random_key_p_value
from .numba_kernels import band_scores, comparison_hits, parallel_comparison_hits, warm_alignment
from .scoring import contrast_null_variance, difference, grouped_scores, random_key_vector

# Upper bound on random values drawn per calibration block (8 MiB of float64 per worker).
_MAX_BLOCK_VALUES = 1 << 20


def _band_cells(i, edits, drift):
    """Yield the ``(key index, gaps)`` cells of observed layer ``i`` that a path can reach.

    After ``gaps`` edits the offset ``j - i`` is at most ``min(gaps, drift)`` in magnitude. Each
    gap changes the offset by one, so ``j - i`` and ``gaps`` have the same parity.
    """

    for gaps in range(edits + 1):
        radius = min(gaps, drift)
        lower = max(0, i - radius)
        first = lower + (i - gaps - lower) % 2
        for j in range(first, i + radius + 1, 2):
            yield j, gaps


def _relax(row, next_i, key, total, parents, origin):
    """Store ``total`` for state ``key`` of a layer if it improves it, recording the parent state."""

    if total > row.get(key, -math.inf):
        row[key] = total
        if parents is not None:
            parents[(next_i, *key)] = origin


def _trace_matches(parents, start, end):
    """Follow parent links back from ``end`` and return the matched ``(i, j)`` pairs in order."""

    matches = []
    while end != start:
        previous = parents[end]
        # A state whose adjacency flag is set was reached by a match from its parent.
        if end[3]:
            matches.append((previous[0], previous[1]))
        end = previous
    return list(reversed(matches))


def best_path(scores, length, edits, gap_cost, sign, *, drift, trace=False):
    """Maximize signed score minus gap costs over a band of the alignment grid."""

    # Each layer fixes the observed-text index. A state records the key index,
    # total gaps, and whether the previous move was a match. The last flag
    # prevents contrastive scores from crossing an insertion or deletion.
    start = (0, 0, 0, False)
    current = {(0, 0, False): 0.}
    parents = {} if trace else None
    best = -math.inf
    end = start
    for i in range(length + 1):
        following = {}
        # Cells are visited in order of increasing gaps, so deletions relaxed into ``current``
        # (which always add a gap) are still visited later in this same layer.
        for j, gaps in _band_cells(i, edits, drift):
            for adjacent in (True, False):
                state = (j, gaps, adjacent)
                value = current.get(state)
                if value is None:
                    continue
                if i == length:
                    if value > best:
                        best, end = value, (i, *state)
                    continue

                origin = (i, *state)
                # Match the next observed item to the next key item.
                _relax(following, i + 1, (j + 1, gaps, True), value + sign * scores.get((i, j, adjacent), 0.),
                       parents, origin)
                if gaps < edits:
                    # Skip an observed item (text insertion): the offset j - i decreases.
                    if j - i > -drift:
                        _relax(following, i + 1, (j, gaps + 1, False), value - gap_cost, parents, origin)
                    # Skip a key item (text deletion): the offset j - i increases.
                    if j - i < drift:
                        _relax(current, i, (j + 1, gaps + 1, False), value - gap_cost, parents, origin)
        current = following

    if parents is None:
        return best, None
    return best, (_trace_matches(parents, start, end), end[2])


def trace_alignment(key, vectors, present, edits, drift, gap_cost, contrastive, overlapping, one_sided):
    """Find and trace the best path under the observed key."""

    length, dimensions = vectors.shape
    rng = random.Random(key)
    # Deletions can shift observed sentences up to ``drift`` positions past the end of the text.
    key_vectors = [random_key_vector(rng, dimensions) for _ in range(length + drift)]
    # band[i, column] is the score of observed item i against key j = i + column - drift.
    band = np.empty((length, 2 * drift + 1))
    band_scores(vectors, present, np.asarray(key_vectors), band, drift, contrastive, overlapping)

    # Reconstruct the observed path with native floats so the report and its
    # rejection decision use JSON-serializable scalar types.
    scores = {(i, i + column - drift, adjacent): float(value)
              for i, row in enumerate(band) for column, value in enumerate(row)
              for adjacent in ((True,) if contrastive else (True, False))}

    # The null keys receive exactly the same offset/gap/sign search as the
    # real key, so the empirical rank accounts for selecting the best path.
    result = best_path(scores, length, edits, gap_cost, 1, drift=drift, trace=True)
    if not one_sided:
        negative = best_path(scores, length, edits, gap_cost, -1, drift=drift, trace=True)
        if negative[0] > result[0]:
            result = negative
    return *result, key_vectors


def scoring_workers(n_jobs, task_count, *, alignment=False):
    """Create a scoring pool, with interrupts handled by the parent."""

    workers = min(n_jobs, task_count)
    if workers <= 1:
        return nullcontext()
    if alignment:
        warm_alignment()
    return multiprocessing.get_context('spawn').Pool(
        workers, initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN),
    )


def calibrate_alignment(vectors, present, edits, drift, gap_cost, contrastive, overlapping, one_sided,
                        score, resamples, n_jobs):
    """Generate and score comparison keys in bounded groups."""

    length, dimensions = vectors.shape
    key_shape = (length + drift, dimensions)
    block_size = max(1, _MAX_BLOCK_VALUES // math.prod(key_shape))
    workers = min(n_jobs, resamples, block_size, config.NUMBA_NUM_THREADS)
    rng = np.random.default_rng()
    search_hits = 0
    # Numba's thread count is process-global; restore it afterwards.
    previous_threads = None
    if workers > 1:
        previous_threads = get_num_threads()
        set_num_threads(workers)
    try:
        for start in range(0, resamples, block_size):
            count = min(block_size, resamples - start)
            # Normalized independent Gaussians give the same null distribution
            # as the seeded generator used to produce observed key vectors.
            keys = rng.standard_normal((count, *key_shape))
            args = (vectors, present, keys, edits, drift, gap_cost, contrastive, overlapping, one_sided,
                    score)
            if workers > 1 and count > 1:
                search = parallel_comparison_hits(*args, min(workers, count))
            else:
                search = comparison_hits(*args)
            search_hits += search
    finally:
        if previous_threads is not None:
            set_num_threads(previous_threads)
    return search_hits


def _contrastive_observations(vectors, dimensions):
    """Return adjacent-pair embedding differences and their mean null SD for contrastive scoring."""

    # A contrastive observation is the difference of adjacent sentence
    # embeddings. Position zero has no preceding sentence to pair with.
    valid = [None] + [difference(right, left) if left is not None and right is not None else None
                      for left, right in zip(vectors, vectors[1:])]
    # Any adjacent pair may become eligible after an alignment shift.
    variances = [contrast_null_variance(delta, dimensions) for delta in valid if delta is not None]
    null_sd = math.sqrt(fmean(variances)) if variances else None
    return valid, null_sd


def _dense_observations(observations, length, dimensions):
    """Pack optional observation vectors into a zero-filled array and a presence mask."""

    dense = np.zeros((length, dimensions))
    present = np.zeros(length, dtype=np.bool_)
    for i, vector in enumerate(observations[:length]):
        if vector is not None:
            dense[i] = vector
            present[i] = True
    return dense, present


def _aligned_sequence(matches, vectors, key_vectors, scoring, overlapping):
    """Rebuild the matched sentences, keys, and anchors along an alignment path for grouped_scores."""

    # Insert separators wherever a contrastive pair was broken so its score cannot bridge an edit.
    aligned, aligned_key_vectors, anchors = [], [], []
    previous = None
    for i, j in matches:
        if scoring == 'contrastive' and previous is not None:
            old_i, old_j = previous
            # Disjoint pairs are (2k, 2k + 1) in key positions, so an even j always starts a new pair.
            if i != old_i + 1 or j != old_j + 1 or (not overlapping and j % 2 == 0):
                aligned.append(None)
                aligned_key_vectors.append(None)
                anchors.append(None)
        aligned.append(vectors[i])
        aligned_key_vectors.append(key_vectors[j])
        anchors.append(j)
        previous = i, j
    return aligned, aligned_key_vectors, anchors


def detect_aligned(vectors, scoring, pairing, dimensions, seed, alpha, one_sided, edits, resamples, *,
                   drift=DEFAULT_ALIGNMENT_DRIFT, n_jobs=1):
    """Calibrate the winning alignment against the same search with random keys."""

    length = len(vectors)
    overlapping = pairing == 'overlapping'
    contrastive = scoring == 'contrastive'
    # A gap costs DEFAULT_ALIGNMENT_GAP_COST null SDs of a single observation, so skipping an item
    # only pays off if it gains at least that much score.
    null_sd = 1 / math.sqrt(dimensions)
    if contrastive:
        valid, contrastive_null_sd = _contrastive_observations(vectors, dimensions)
        if contrastive_null_sd is not None:
            null_sd = contrastive_null_sd
    else:
        valid = vectors
    gap_cost = DEFAULT_ALIGNMENT_GAP_COST * null_sd

    drift = min(drift, edits)
    dense, present = _dense_observations(valid, length, dimensions)
    score, (matches, gaps), key_vectors = trace_alignment(
        seed, dense, present, edits, drift, gap_cost, contrastive, overlapping, one_sided,
    )
    aligned, aligned_key_vectors, anchors = _aligned_sequence(matches, vectors, key_vectors, scoring, overlapping)
    observations, null_sd = grouped_scores(aligned, aligned_key_vectors, anchors, scoring, dimensions)

    statistics = detection_statistics(observations, null_sd, scoring, seed, alpha, one_sided=one_sided)
    search_estimable = statistics['z_score'] is not None
    if search_estimable:
        # Replace the optimistic normal p-value with the rank among random-key searches.
        search_hits = calibrate_alignment(
            dense, present, edits, drift, gap_cost, contrastive, overlapping, one_sided,
            score, resamples, n_jobs,
        )
        p_value = random_key_p_value(search_hits, resamples)
        statistics.update(p_value=p_value, rejected=p_value <= alpha)
    statistics.update(alignment_score=score, alignment_gaps=gaps, alignment_gap_cost=gap_cost,
                      alignment_resamples=resamples)
    return statistics
