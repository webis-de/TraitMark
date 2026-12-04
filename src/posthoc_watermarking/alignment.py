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
import multiprocessing
import random
import signal
from contextlib import nullcontext
from statistics import fmean

import numpy as np
from numba import config, get_num_threads, set_num_threads

from .detection import detection_statistics, random_key_p_value
from .numba_kernels import band_scores, comparison_hits, parallel_comparison_hits, warm_alignment
from .scoring import contrast_null_variance, difference, grouped_scores, random_key_vector, score_vectors

FIXED_PATH_WEIGHT = .05
EDIT_SEARCH_WEIGHT = .95
DEFAULT_ALIGNMENT_EDITS = 8
DEFAULT_ALIGNMENT_DRIFT = 5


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
        for gaps in range(edits + 1):
            radius = min(gaps, drift)
            lower = max(0, i - radius)
            # Each gap changes the offset by one, so j - i and gaps have the same parity.
            first = lower + (i - gaps - lower) % 2
            for j in range(first, i + radius + 1, 2):
                for adjacent in (True, False):
                    state = (j, gaps, adjacent)
                    value = current.get(state)
                    if value is None:
                        continue
                    if i == length:
                        if value > best:
                            best, end = value, (i, *state)
                        continue

                    def update(row, next_i, key, total):
                        if total > row.get(key, -math.inf):
                            row[key] = total
                            if parents is not None:
                                parents[(next_i, *key)] = (i, *state)

                    # Match the next observed item to the next key item.
                    update(following, i + 1, (j + 1, gaps, True), value + sign * scores.get((i, j, adjacent), 0.))
                    if gaps < edits:
                        # Skip a key position (text deletion), or skip an observed
                        # position (text insertion), paying per gap.
                        if j - i > -drift:
                            update(following, i + 1, (j, gaps + 1, False), value - gap_cost)
                        if j - i < drift:
                            update(current, i, (j + 1, gaps + 1, False), value - gap_cost)
        current = following

    if parents is None:
        return best, None
    matches = []
    gaps = end[2]
    while end != start:
        previous = parents[end]
        if end[3]:
            matches.append((previous[0], previous[1]))
        end = previous
    return best, (list(reversed(matches)), gaps)


def trace_alignment(key, vectors, present, edits, drift, gap_cost, contrastive, overlapping, one_sided):
    """Find and trace the best path under the observed key."""

    length, dimensions = vectors.shape
    rng = random.Random(key)
    key_vectors = [random_key_vector(rng, dimensions) for _ in range(length + drift)]
    band = np.empty((length, 2 * drift + 1))
    fixed_score = band_scores(vectors, present, np.asarray(key_vectors), band, drift, contrastive, overlapping)

    # Reconstruct the observed path with native floats so the report and its
    # rejection decision use JSON-serializable scalar types.
    scores = {(i, i + column - drift, adjacent): float(value)
              for i, row in enumerate(band) for column, value in enumerate(row)
              for adjacent in ((True,) if contrastive else (True, False))}

    # The null keys receive exactly the same offset/gap/sign search as the
    # real key, so the empirical rank accounts for selecting the best path.
    result = best_path(scores, length, edits, gap_cost, 1, drift=drift, trace=True)
    if not one_sided:
        fixed_score = abs(fixed_score)
        negative = best_path(scores, length, edits, gap_cost, -1, drift=drift, trace=True)
        if negative[0] > result[0]:
            result = negative
    return *result, key_vectors, fixed_score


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
                        score, fixed_score, resamples, n_jobs):
    """Generate and score comparison keys in bounded groups."""

    length, dimensions = vectors.shape
    key_shape = (length + drift, dimensions)
    # Limit each worker's temporary Gaussian array to about 8 MiB.
    block_size = max(1, (1 << 20) // math.prod(key_shape))
    workers = min(n_jobs, resamples, block_size, config.NUMBA_NUM_THREADS)
    rng = np.random.default_rng()
    fixed_hits = search_hits = 0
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
                    score, fixed_score)
            if workers > 1 and count > 1:
                fixed, search = parallel_comparison_hits(*args, min(workers, count))
            else:
                fixed, search = comparison_hits(*args)
            fixed_hits += fixed
            search_hits += search
    finally:
        if previous_threads is not None:
            set_num_threads(previous_threads)
    return fixed_hits, search_hits


def detect_aligned(vectors, scoring, pairing, dimensions, seed, alpha, one_sided, edits, resamples, *,
                   drift=DEFAULT_ALIGNMENT_DRIFT, n_jobs=1):
    """Calibrate the winning alignment against the same search with random keys."""

    length = len(vectors)
    overlapping = pairing == 'overlapping'
    contrastive = scoring == 'contrastive'
    gap_cost = 1 / math.sqrt(dimensions)
    if contrastive:
        # A contrastive observation is the difference of adjacent sentence
        # embeddings. Position zero has no preceding sentence to pair with.
        valid = [None] + [difference(right, left) if left is not None and right is not None else None
                          for left, right in zip(vectors, vectors[1:])]
        # Any adjacent pair may become eligible after an alignment shift.
        variances = [contrast_null_variance(delta, dimensions) for delta in valid if delta is not None]
        if variances:
            gap_cost = math.sqrt(fmean(variances))
    else:
        valid = vectors

    drift = min(drift, edits)
    dense = np.zeros((length, dimensions))
    present = np.zeros(length, dtype=np.bool_)
    for i, vector in enumerate(valid[:length]):
        if vector is not None:
            dense[i] = vector
            present[i] = True
    score, (matches, gaps), key_vectors, fixed_score = trace_alignment(
        seed, dense, present, edits, drift, gap_cost, contrastive, overlapping, one_sided,
    )
    # Rebuild the chosen path for grouped_scores. Insert separators wherever a
    # contrastive pair was broken so its score cannot bridge an edit.
    aligned, aligned_key_vectors, anchors = [], [], []
    previous = None
    for i, j in matches:
        if scoring == 'contrastive' and previous is not None:
            old_i, old_j = previous
            if i != old_i + 1 or j != old_j + 1 or (not overlapping and j % 2 == 0):
                aligned.append(None)
                aligned_key_vectors.append(None)
                anchors.append(None)
        aligned.append(vectors[i])
        aligned_key_vectors.append(key_vectors[j])
        anchors.append(j)
        previous = i, j
    observations, null_sd = grouped_scores(aligned, aligned_key_vectors, anchors, scoring, dimensions)

    statistics = detection_statistics(observations, null_sd, scoring, seed, alpha, one_sided=one_sided)
    if scoring == 'contrastive' and not overlapping:
        paired_length = length - length % 2
        fixed_observations, fixed_sd = score_vectors(vectors[:paired_length], key_vectors[:paired_length],
                                                     scoring, dimensions)
    else:
        fixed_observations, fixed_sd = grouped_scores(vectors, key_vectors[:length], range(length), scoring, dimensions)
    fixed_statistics = detection_statistics(fixed_observations, fixed_sd, scoring, seed, alpha, one_sided=one_sided)
    search_estimable = statistics['z_score'] is not None
    fixed_estimable = fixed_statistics['z_score'] is not None
    if not search_estimable and fixed_estimable:
        statistics = fixed_statistics

    fixed_p = search_p = None
    if search_estimable or fixed_estimable:
        fixed_hits, search_hits = calibrate_alignment(
            dense, present, edits, drift, gap_cost, contrastive, overlapping, one_sided,
            score, fixed_score, resamples, n_jobs,
        )
        fixed_p = random_key_p_value(fixed_hits, resamples) if fixed_estimable else None
        search_p = random_key_p_value(search_hits, resamples) if search_estimable else None
        # Weighted Bonferroni keeps the combined false-positive rate at alpha.
        p_value = min(1., (fixed_p or 1.) / FIXED_PATH_WEIGHT, (search_p or 1.) / EDIT_SEARCH_WEIGHT)
        statistics.update(p_value=p_value, rejected=p_value <= alpha)
    statistics.update(alignment_score=score, alignment_gaps=gaps, alignment_gap_cost=gap_cost,
                      alignment_resamples=resamples,
                      alignment_fixed_p_value=fixed_p, alignment_search_p_value=search_p,
                      alignment_fixed_z_score=fixed_statistics['z_score'])
    return statistics
