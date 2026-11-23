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
from functools import partial

import numpy as np

from .detection import detection_statistics
from .numba_kernels import band_scores, best_band_score, warm_alignment
from .scoring import difference, grouped_scores, random_direction, score_vectors


FIXED_PATH_WEIGHT = .8
EDIT_SEARCH_WEIGHT = .2
DEFAULT_ALIGNMENT_DRIFT = 2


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


def search_alignment(key, *, length, method, overlapping, dimensions, edits, drift, gap_cost, one_sided,
                     workspace, trace=False):
    """Find the best path under one key."""

    rng = random.Random(key)
    directions = [random_direction(rng, dimensions) for _ in range(length + drift)]
    contrastive = method == 'contrastive'
    vectors, present, band, work = workspace
    fixed_score = band_scores(vectors, present, np.asarray(directions), band, drift, contrastive, overlapping)
    if not trace:
        score = best_band_score(band, work, edits, drift, gap_cost, 1, contrastive)
        if not one_sided:
            fixed_score = abs(fixed_score)
            score = max(score, best_band_score(band, work, edits, drift, gap_cost, -1, contrastive))
        return score, None, None, fixed_score

    # Reconstruct the observed path with native floats so the report and its
    # rejection decision use JSON-serializable scalar types.
    scores = {(i, i + column - drift, adjacent): float(value)
              for i, row in enumerate(band) for column, value in enumerate(row)
              for adjacent in ((True,) if contrastive else (True, False))}

    # The null keys receive exactly the same offset/gap/sign search as the
    # real key, so the empirical rank accounts for selecting the best path.
    result = best_path(scores, length, edits, gap_cost, 1, drift=drift, trace=trace)
    if not one_sided:
        fixed_score = abs(fixed_score)
        negative = best_path(scores, length, edits, gap_cost, -1, drift=drift, trace=trace)
        if negative[0] > result[0]:
            result = negative
    return *result, directions, fixed_score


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


def count_exceedances(count, *, search, score, fixed_score):
    """Score a chunk of independent random comparison keys."""

    rng = random.SystemRandom()
    fixed_hits = search_hits = 0
    for _ in range(count):
        comparison, _, _, fixed_comparison = search(rng.getrandbits(128))
        fixed_hits += fixed_comparison >= fixed_score
        search_hits += comparison >= score
    return fixed_hits, search_hits


def detect_aligned(vectors, method, pairing, dimensions, seed, alpha, one_sided, edits, resamples, *,
                   drift=DEFAULT_ALIGNMENT_DRIFT, n_jobs=1):
    """Calibrate the winning alignment against the same search with random keys."""

    length = len(vectors)
    overlapping = pairing == 'overlapping'
    gap_cost = 1 / math.sqrt(dimensions)
    if method == 'contrastive':
        # A contrastive observation is the difference of adjacent sentence
        # embeddings. Position zero has no preceding sentence to pair with.
        valid = [None] + [difference(left, right) if left is not None and right is not None else None
                          for left, right in zip(vectors, vectors[1:])]
    else:
        valid = vectors

    drift = min(drift, edits)
    dense = np.zeros((length, dimensions))
    present = np.zeros(length, dtype=np.bool_)
    for i, vector in enumerate(valid[:length]):
        if vector is not None:
            dense[i] = vector
            present[i] = True
    band = np.empty((length, 2 * drift + 1))
    work = np.empty((2, edits + 1, 2 * drift + 1, 2))
    workspace = (dense, present, band, work)

    search = partial(search_alignment, length=length, method=method, overlapping=overlapping,
                     dimensions=dimensions, edits=edits, drift=drift, gap_cost=gap_cost,
                     one_sided=one_sided, workspace=workspace)
    score, (matches, gaps), directions, fixed_score = search(seed, trace=True)
    # Rebuild the chosen path for grouped_scores. Insert separators wherever a
    # contrastive pair was broken so its score cannot bridge an edit.
    aligned, aligned_directions, anchors = [], [], []
    previous = None
    for i, j in matches:
        if method == 'contrastive' and previous is not None:
            old_i, old_j = previous
            if i != old_i + 1 or j != old_j + 1 or (not overlapping and j % 2 == 0):
                aligned.append(None)
                aligned_directions.append(None)
                anchors.append(None)
        aligned.append(vectors[i])
        aligned_directions.append(directions[j])
        anchors.append(j)
        previous = i, j
    observations, null_sd = grouped_scores(aligned, aligned_directions, anchors, method, dimensions)

    statistics = detection_statistics(observations, null_sd, method, seed, alpha, one_sided=one_sided)
    if method == 'contrastive' and not overlapping:
        paired_length = length - length % 2
        fixed_observations, fixed_sd = score_vectors(vectors[:paired_length], directions[:paired_length],
                                                    method, dimensions)
    else:
        fixed_observations, fixed_sd = grouped_scores(vectors, directions[:length], range(length), method, dimensions)
    fixed_statistics = detection_statistics(fixed_observations, fixed_sd, method, seed, alpha, one_sided=one_sided)
    search_estimable = statistics['z_score'] is not None
    fixed_estimable = fixed_statistics['z_score'] is not None
    if not search_estimable and fixed_estimable:
        statistics = fixed_statistics

    fixed_p = search_p = None
    if search_estimable or fixed_estimable:
        compare = partial(count_exceedances, search=search, score=score, fixed_score=fixed_score)
        with scoring_workers(n_jobs, resamples, alignment=True) as workers:
            if workers is None:
                fixed_hits, search_hits = compare(resamples)
            else:
                chunks = min(n_jobs, resamples)
                size, extra = divmod(resamples, chunks)
                counts = workers.map(compare, [size + (i < extra) for i in range(chunks)])
                fixed_hits, search_hits = map(sum, zip(*counts, strict=True))
        fixed_p = (1 + fixed_hits) / (1 + resamples) if fixed_estimable else None
        search_p = (1 + search_hits) / (1 + resamples) if search_estimable else None
        # Weighted Bonferroni keeps the combined false-positive rate at alpha.
        p_value = min(1., (fixed_p or 1.) / FIXED_PATH_WEIGHT, (search_p or 1.) / EDIT_SEARCH_WEIGHT)
        statistics.update(p_value=p_value, rejected=p_value <= alpha)
    statistics.update(alignment_score=score, alignment_gaps=gaps, alignment_resamples=resamples,
                      alignment_fixed_p_value=fixed_p, alignment_search_p_value=search_p,
                      alignment_fixed_z_score=fixed_statistics['z_score'])
    return statistics
