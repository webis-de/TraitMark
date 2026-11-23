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

from .detection import detection_statistics
from .scoring import difference, grouped_scores, random_direction


def best_path(scores, length, edits, gap_cost, sign, *, trace=False):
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
            for j in range(max((i - gaps) % 2, i - gaps), i + gaps + 1, 2):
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
                        update(following, i + 1, (j, gaps + 1, False), value - gap_cost)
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


def search_alignment(key, *, valid, length, method, overlapping, dimensions, edits, gap_cost, one_sided, trace=False):
    """Find the best path under one key."""

    rng = random.Random(key)
    directions = [random_direction(rng, dimensions) for _ in range(length + edits)]
    if method == 'contrastive':
        key_vectors = [None] + [difference(left, right)
                                for left, right in zip(directions, directions[1:])]
    else:
        key_vectors = directions
    scores = {}
    for i, vector in enumerate(valid):
        if vector is None:
            continue
        for j in range(max(0, i - edits), i + edits + 1):
            direction = key_vectors[j]
            if direction is None or (method == 'contrastive' and not overlapping and j % 2 == 0):
                continue
            score = math.sumprod(vector, direction)
            scores[i, j, True] = score
            if method == 'ordinary':
                scores[i, j, False] = score

    # The null keys receive exactly the same offset/gap/sign search as the
    # real key, so the empirical rank accounts for selecting the best path.
    result = best_path(scores, length, edits, gap_cost, 1, trace=trace)
    if not one_sided:
        negative = best_path(scores, length, edits, gap_cost, -1, trace=trace)
        if negative[0] > result[0]:
            result = negative
    return *result, directions


def scoring_workers(n_jobs, task_count):
    """Create a scoring pool, with interrupts handled by the parent."""

    workers = min(n_jobs, task_count)
    if workers <= 1:
        return nullcontext()
    return multiprocessing.get_context('spawn').Pool(
        workers, initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN),
    )


def count_exceedances(count, *, search, score):
    """Score a chunk of independent random comparison keys."""

    rng = random.SystemRandom()
    return sum(search(rng.getrandbits(128))[0] >= score for _ in range(count))


def detect_aligned(vectors, method, pairing, dimensions, seed, alpha, one_sided, edits, resamples, *,
                   n_jobs=1):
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

    search = partial(search_alignment, valid=valid, length=length, method=method, overlapping=overlapping,
                     dimensions=dimensions, edits=edits, gap_cost=gap_cost, one_sided=one_sided)
    score, (matches, gaps), directions = search(seed, trace=True)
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
    if statistics['z_score'] is not None:
        compare = partial(count_exceedances, search=search, score=score)
        with scoring_workers(n_jobs, resamples) as workers:
            if workers is None:
                exceedances = compare(resamples)
            else:
                chunks = min(n_jobs, resamples)
                size, extra = divmod(resamples, chunks)
                exceedances = sum(workers.map(compare, [size + (i < extra) for i in range(chunks)]))
        p_value = (1 + exceedances) / (1 + resamples)
        statistics.update(p_value=p_value, rejected=p_value <= alpha)
    statistics.update(alignment_score=score, alignment_gaps=gaps, alignment_resamples=resamples)
    return statistics
