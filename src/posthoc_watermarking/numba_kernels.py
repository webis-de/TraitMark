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

"""Compiled numerical kernels for alignment and beam scoring."""

import math
from functools import cache

import numpy as np
from numba import njit


@cache
def warm_alignment():
    """Populate the on-disk cache before multiple scoring processes start."""

    vectors = np.zeros((1, 1))
    scores = np.empty((1, 3))
    band_scores(vectors, np.ones(1, dtype=np.bool_), np.zeros((2, 1)), scores, 1, False, False)
    best_band_score(scores, np.empty((2, 2, 3, 2)), 1, 1, 1., 1, False)


@njit(cache=True, nogil=True)
def band_scores(vectors, present, keys, scores, drift, contrastive, overlapping):
    """Fill the match scores for offsets in the alignment band."""

    length, dimensions = vectors.shape
    scores.fill(0.)
    fixed = 0.
    for i in range(length):
        if not present[i]:
            continue
        for j in range(max(0, i - drift), i + drift + 1):
            if contrastive and (j == 0 or (not overlapping and j % 2 == 0)):
                continue
            score = 0.
            for d in range(dimensions):
                direction = keys[j, d]
                if contrastive:
                    direction = keys[j - 1, d] - direction
                score += vectors[i, d] * direction
            scores[i, j - i + drift] = score
            if j == i:
                fixed += score
    return fixed


@njit(cache=True, nogil=True)
def best_band_score(scores, work, edits, drift, gap_cost, sign, contrastive):
    """Score a path using rolling rows indexed by gap count, offset, and adjacency."""

    current, following = work[0], work[1]
    current.fill(-math.inf)
    current[0, drift, 0] = 0.
    for i in range(len(scores)):
        following.fill(-math.inf)
        for gaps in range(edits + 1):
            radius = min(gaps, drift)
            lower = max(-i, -radius)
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
                        if offset > -drift:
                            following[gaps + 1, column - 1, 0] = max(following[gaps + 1, column - 1, 0], skipped)
                        if offset < drift:
                            current[gaps + 1, column + 1, 0] = max(current[gaps + 1, column + 1, 0], skipped)
        current, following = following, current
    return current.max()


@njit(cache=True, nogil=True)
def overlapping_indexes(candidates, counts, directions, beams):
    """Keep beam scores incrementally and reconstruct the winning candidate indexes."""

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
                        delta = left - candidates[i, choice, d]
                        incoming = left - candidates[i - 2, earlier, d] if has_previous_pair else 0.
                        coefficient = incoming + delta
                        coefficient_squared += coefficient * coefficient
                        tail_squared += delta * delta
                        pair_score += delta * (directions[i - 1, d] - directions[i, d])
                    finished += coefficient_squared
                    total += pair_score
                else:
                    finished += current[parent, 3]
                variance = (finished + tail_squared) / dimensions
                if variance > 0.:
                    rank = total / math.sqrt(variance)
                else:
                    rank = 0.
                    if counts[i]:
                        for d in range(dimensions):
                            rank += candidates[i, choice, d] * directions[i, d]

                # Insert after ties to keep Python's beam expansion order.
                slot = filled
                while slot > 0 and rank > following[slot - 1, 0]:
                    slot -= 1
                if slot == beams:
                    continue
                for dest in range(min(filled, beams - 1), slot, -1):
                    for field in range(4):
                        following[dest, field] = following[dest - 1, field]
                    choices[i, dest] = choices[i, dest - 1]
                    parents[i, dest] = parents[i, dest - 1]
                following[slot, 0] = rank
                following[slot, 1] = total
                following[slot, 2] = finished
                following[slot, 3] = tail_squared
                choices[i, slot] = choice
                parents[i, slot] = parent
                filled = min(filled + 1, beams)
        current, following = following, current
        active = filled

    indexes = np.empty(length, dtype=np.int64)
    slot = 0
    for i in range(length - 1, -1, -1):
        indexes[i] = choices[i, slot]
        slot = parents[i, slot]
    return indexes
