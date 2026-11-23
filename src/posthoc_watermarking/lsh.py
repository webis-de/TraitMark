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

import hashlib
import hmac
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest

from .scoring import grouped_scores


@dataclass
class _Beam:
    indexes: tuple
    vectors: tuple
    anchor: int | None
    next_anchor: int | None
    key_vector: tuple | None
    total: float
    coefficients: dict
    squared_norm: float


def normalized(values):
    """Normalize an LSH vector."""

    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError('LSH requires finite, nonzero embeddings.')
    return tuple(value / norm for value in values)


@lru_cache(maxsize=32)
def hyperplanes(dimensions: int, bits: int) -> tuple:
    """Generate public LSH hyperplanes independently of the secret key."""

    rng = random.Random(f'posthoc-watermarking:lsh-planes:v1:{dimensions}:{bits}')
    return tuple(normalized([rng.gauss(0, 1) for _ in range(dimensions)]) for _ in range(bits))


class SemanticLSH:
    '''SemStamp-like public semantic partitions with separately derived watermark key vectors.

    Inputs are unit sentence embeddings. Only the previous emitted sentence's
    partition seeds a key vector. The seed uses local context to let synchronization
    recover after edits.
    '''

    def __init__(self, seed: int, dimensions: int, bits: int = 3, margin: float = .02):
        """Initialize the LSH key and partition settings."""

        if dimensions < 1 or not 1 <= bits <= 64 or not math.isfinite(margin) or not 0 <= margin <= 1:
            raise ValueError('Invalid LSH dimensions, bit count, or margin.')
        self.seed, self.dimensions, self.bits, self.margin = seed, dimensions, bits, margin
        self.planes = hyperplanes(dimensions, bits)
        self._key_vectors = {}

    def projections(self, vector):
        """Project an embedding onto the LSH hyperplanes."""

        if len(vector) != self.dimensions:
            raise ValueError('LSH embedding has the wrong dimension.')
        vector = normalized(vector)
        return [math.sumprod(vector, plane) for plane in self.planes]

    def signature(self, vector) -> int:
        """Compute the semantic partition signature of an embedding."""

        return sum((projection > 0) << index for index, projection in enumerate(self.projections(vector)))

    def stable(self, vector) -> bool:
        """Check whether an embedding is sufficiently far from partition boundaries."""

        return min(abs(value) for value in self.projections(vector)) >= self.margin

    def key_vector(self, anchor: int | None):
        """Derive the key vector for an LSH anchor."""

        if anchor not in self._key_vectors:
            label = 'start' if anchor is None else str(anchor)
            message = f'posthoc-watermarking:lsh-direction:v1:{self.dimensions}:{self.bits}:{label}'.encode()
            digest = hmac.new(str(self.seed).encode(), message, hashlib.sha256).digest()
            rng = random.Random(int.from_bytes(digest, 'big'))
            self._key_vectors[anchor] = normalized([rng.gauss(0, 1) for _ in range(self.dimensions)])
        return self._key_vectors[anchor]

    def chain(self, vectors):
        """Derive anchors and key vectors for a sequence of embeddings."""

        if not vectors:
            return [], []
        anchors = [None]
        key_vectors = [self.key_vector(None)]
        for vector in vectors[:-1]:
            # An unavailable predecessor is a gap, while a real start uses the start key.
            anchor = self.signature(vector) if vector is not None else None
            anchors.append(anchor)
            key_vectors.append(self.key_vector(anchor) if anchor is not None else None)
        return anchors, key_vectors

    def score(self, vectors, scoring: str):
        '''Return local scores and an SD accounting for their shared randomness.

        Conditional on fixed text and public hashes, the score sum is a linear
        combination of independent isotropic key vectors. Combine all
        coefficients for each hash before computing variance to account for collisions and overlapping edges.
        '''

        anchors, key_vectors = self.chain(vectors)
        return grouped_scores(vectors, key_vectors, anchors, scoring, self.dimensions)

    def _greedy_select(self, originals, candidates, scoring: str, sign: int):
        """Select LSH candidates greedily."""

        chosen, indexes = [], []
        previous_key_vector = None
        fallback = 0
        for original, alternatives in zip(originals, candidates, strict=True):
            anchor = self.signature(chosen[-1]) if chosen else None
            key_vector = self.key_vector(anchor)
            objective = key_vector if scoring == 'ordinary' or not chosen else tuple(
                a - b for a, b in zip(key_vector, previous_key_vector, strict=True))
            stable = [i for i, vector in enumerate(alternatives) if self.stable(vector)]

            if stable:
                index = max(stable, key=lambda i: sign * math.sumprod(alternatives[i], objective))
                vector = alternatives[index]
            else:
                index, vector = -1, original
                fallback += 1
            indexes.append(index)
            chosen.append(vector)
            previous_key_vector = key_vector
        return indexes, chosen, fallback

    def select(self, originals, candidates, scoring: str, sign: int, beams: int = 16):
        '''Search candidate sequences using key vectors derived from local hashes.

        Prefixes are ranked by signed score divided by their grouped null SD.
        Keep the greedy completion as a baseline because pruning is approximate.
        A width of one explicitly selects the original greedy algorithm.
        '''

        if beams < 1:
            raise ValueError('LSH beam count must be positive.')
        greedy = self._greedy_select(originals, candidates, scoring, sign)
        if beams == 1 or not originals:
            return greedy

        paths = [_Beam((), (), None, None, None, 0., {}, 0.)]

        def rank(path):
            """Rank a candidate path by its current watermark strength."""

            if not path.squared_norm:
                # No contrastive edge exists for the first sentence yet.
                if scoring == 'contrastive' and len(path.indexes) == 1:
                    return sign * math.sumprod(path.vectors[-1], path.key_vector)
                return -math.inf
            return sign * path.total / math.sqrt(path.squared_norm / self.dimensions)

        for original, alternatives in zip(originals, candidates, strict=True):
            pool = [(i, vector, self.signature(vector)) for i, vector in enumerate(alternatives)
                    if self.stable(vector)]
            if not pool:
                pool = [(-1, original, self.signature(original))]

            expanded = []
            for path in paths:
                anchor = path.next_anchor
                key_vector = self.key_vector(anchor)

                for index, vector, next_anchor in pool:
                    total = path.total
                    updates = []
                    if scoring == 'ordinary':
                        total += math.sumprod(vector, key_vector)
                        updates = [(anchor, vector)]
                    elif path.vectors and path.anchor != anchor:
                        delta = tuple(a - b for a, b in zip(path.vectors[-1], vector, strict=True))
                        total += math.sumprod(delta, tuple(a - b for a, b in
                                                           zip(path.key_vector, key_vector, strict=True)))
                        updates = [(path.anchor, delta), (anchor, tuple(-value for value in delta))]
                    coefficients = path.coefficients.copy()
                    squared_norm = path.squared_norm

                    for key, delta in updates:
                        old = coefficients.get(key, (0.,) * self.dimensions)
                        new = tuple(a + b for a, b in zip(old, delta, strict=True))
                        squared_norm += math.sumprod(new, new) - math.sumprod(old, old)
                        coefficients[key] = new
                    expanded.append(_Beam((*path.indexes, index), (*path.vectors, vector), anchor,
                                          next_anchor, key_vector, total, coefficients, max(0., squared_norm)))
            paths = nlargest(beams, expanded, key=rank)

        def strength(choice):
            """Measure the watermark strength of a candidate selection."""

            scores, sd = self.score(choice[1], scoring)
            return sign * sum(scores) / (sd * math.sqrt(len(scores))) if scores and sd else -math.inf

        choices = [greedy, *[(list(path.indexes), list(path.vectors), path.indexes.count(-1)) for path in paths]]
        return max(choices, key=strength)


def metadata(bits: int, margin: float, scoring: str) -> dict:
    """Describe LSH settings in detection output."""

    return {'lsh': True, 'lsh_bits': bits, 'lsh_margin': margin,
            'score_unit': 'sentence' if scoring == 'ordinary' else 'adjacent pair',
            'null_variance_mode': 'grouped-directions', 'null_sd_is_effective': True}
