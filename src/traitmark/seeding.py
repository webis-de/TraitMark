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

"""Content-dependent key vectors that let detection resynchronize after edits.

Positional keys (key ``i`` for sentence ``i``) break when sentences are inserted or deleted.
The seeders here derive each sentence's key from the *previous* sentence's embedding instead:

* :class:`SemanticLSH` hashes the previous embedding into one of ``2^bits`` public hyperplane
  partitions and derives a secret key per partition.
* :class:`FourierSeeding` maps the previous embedding through secret random Fourier features,
  so similar sentences get similar (smooth) keys.

Because keys depend on the chosen text, candidate selection is a sequential beam search.
"""

import hashlib
import hmac
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest

import numpy as np

from .numba_kernels import fourier_comparison_hits, fourier_indexes, fourier_projected_hits
from .scoring import Vector, grouped_scores, random_key_vector, unit

# Upper bound on random values drawn per Monte Carlo block (8 MiB of float64 per worker).
_MAX_BLOCK_VALUES = 1 << 20


class Seeder(ABC):
    """Interface for deriving and selecting with context-dependent key vectors."""

    @abstractmethod
    def score(self, vectors: Sequence[Vector | None], scoring: str) -> tuple[list[float], float]:
        """Score an embedding sequence under this seeding scheme.

        :param vectors: Unit sentence embeddings; ``None`` marks a missing embedding.
        :param scoring: Scoring rule, such as ``ordinary`` or ``contrastive``.
        :return: Per-observation scores and the null standard deviation for their mean.
        """

    @abstractmethod
    def select(self, originals: Sequence[Vector | None], candidates: Sequence[Sequence[Vector]],
               scoring: str, sign: int, beams: int = 16) -> tuple[list[int], list[Vector], int]:
        """Choose candidate embeddings that strengthen the requested score direction.

        :param originals: Original unit sentence embeddings, with ``None`` for missing ones.
        :param candidates: Candidate embeddings for each sentence, in sentence order.
        :param scoring: Scoring rule, such as ``ordinary`` or ``contrastive``.
        :param sign: Desired score direction: positive for ``1``, negative for ``-1``.
        :param beams: Maximum number of partial candidate sequences retained during search.
        :return: Candidate indexes (``-1`` means original), chosen embeddings, and fallback count.
        """


def normalized(values):
    """Normalize a finite, nonzero LSH vector."""

    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError('LSH requires finite, nonzero embeddings.')
    return tuple(value / norm for value in values)


@lru_cache(maxsize=32)
def hyperplanes(dimensions: int, bits: int) -> tuple:
    """Generate public LSH hyperplanes independently of the secret key."""

    rng = random.Random(f'posthoc-watermarking:lsh-planes:v1:{dimensions}:{bits}')
    return tuple(normalized([rng.gauss(0, 1) for _ in range(dimensions)]) for _ in range(bits))


@dataclass
class _Beam:
    """Partial candidate sequence in the LSH beam search."""

    indexes: tuple                  # Chosen candidate index per sentence (-1 = original).
    vectors: tuple                  # Chosen embedding per sentence.
    anchor: int | None              # Partition whose key scored the last sentence (None = start key).
    next_anchor: int | None         # Partition of the last sentence, which seeds the next key.
    key_vector: tuple | None        # Key that scored the last sentence.
    total: float                    # Unsigned score sum so far.
    coefficients: dict              # Summed key coefficient vector per anchor (see grouped_scores).
    squared_norm: float             # Sum of squared coefficient norms, i.e. d times the null variance.


class SemanticLSH(Seeder):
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
        self._key_vectors = {None: random_key_vector(random.Random(seed), dimensions)}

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
            message = f'posthoc-watermarking:lsh-direction:v1:{self.dimensions}:{self.bits}:{anchor}'.encode()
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
        combination of independent isotropic key vectors. Combine all coefficients
        for each hash before computing variance to account for collisions and overlapping edges.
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
            # A contrastive pair scores delta . (k_i - k_{i-1}); only the right sentence is still open.
            objective = key_vector if scoring == 'ordinary' or not chosen else tuple(
                a - b for a, b in zip(key_vector, previous_key_vector, strict=True))
            # Embeddings near a hyperplane may hash differently after small edits, so avoid them.
            stable = [(i, vector) for i, vector in enumerate(alternatives) if self.stable(vector)]
            if self.stable(original):
                stable.append((-1, original))

            if stable:
                index, vector = max(stable, key=lambda item: sign * math.sumprod(item[1], objective))
            else:
                index, vector = -1, original
                fallback += 1
            indexes.append(index)
            chosen.append(vector)
            previous_key_vector = key_vector
        return indexes, chosen, fallback

    def _stable_pool(self, original, alternatives):
        '''Return ``(index, vector, signature)`` options away from partition boundaries.

        The original is an option with index ``-1``. If no option is stable, the original is
        used anyway, and the second return value reports this margin fallback.
        '''

        pool = [(i, vector, self.signature(vector)) for i, vector in enumerate(alternatives)
                if self.stable(vector)]
        if self.stable(original):
            pool.append((-1, original, self.signature(original)))
        if not pool:
            return [(-1, original, self.signature(original))], True
        return pool, False

    def _extend(self, path: _Beam, index: int, vector, next_anchor, key_vector, scoring: str) -> _Beam:
        '''Append one candidate to a beam, updating its score sum and grouped null variance.'''

        anchor = path.next_anchor
        total = path.total
        updates = []
        if scoring == 'ordinary':
            total += math.sumprod(vector, key_vector)
            updates = [(anchor, vector)]
        elif path.vectors and path.anchor != anchor:
            # Equal anchors share a key, so the contrast vector and the pair's coefficients cancel.
            delta = tuple(a - b for a, b in zip(vector, path.vectors[-1], strict=True))
            total += math.sumprod(delta, tuple(a - b for a, b in
                                               zip(key_vector, path.key_vector, strict=True)))
            updates = [(path.anchor, tuple(-value for value in delta)), (anchor, delta)]
        coefficients = path.coefficients.copy()
        squared_norm = path.squared_norm

        # Update the squared norm incrementally: only the touched anchors' coefficients change.
        for key, delta in updates:
            old = coefficients.get(key, (0.,) * self.dimensions)
            new = tuple(a + b for a, b in zip(old, delta, strict=True))
            squared_norm += math.sumprod(new, new) - math.sumprod(old, old)
            coefficients[key] = new
        return _Beam((*path.indexes, index), (*path.vectors, vector), anchor,
                     next_anchor, key_vector, total, coefficients, max(0., squared_norm))

    def _rank(self, path: _Beam, scoring: str, sign: int) -> float:
        '''Rank a candidate path by its current watermark strength (signed z-score).'''

        if not path.squared_norm:
            # A contrastive path with one sentence has no pair yet. Prefer first sentences
            # that already lean towards the start key instead of ranking all of them equally.
            if scoring == 'contrastive' and len(path.indexes) == 1:
                return sign * math.sumprod(path.vectors[-1], path.key_vector)
            return -math.inf
        return sign * path.total / math.sqrt(path.squared_norm / self.dimensions)

    def _strength(self, choice, scoring: str, sign: int) -> float:
        '''Measure the watermark strength of a complete selection with the detector's scoring.'''

        scores, sd = self.score(choice[1], scoring)
        return sign * sum(scores) / (sd * math.sqrt(len(scores))) if scores and sd else -math.inf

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
        fallback_count = 0
        for original, alternatives in zip(originals, candidates, strict=True):
            pool, fell_back = self._stable_pool(original, alternatives)
            if fell_back:
                fallback_count += 1

            expanded = []
            for path in paths:
                # The key for this sentence is seeded by the previous sentence's partition.
                key_vector = self.key_vector(path.next_anchor)
                for index, vector, next_anchor in pool:
                    expanded.append(self._extend(path, index, vector, next_anchor, key_vector, scoring))
            paths = nlargest(beams, expanded, key=lambda beam: self._rank(beam, scoring, sign))

        choices = [greedy, *[(list(path.indexes), list(path.vectors), fallback_count) for path in paths]]
        return max(choices, key=lambda choice: self._strength(choice, scoring, sign))


class FourierSeeding(Seeder):
    """Derive smooth, deterministic key vectors from preceding sentence embeddings."""

    def __init__(self, seed: int, dimensions: int, bandwidth: float = .5):
        if dimensions < 2 or not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError('Fourier seeding requires at least two dimensions and a positive finite bandwidth.')
        self.seed = seed
        self.dimensions = dimensions
        self.bandwidth = bandwidth

        # Keep the first key identical to the ordinary seeded key schedule.
        self.start_key = random_key_vector(random.Random(seed), dimensions)

        rng = random.Random(f'posthoc-watermarking:fourier-features:v1:{seed}:{dimensions}:{bandwidth!r}')
        scale = 1 / bandwidth
        self.frequencies = tuple(
            tuple(rng.gauss(0., scale) for _ in range(dimensions)) for _ in range(dimensions)
        )
        self.phases = tuple(rng.uniform(0., 2 * math.pi) for _ in range(dimensions))

    def key_vector(self, embedding):
        """Map one normalized sentence embedding to a deterministic unit key vector.

        Random Fourier features ``sqrt(2 / d) cos(w_i . x + b_i)`` approximate a Gaussian kernel
        with the configured bandwidth, so nearby embeddings map to nearby keys.
        """

        if embedding is None:
            return None
        normalized = unit(embedding)
        scale = math.sqrt(2 / self.dimensions)
        features = [scale * math.cos(math.sumprod(frequency, normalized) + phase)
                    for frequency, phase in zip(self.frequencies, self.phases, strict=True)]
        return unit(features)

    def chain(self, vectors):
        """Return per-position anchors and keys, deriving each key from the previous embedding."""

        if not vectors:
            return [], []
        keys = [self.start_key]
        keys.extend(self.key_vector(vector) for vector in vectors[:-1])
        return list(range(len(vectors))), keys

    def score(self, vectors, scoring, coordinate_contributions=None):
        """Score a sequence using Fourier-derived keys and the current null estimate."""

        anchors, keys = self.chain(vectors)
        # Keep the existing independent-key null estimate for initial calibration.
        # Each position gets a distinct anchor here. Fourier-key covariance is not modeled yet.
        return grouped_scores(vectors, keys, anchors, scoring, self.dimensions, coordinate_contributions)

    def comparison_hits(self, vectors, scoring, observed, resamples, one_sided=False):
        """Count random Fourier sequences at least as extreme as the observed score.

        Each resample draws fresh frequencies, phases, and start key, i.e. a random secret.
        """

        present = np.asarray([vector is not None for vector in vectors], dtype=np.bool_)
        dense = np.asarray([vector if vector is not None else (0.,) * self.dimensions for vector in vectors],
                           dtype=np.float64)
        rng = np.random.default_rng()
        # Every sentence but the last seeds the key of its successor.
        contexts = dense[:-1]
        # Keys only depend on a frequency w ~ N(0, I / bandwidth^2) through its projections onto
        # the contexts X, which are jointly N(0, X X^T / bandwidth^2). With fewer contexts than
        # dimensions, sampling those projections directly (via an eigendecomposition of the Gram
        # matrix) is cheaper than drawing full frequency vectors.
        use_projections = len(contexts) < self.dimensions
        if use_projections:
            eigenvalues, eigenvectors = np.linalg.eigh(contexts @ contexts.T)
            factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.)) / self.bandwidth
        width = len(contexts) if use_projections else self.dimensions
        block_size = max(1, _MAX_BLOCK_VALUES // max(1, self.dimensions * width))
        threshold = observed if one_sided else abs(observed)
        hits = 0
        for offset in range(0, resamples, block_size):
            count = min(block_size, resamples - offset)
            phases = rng.uniform(0., 2 * math.pi, (count, self.dimensions))
            starts = rng.standard_normal((count, self.dimensions))
            if use_projections:
                samples = rng.standard_normal((count, self.dimensions, width))
                projections = samples @ factor.T
                hits += fourier_projected_hits(dense, present, projections, phases, starts,
                                               scoring == 'contrastive', one_sided, threshold)
            else:
                frequencies = rng.normal(0., 1 / self.bandwidth, (count, self.dimensions, self.dimensions))
                hits += fourier_comparison_hits(dense, present, frequencies, phases, starts,
                                                scoring == 'contrastive', one_sided, threshold)
        return int(hits)

    def select(self, originals, candidates, scoring, sign, beams=16):
        """Choose candidate vectors with beam search under the smooth key schedule."""

        search = FourierSearch(self, candidates, scoring, beams)
        return search.select(sign)


class FourierSearch:
    """Keep projected keys and beam prefixes across boundary retries.

    Candidates live in fixed *slots* so that beam rows and derived keys stay valid when a
    candidate is discarded: a discard only clears its ``enabled`` flag. Row ``i`` holds the
    candidates of sentence ``i`` in slots ``0 .. n_i - 1`` and, if ``originals`` is given, the
    original at slot ``n_i``. The original is only enabled once all its rewrites are discarded.
    """

    def __init__(self, seeder: FourierSeeding, candidates: Sequence[Sequence[Vector]], scoring: str, beams: int,
                 originals: Sequence[Vector] | None = None):
        if beams < 1:
            raise ValueError('Beam count must be positive.')

        self.pools = [list(pool) for pool in candidates]
        width = max(map(len, self.pools), default=0) + (originals is not None)
        length = len(self.pools)
        self.contrastive = scoring != 'ordinary'
        self.start_key = np.asarray(seeder.start_key)
        self.vectors = np.zeros((length, width, seeder.dimensions))
        self.keys = np.zeros_like(self.vectors)
        self.initial = np.zeros((length, width), dtype=np.bool_)
        self.original_slots = [len(pool) for pool in self.pools]
        if originals is not None:
            for pool, original in zip(self.pools, originals, strict=True):
                pool.append(original)
        # Keep projection arithmetic identical to the detector. Keys are shared by both signs and retries.
        project = lru_cache(maxsize=None)(seeder.key_vector)
        for i, pool in enumerate(self.pools):
            self.initial[i, :self.original_slots[i]] = True
            if pool:
                self.vectors[i, :len(pool)] = pool
                # keys[i, slot] is the key that candidate (i, slot) derives for sentence i + 1.
                if i + 1 < length:
                    self.keys[i, :len(pool)] = [project(tuple(vector)) for vector in pool]

        # Beam rows per sentence (see numba_kernels.fourier_indexes). States hold rank, score
        # sum, squared coefficient norm, and the squared norm of the trailing coefficient.
        self.states = np.empty((length, beams, 4))
        self.choices = np.empty((length, beams), dtype=np.int64)
        self.parents = np.empty_like(self.choices)
        self.counts = np.empty(length, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        """Start a new scoring direction with all original candidates enabled."""

        self.enabled = self.initial.copy()
        self.start = 0

    def discard(self, position: int, index: int) -> None:
        """Disable a rewrite and enable the original if the pool is exhausted."""

        self.enabled[position, index] = False
        if not self.enabled[position].any():
            self.enabled[position, self.original_slots[position]] = True
        self.start = min(self.start, position)

    def select(self, sign: int) -> tuple[list[int], list[Vector], int]:
        """Find the best path, reusing beam rows before the first pruned sentence.

        Returns stable slot indexes; use :meth:`reported_indexes` to translate them.
        """

        indexes = fourier_indexes(self.vectors, self.keys, self.start_key, self.enabled, self.states,
                                  self.choices, self.parents, self.counts, self.start, self.contrastive, sign).tolist()
        self.start = len(self.pools)
        return indexes, [self.pools[i][index] for i, index in enumerate(indexes)], 0

    def reported_indexes(self, indexes: list[int]) -> list[int]:
        """Translate stable slots to current pool indexes, with minus one for original fallbacks."""

        return [-1 if index == self.original_slots[i] else int(self.enabled[i, :index].sum())
                for i, index in enumerate(indexes)]


def seeding_metadata(seeding: str, *, lsh_bits: int = 2, lsh_margin: float = .01,
                     fourier_bandwidth: float = .5) -> dict:
    """Return the seeding configuration stored with detection statistics."""

    metadata = {'seeding': seeding}
    if seeding == 'lsh':
        metadata.update(lsh_bits=lsh_bits, lsh_margin=lsh_margin,
                        null_variance_mode='grouped-directions', null_sd_is_effective=True)
    elif seeding == 'fourier':
        metadata['fourier_bandwidth'] = fourier_bandwidth
    return metadata
