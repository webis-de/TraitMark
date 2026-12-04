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

"""SemStamp baseline: green-listed semantic partitions.

Public LSH hyperplanes split the embedding space into ``2^bits`` partitions. The partition of
each sentence secretly selects a "green" subset of partitions for the next sentence. Embedding
picks paraphrases that land in green partitions; detection counts green transitions and tests
their rate against the nominal green fraction with a one-sided z-test.
"""

import hashlib
import hmac
import math
import random
from heapq import nlargest

import click
import pysbd

from .detection import detection_statistics, render_detection
from .paraphrasing import generate_paraphrases
from .provider import embed_vectors
from .rewrites import add_candidate_set, render_rewrites, sentence_bounds, sentence_spans
from .seeding import hyperplanes

# One in this many partitions is green after each sentence.
GREEN_FRACTION_DENOMINATOR = 4


class Partitions:
    """LSH partitions and the keyed green lists that link consecutive sentences."""

    def __init__(self, dimensions, seed, bits=3, margin=.002):
        """Initialize the SemStamp partition parameters."""

        self.seed, self.margin = seed, margin
        self.planes = hyperplanes(dimensions, bits)
        self.count = 1 << bits
        self.green_count = self.count // GREEN_FRACTION_DENOMINATOR
        self.rate = self.green_count / self.count

    def signature(self, vector):
        """Compute the semantic partition signature of an embedding."""

        projections = [math.sumprod(vector, plane) for plane in self.planes]
        return sum((value > 0) << index for index, value in enumerate(projections))

    def stable(self, vector):
        """Check whether an embedding is sufficiently far from partition boundaries."""

        return min(abs(math.sumprod(vector, plane)) for plane in self.planes) >= self.margin

    def green(self, previous):
        """Generate the green partitions for a previous signature."""

        digest = hmac.new(str(self.seed).encode(), f'semstamp:{previous}'.encode(), hashlib.sha256).digest()
        return set(random.Random(int.from_bytes(digest, 'big')).sample(range(self.count), self.green_count))

    def hits(self, vectors):
        """Evaluate green transitions between consecutive embeddings."""

        return [int(self.signature(right) in self.green(self.signature(left)))
                for left, right in zip(vectors, vectors[1:]) if left is not None and right is not None]

    def statistics(self, vectors, alpha):
        """Calculate SemStamp transition statistics."""

        hits = self.hits(vectors)
        # Under the null each transition is green with probability ``rate``: centred Bernoulli
        # scores with SD sqrt(rate * (1 - rate)), assuming independent transitions.
        scores = [hit - self.rate for hit in hits]
        stats = detection_statistics(scores, math.sqrt(self.rate * (1 - self.rate)),
                                     'semstamp', self.seed, alpha, one_sided=True)
        stats.update(score_unit='transition', green_count=sum(hits), green_rate=self.rate,
                     null_model='nominal independent transitions')
        return stats


def render(stats):
    """Format SemStamp detection statistics."""

    return (render_detection(stats) + f"Green transitions = {stats['green_count']}/{stats['count']}\n"
                                      f"Nominal green rate = {stats['green_rate']:.6f}\n")


def _boundaries_preserved(segmenter, text, spans, rewrites):
    """Render rewrites and check that re-segmentation yields the expected sentence bounds."""

    rendered, expected = render_rewrites(text, spans, rewrites)
    actual = [sentence_bounds(span) for span in sentence_spans(segmenter, rendered)]
    return rendered, actual == expected


def _candidate_pools(text, spans, embedded, paraphrases, partitions, segmenter, originals, vectors):
    """Collect ``(sentence, vector)`` options per position, with the original always last.

    The first sentence is never rewritten because it only seeds the first green list. Candidates
    must be away from partition boundaries and preserve sentence boundaries on their own.
    """

    pools = [[(originals[0], vectors[0])]]
    for i in range(1, len(spans)):
        options = []
        for candidate, vector in zip(paraphrases[i], embedded[i].candidates, strict=True):
            if candidate == originals[i] or not partitions.stable(vector):
                continue
            test = originals.copy()
            test[i] = candidate
            if _boundaries_preserved(segmenter, text, spans, test)[1]:
                options.append((candidate, vector))
        options.append((originals[i], vectors[i]))
        pools.append(options)
    return pools


def _beam_search(pools, partitions, originals, beams):
    """Return the best paths, ranked by green transitions and then by number of rewrites.

    A path is ``(green count, rewrite count, [(sentence, vector), ...])``.
    """

    paths = [(0, 0, [pools[0][0]])]
    for pool in pools[1:]:
        expanded = []
        for score, rewrites, path in paths:
            allowed = partitions.green(partitions.signature(path[-1][1]))
            for candidate, vector in pool:
                expanded.append((score + (partitions.signature(vector) in allowed),
                                 rewrites + (candidate != originals[len(path)]), path + [(candidate, vector)]))
        paths = nlargest(beams, expanded, key=lambda item: (item[0], item[1]))
    return paths


def choose(text, spans, embedded, paraphrases, partitions, language, beams):
    """Choose a boundary-preserving SemStamp rewrite."""

    originals = [span.sent.strip() for span in spans]
    vectors = [item.original if item else None for item in embedded]
    if any(vector is None for vector in vectors):
        click.echo('An original embedding was unavailable. Keeping the original text.', err=True)
        return text, vectors, None
    segmenter = pysbd.Segmenter(language=language, char_span=True)
    pools = _candidate_pools(text, spans, embedded, paraphrases, partitions, segmenter, originals, vectors)
    # Candidates were only checked individually, so verify each complete path in rank order.
    for _, _, path in _beam_search(pools, partitions, originals, beams):
        rendered, preserved = _boundaries_preserved(segmenter, text, spans, [item[0] for item in path])
        if preserved:
            chosen = [item[1] for item in path]
            missing = missing_green_candidates(chosen, pools, partitions)
            return rendered, chosen, missing
    click.echo('Kept original text to preserve sentence boundaries.', err=True)
    return text, vectors, missing_green_candidates(vectors, pools, partitions)


def missing_green_candidates(vectors, pools, partitions):
    """Find positions without an available green candidate."""

    missing = []
    for index, (previous, pool) in enumerate(zip(vectors, pools[1:]), start=1):
        green = partitions.green(partitions.signature(previous))
        # The last pool entry is the original sentence, which does not count as a candidate.
        if not any(partitions.signature(vector) in green for _, vector in pool[:-1]):
            missing.append(index)
    return missing


def replenish(client, text, spans, embedded, paraphrases, partitions, language, beams, *,
              candidates, max_candidate_sets, paraphrase_model, embedding_model, dimensions,
              batch, n_jobs, thinking_effort, progress=True, many_mode=False, embedding_client=None,
              embedding_batch_size=8, embedding_transform=None):
    """Request additional candidates for positions without a green paraphrase."""

    if batch and max_candidate_sets > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    originals = [span.sent.strip() for span in spans]
    # Number of candidate sets requested so far per position (the initial set counts as one).
    attempts = [1] * len(spans)

    while True:
        selection = choose(text, spans, embedded, paraphrases, partitions, language, beams)
        missing = selection[2]
        pending = [index for index in (missing or []) if attempts[index] < max_candidate_sets]
        if not pending:
            return selection

        if not many_mode:
            click.echo(f'Requesting another candidate set for {len(pending)} sentences without a green paraphrase.',
                       err=True)

        for index in pending:
            attempts[index] += 1

        add_candidate_set(client, originals, pending, paraphrases, embedded,
                          candidates=candidates,
                          paraphrase_model=paraphrase_model,
                          embedding_model=embedding_model,
                          dimensions=dimensions,
                          batch=batch, n_jobs=n_jobs,
                          thinking_effort=thinking_effort,
                          progress=progress,
                          many_mode=many_mode,
                          embedding_client=embedding_client, embedding_batch_size=embedding_batch_size,
                          generate=generate_paraphrases,
                          embed=embed_vectors, embedding_transform=embedding_transform)


def embed(text, spans, embedded, paraphrases, partitions, language, alpha, beams, selection=None):
    """Embed a watermark in the input text."""

    rendered, vectors, missing = selection or choose(text, spans, embedded, paraphrases, partitions, language, beams)
    stats = partitions.statistics(vectors, alpha)
    click.echo(render(stats), nl=False)
    if missing is None:
        click.echo('Positions without a green paraphrase = unavailable (missing original embedding)')
    else:
        click.echo(f'Positions without a green paraphrase = {len(missing)}/{len(spans) - 1}')
    return rendered, {
        'blind_detection': stats, 'paired_comparison': None,
        'original_mean': None, 'rewritten_mean': stats['mean_score'],
        'unpaired_sentence_copied': False,
        'no_green_candidate_count': len(missing) if missing is not None else None,
        'candidate_position_count': len(spans) - 1 if missing is not None else 0,
    }


def detect(client, sentences, embedding_model, dimensions, batch, partitions, alpha):
    """Detect a watermark in the input text."""

    vectors = embed_vectors(client, sentences, embedding_model, dimensions, batch=batch)
    return partitions.statistics(vectors, alpha)
