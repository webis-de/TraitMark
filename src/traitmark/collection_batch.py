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

"""Prepare a document collection for embedding or detection with the Batch API.

All sentences of a collection are paraphrased and embedded in shared batches, then split back into per-document
results that the embedding and detection commands consume like their immediate counterparts.
"""

import random
from contextlib import ExitStack
from functools import partial
from itertools import islice

import click
from openai import OpenAI, OpenAIError
from tqdm import tqdm

from .detection import PreparedDetection
from .paraphrasing import generate_paraphrases
from .provider import api_client, describe_api_error, embed_vectors, read_api_key
from .rewrites import align_candidates, segment_text
from .scoring import random_key_vector


def segment_document(document, *, language, scoring, use_pairs):
    """Return the sentences to embed and whether a final sentence was excluded.

    Pairwise scoring needs an even number of sentences, so an odd final sentence is excluded and later copied
    unchanged.
    """

    key, text = document
    try:
        spans = segment_text(text.removeprefix('\ufeff'), language)
        if scoring == 'semstamp' and len(spans) < 2:
            raise click.ClickException('SemStamp requires at least two sentences.')
        unpaired = use_pairs and len(spans) % 2 == 1
        if scoring == 'contrastive' and len(spans) < 2:
            return [], unpaired
        if unpaired:
            spans.pop()
        return [span.sent.strip() for span in spans], unpaired
    except click.ClickException as exc:
        raise click.ClickException(f'Document {key}: {exc.format_message()}') from exc


def request_collection_vectors(command, sentences, options):
    """Paraphrase (for embedding) and embed all sentences of a collection in batches.

    Returns the paraphrase candidates per sentence (``None`` for detection) and an iterator over the vectors, in
    order: for embedding, each sentence followed by its candidates; for detection, only the sentences.
    """

    try:
        with ExitStack() as stack:
            key_file, endpoint = options['api_key_file'], options['endpoint']
            key_embed, endpoint_embed = options.get('api_key_embed_file'), options.get('endpoint_embed')
            embedding_client = stack.enter_context(api_client(read_api_key(key_embed or key_file),
                                                              endpoint_embed or endpoint))
            if isinstance(embedding_client, OpenAI):
                embedding_client._embedding_cache_enabled = not options.get('no_cache', False)
            if command == 'embed':
                # Paraphrasing uses a separate client only if embeddings go to a separate provider.
                client = embedding_client
                if key_embed is not None or endpoint_embed is not None:
                    client = stack.enter_context(api_client(read_api_key(key_file), endpoint))
                candidates = generate_paraphrases(
                    client, sentences, options['paraphrase_model'], options['candidates'], batch=True,
                    n_jobs=options['n_jobs'], thinking_effort=options['thinking_effort'],
                )
                texts = [text for sentence, alternatives in zip(sentences, candidates, strict=True)
                         for text in (sentence, *alternatives)]
            else:
                candidates = None
                texts = sentences
            vectors = iter(embed_vectors(embedding_client, texts, options['embedding_model'], options['dimensions'],
                                         batch=True))
    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(describe_api_error(exc)) from exc
    return candidates, vectors


def prepare_collection(command, documents, options, *, pool=None):
    """Prepare paraphrases and embeddings for a document collection.

    ``command`` is ``'embed'`` or ``'detect'``. Returns, per document key, the aligned candidates and paraphrases
    for embedding, or a :class:`PreparedDetection` for detection.
    """

    scoring = options['scoring']
    seeding = options.get('seeding', 'positional')
    if command == 'embed' and options['max_candidate_sets'] > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    # Only disjoint positional pairs need an even sentence count.
    use_pairs = (scoring == 'contrastive' and not options.get('align') and seeding == 'positional'
                 and options.get('pairing') != 'overlapping')
    segment = partial(segment_document, language=options['language'], scoring=scoring, use_pairs=use_pairs)
    segmented = pool.imap(segment, documents) if pool is not None else map(segment, documents)
    groups = list(tqdm(segmented, total=len(documents), desc='Splitting sentences', unit='document'))

    sentences = [sentence for group, _ in groups for sentence in group]
    if not sentences and command == 'embed':
        return {key: ([], []) for key, _ in documents}
    if not sentences:
        return {key: PreparedDetection([], 0, unpaired)
                for (key, _), (_, unpaired) in zip(documents, groups, strict=True)}
    candidates, vectors = request_collection_vectors(command, sentences, options)

    # Split the collection-wide paraphrases and vectors back into documents.
    results = {}
    transform = options.get('embedding_transform')
    candidate_iter = iter(candidates or [])
    groups_by_document = zip(documents, groups, strict=True)
    for (key, _), (group, unpaired) in tqdm(groups_by_document,
                                            total=len(documents), desc='Preparing', unit='document'):
        if command == 'detect':
            results[key] = PreparedDetection(list(islice(vectors, len(group))), len(group), unpaired)
            continue
        alternatives = list(islice(candidate_iter, len(group)))
        count = sum(1 + len(items) for items in alternatives)
        document_vectors = list(islice(vectors, count))
        if transform is not None:
            document_vectors = transform.apply(document_vectors)
        # Every document starts from the same seed, as in immediate mode.
        rng = random.Random(options['seed'])
        # Only positional scoring uses these key vectors; the others get zero placeholders.
        uses_key_vectors = scoring not in ('semstamp', 'semfield') and seeding == 'positional'
        key_vectors = (random_key_vector(rng, options['dimensions']) if uses_key_vectors else
                       (0.,) * options['dimensions'] for _ in group)
        results[key] = (align_candidates(group, alternatives, document_vectors, key_vectors), alternatives)
    return results
