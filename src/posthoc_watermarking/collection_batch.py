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

import random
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
    """Return the sentences to embed and whether a final sentence was excluded."""

    key, text = document
    try:
        spans = segment_text(text.removeprefix('\ufeff'), language)
        if scoring == 'semstamp' and len(spans) < 2:
            raise click.ClickException('SemStamp requires at least two sentences.')
        unpaired = use_pairs and len(spans) % 2 == 1
        if unpaired:
            spans.pop()
        return [span.sent.strip() for span in spans], unpaired
    except click.ClickException as exc:
        raise click.ClickException(f'Document {key}: {exc.format_message()}') from exc


def prepare_collection(command, documents, options, *, pool=None):
    """Prepare paraphrases and embeddings for a document collection."""

    scoring = options['scoring']
    seeding = options.get('seeding', 'unbiased')
    if scoring == 'semstamp' and seeding != 'unbiased':
        raise click.UsageError('--seeding applies to ordinary or contrastive scoring, not SemStamp.')
    if command == 'embed' and options['max_candidate_sets'] > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    use_pairs = (scoring == 'contrastive' and not options.get('align') and seeding == 'unbiased'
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
    try:
        with api_client(read_api_key(options['api_key_file']), options['endpoint']) as client:
            if isinstance(client, OpenAI):
                client._embedding_cache_enabled = not options.get('no_cache', False)
            if command == 'embed':
                candidates = generate_paraphrases(
                    client, sentences, options['paraphrase_model'], options['candidates'], batch=True,
                    n_jobs=options['n_jobs'], thinking_effort=options['thinking_effort'],
                )
                texts = [text for sentence, alternatives in zip(sentences, candidates, strict=True)
                         for text in (sentence, *alternatives)]
            else:
                candidates = None
                texts = sentences
            vectors = iter(embed_vectors(client, texts, options['embedding_model'], options['dimensions'],
                                         batch=True))
    except (OpenAIError, OSError, ValueError) as exc:
        raise click.ClickException(describe_api_error(exc)) from exc

    results = {}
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
        rng = random.Random(options['seed'])
        # k_0 is initialised later for seeding methods other than unbiased.
        key_vectors = ((0.,) * options['dimensions'] if seeding != 'unbiased' else
                       random_key_vector(rng, options['dimensions']) for _ in group)
        results[key] = (align_candidates(group, alternatives, document_vectors, key_vectors), alternatives)
    return results
