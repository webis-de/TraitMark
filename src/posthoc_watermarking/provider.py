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

import os
import hashlib
import json
import sqlite3
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from itertools import batched, chain
from pathlib import Path

import click
from openai import APIStatusError, DefaultHttpxClient, OpenAI, OpenAIError
from tqdm import tqdm

from .batches import BatchRequest, ContentRejected, MAX_CONTENT_ATTEMPTS, RetryableBatchError, is_content_rejection, \
    run_batches
from .scoring import Vector, unit

DEFAULT_MODEL = 'gpt-6-luna'
DEFAULT_EMBEDDING_MODEL = 'text-embedding-3-small'
EMBEDDING_BATCH_SIZE = 32


def describe_api_error(exc: Exception) -> str:
    """Format an API error with its endpoint and response details."""

    if not isinstance(exc, APIStatusError):
        return str(exc)

    request = exc.response.request
    url = request.url
    endpoint = f'{url.scheme}://{url.host}'
    if url.port:
        endpoint += f':{url.port}'
    endpoint += url.path
    message = f'API request {request.method} {endpoint} failed with HTTP {exc.status_code}'
    detail = exc.response.text.strip()
    if detail:
        message += f': {detail[:1000]}'
    if exc.status_code == 404:
        message += '. Check the endpoint URL and whether the provider supports this API route.'
        if url.path.rstrip('/').endswith(('/files', '/batches')):
            message += ' This provider may not support the Batch API. Remove --batch to use immediate requests.'
    return message


def read_api_key(api_key_file: Path | None) -> str | None:
    """Read the optional API key file."""

    if api_key_file is None:
        return None
    try:
        api_key = api_key_file.read_text().removeprefix('\ufeff').strip()
    except (OSError, UnicodeError) as exc:
        raise click.BadParameter(
            'Could not read the key file.', param_hint='--api-key'
        ) from exc
    if not api_key:
        raise click.BadParameter('The key file is empty.', param_hint='--api-key')
    return api_key


def api_client(api_key: str | None, endpoint: str | None) -> OpenAI:
    """Create an API client for the configured endpoint."""

    key = api_key or os.environ.get('OPENAI_API_KEY')
    if endpoint and not key:
        # The SDK requires a credential: remove its header before sending requests.
        def remove_authorization(request):
            """Remove the placeholder authorization header."""

            request.headers.pop('Authorization', None)

        return OpenAI(
            api_key='not-needed', base_url=endpoint,
            http_client=DefaultHttpxClient(event_hooks={'request': [remove_authorization]}),
        )
    return OpenAI(api_key=key, base_url=endpoint)


def embed_vectors(
        client: OpenAI, texts: Sequence[str], model: str, dimensions: int, *, batch: bool = False,
        progress: bool = True, many_mode: bool = False, n_jobs: int = 1,
        embedding_batch_size: int = EMBEDDING_BATCH_SIZE,
        _skip_cache: bool = False,
) -> list[Vector | None]:
    """Embed texts and normalize their vectors."""

    if embedding_batch_size < 1:
        raise ValueError('Embedding batch size must be positive.')

    if not _skip_cache and getattr(client, '_embedding_cache_enabled', False) is True:
        endpoint = str(client.base_url).rstrip('/')
        hashes = [hashlib.sha256(text.encode('utf-8')).hexdigest() for text in texts]
        cache_path = Path.cwd() / 'embedding-cache.sqlite'
        with closing(sqlite3.connect(cache_path, timeout=60)) as db:
            if db.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'wal':
                db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS embeddings (endpoint TEXT, model TEXT, dimensions INTEGER, '
                       'hash TEXT, vector TEXT NOT NULL, PRIMARY KEY (endpoint, model, dimensions, hash))')
            found = {}
            for digest in set(hashes):
                row = db.execute('SELECT vector FROM embeddings WHERE endpoint=? AND model=? AND dimensions=? '
                                 'AND hash=?', (endpoint, model, dimensions, digest)).fetchone()
                if row:
                    found[digest] = tuple(json.loads(row[0]))
        missing = {}
        for digest, value in zip(hashes, texts, strict=True):
            if digest not in found:
                missing.setdefault(digest, value)
        if missing:
            vectors = embed_vectors(client, list(missing.values()), model, dimensions, batch=batch,
                                    progress=progress, many_mode=many_mode, n_jobs=n_jobs,
                                    embedding_batch_size=embedding_batch_size, _skip_cache=True)
            rows = []
            for digest, vector in zip(missing, vectors, strict=True):
                found[digest] = vector
                if vector is not None:
                    # Encode before starting the write transaction: JSON encoding
                    # can otherwise hold SQLite's sole writer lock for a long time.
                    rows.append((endpoint, model, dimensions, digest, json.dumps(vector)))
            if rows:
                with closing(sqlite3.connect(cache_path, timeout=60)) as db, db:
                    db.executemany('INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?, ?, ?)', rows)
        elif progress and not batch:
            with tqdm(total=len(texts), desc='Embedding', unit='text', position=1 if many_mode else None,
                      leave=False) as progress_bar:
                progress_bar.update(len(texts))
        return [found[digest] for digest in hashes]

    requests = (
        BatchRequest(
            f'embeddings-{index}',
            {'model': model, 'input': inputs, 'dimensions': dimensions, 'encoding_format': 'float'},
            input_count=len(inputs),
        )
        for index, inputs in enumerate(batched(texts, embedding_batch_size if not batch else EMBEDDING_BATCH_SIZE), start=1)
    )

    def parse_embeddings(body: dict, input_count: int) -> list[Vector | None]:
        """Validate and normalize an embedding response."""

        if is_content_rejection(body):
            raise ContentRejected()
        items = sorted(body['data'], key=lambda item: item['index'])

        if [item['index'] for item in items] != list(range(input_count)):
            raise ValueError('Embedding response did not contain one vector per input.')
        if any(len(item['embedding']) != dimensions for item in items):
            raise ValueError(f'Expected embeddings with {dimensions} dimensions.')

        return [unit(item['embedding']) for item in items]

    def immediate(request: BatchRequest, attempted: int = 0) -> list[Vector | None]:
        """Request embeddings with content-rejection recovery."""

        if attempted and request.input_count > 1:
            # Isolate inputs from a rejected request while keeping their original positions.
            return [
                immediate(BatchRequest(f'{request.custom_id}/{index}', {**request.body, 'input': (text,)}),
                          attempted)[0]
                for index, text in enumerate(request.body['input'], start=1)
            ]
        for attempt in range(attempted + 1, MAX_CONTENT_ATTEMPTS + 1):
            try:
                response = client.embeddings.create(**request.body)
                return parse_embeddings(response.model_dump(), request.input_count)
            except ContentRejected:
                pass
            except APIStatusError as exc:
                if not is_content_rejection(exc):
                    raise ValueError(f'Embedding request {request.custom_id}: {describe_api_error(exc)}') from exc
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Embedding request {request.custom_id}: {exc}') from exc

            if request.input_count > 1:
                return immediate(request, attempt)

        return [None]

    def recover(request: BatchRequest, failure: ValueError) -> list[Vector | None]:
        """Retry a recoverable batch request."""

        if not isinstance(failure, (ContentRejected, RetryableBatchError)):
            raise failure
        return immediate(request, attempted=1)

    if batch:
        results = run_batches(client, '/v1/embeddings', 'Embedding', requests, parse_embeddings, recover=recover)
        vectors = list(chain.from_iterable(results))
    else:
        vectors = []

        def embed_requests(progress_bar=None):
            if n_jobs <= 1:
                for request in requests:
                    vectors.extend(immediate(request))
                    if progress_bar is not None:
                        progress_bar.update(request.input_count)
                return
            pending = {}
            ordered = {}
            iterator = iter(enumerate(requests))
            executor = ThreadPoolExecutor(max_workers=n_jobs)
            try:
                for index, request in iterator:
                    pending[executor.submit(immediate, request)] = (index, request.input_count)
                    if len(pending) >= n_jobs:
                        future = next(as_completed(pending))
                        completed, count = pending.pop(future)
                        ordered[completed] = future.result()
                        if progress_bar is not None:
                            progress_bar.update(count)
                for future in as_completed(pending):
                    completed, count = pending[future]
                    ordered[completed] = future.result()
                    if progress_bar is not None:
                        progress_bar.update(count)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            for index in range(len(ordered)):
                vectors.extend(ordered[index])

        if progress:
            with tqdm(total=len(texts), desc='Embedding', unit='text',
                      position=1 if many_mode else None, leave=False) as progress_bar:
                embed_requests(progress_bar)
        else:
            embed_requests()
    skipped = sum(vector is None for vector in vectors)
    if skipped:
        click.echo(f'Embeddings skipped after provider content rejection = {skipped}', err=True)
    return vectors
