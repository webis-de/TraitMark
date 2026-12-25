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

"""API clients, error formatting and sentence embedding.

Embeddings are requested either immediately (optionally from several threads) or through the Batch API, and are
normalized to unit length. Inputs the provider refuses are retried individually and finally reported as ``None``
so that the rest of a document can still be processed. An optional SQLite cache in the working directory avoids
re-embedding texts across runs.
"""

import os
import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import as_completed
from contextlib import closing
from itertools import batched, chain
from pathlib import Path
from queue import Empty, Queue
from threading import Condition, Event, Thread

import click
from openai import APIStatusError, DefaultHttpxClient, OpenAI, OpenAIError
from tqdm import tqdm

from .batches import BatchRequest, ContentRejected, MAX_CONTENT_ATTEMPTS, RetryableBatchError, is_content_rejection, \
    run_batches
from .concurrency import DaemonExecutor
from .scoring import Vector, unit

EMBEDDING_BATCH_SIZE = 32
EMBEDDING_CACHE_FILE = 'embedding-cache.sqlite'
# Several processes may share the cache, so wait generously for SQLite's writer lock.
EMBEDDING_CACHE_TIMEOUT = 60
# Cache entries stored under this endpoint match any endpoint, e.g. for vectors from interchangeable local servers.
ANY_ENDPOINT = '*'
MAX_ERROR_DETAIL_CHARS = 1000
# The SDK retries connection errors, timeouts, rate limits and server errors with exponential backoff (at most eight
# seconds apart). Its default of two retries gives up within seconds, so a brief outage of a busy server would end a
# long run. Ten retries wait out about a minute.
API_MAX_RETRIES = 10
# vLLM truncates inputs longer than the model's context when asked to (-1: to the context length). Segments that
# long are rare, e.g. stray markup without any sentence ending, so their embedding stands for their beginning.
TRUNCATE_TO_CONTEXT = {'truncate_prompt_tokens': -1}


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
        message += f': {detail[:MAX_ERROR_DETAIL_CHARS]}'
    if exc.status_code == 404:
        message += '. Check the endpoint URL and whether the provider supports this API route.'
        if url.path.rstrip('/').endswith(('/files', '/batches')):
            message += ' This provider may not support the Batch API. Remove --batch to use immediate requests.'
    return message


class ApiKey(str):
    """An API key given directly (through the Python API) instead of in a key file.

    It is accepted wherever a key file is, and its repr hides the secret.
    """

    def __repr__(self) -> str:
        return 'ApiKey(***)'

    def fingerprint(self) -> str:
        """A short, non-secret identifier for matching the key later."""

        return hashlib.sha256(self.strip().encode()).hexdigest()[:16]


def read_api_key(api_key_file: Path | ApiKey | None) -> str | None:
    """Return the API key from a key file or a directly given :class:`ApiKey`."""

    if api_key_file is None:
        return None
    if isinstance(api_key_file, ApiKey):
        if not api_key_file.strip():
            raise click.BadParameter('The API key is empty.', param_hint='--api-key')
        return str.strip(api_key_file)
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
        # Local endpoints (e.g. vLLM) need no key, but the SDK requires one. Pass a placeholder and strip the
        # resulting header from every request so that it never reaches the server.
        def remove_authorization(request):
            """Remove the placeholder authorization header."""

            request.headers.pop('Authorization', None)

        return OpenAI(
            api_key='not-needed', base_url=endpoint, max_retries=API_MAX_RETRIES,
            http_client=DefaultHttpxClient(event_hooks={'request': [remove_authorization]}),
        )
    return OpenAI(api_key=key, base_url=endpoint, max_retries=API_MAX_RETRIES)


def open_embedding_cache(path: Path) -> sqlite3.Connection:
    """Open the embedding cache, creating its table if necessary."""

    db = sqlite3.connect(path, timeout=EMBEDDING_CACHE_TIMEOUT)
    # Write-ahead logging lets concurrent processes read while one of them writes.
    if db.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'wal':
        db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS embeddings (endpoint TEXT, model TEXT, dimensions INTEGER, '
               'hash TEXT, vector TEXT NOT NULL, PRIMARY KEY (endpoint, model, dimensions, hash))')
    return db


def is_context_overflow(exc: APIStatusError) -> bool:
    """Whether the server rejected a request as longer than its context."""

    message = str(getattr(exc, 'message', '') or exc).lower()
    return exc.status_code == 400 and ('max_model_len' in message or 'context length' in message)


def embed_cached(
        client: OpenAI, texts: Sequence[str], model: str, dimensions: int, *, batch: bool, progress: bool,
        many_mode: bool, n_jobs: int, embedding_batch_size: int,
) -> list[Vector | None]:
    """Embed texts through the embedding cache, requesting only texts missing from it.

    Entries are keyed by endpoint, model, dimensions and the SHA-256 hash of the text. Entries stored under the
    endpoint ``ANY_ENDPOINT`` match any endpoint, but an entry for the specific endpoint takes precedence. New
    entries are always stored under the specific endpoint. Each distinct text is requested once, and unavailable
    (rejected) embeddings are not cached, so they are retried on the next run.
    """

    endpoint = str(client.base_url).rstrip('/')
    hashes = [hashlib.sha256(text.encode('utf-8')).hexdigest() for text in texts]
    cache_path = Path.cwd() / EMBEDDING_CACHE_FILE
    with closing(open_embedding_cache(cache_path)) as db:
        found = {}
        for digest in set(hashes):
            row = db.execute('SELECT vector FROM embeddings WHERE endpoint IN (?, ?) AND model=? AND dimensions=? '
                             'AND hash=? ORDER BY endpoint = ? LIMIT 1',
                             (endpoint, ANY_ENDPOINT, model, dimensions, digest, ANY_ENDPOINT)).fetchone()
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
            with closing(sqlite3.connect(cache_path, timeout=EMBEDDING_CACHE_TIMEOUT)) as db, db:
                db.executemany('INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?, ?, ?)', rows)
    elif progress and not batch:
        # Everything was cached: show a completed progress bar for consistency with uncached runs.
        with tqdm(total=len(texts), desc='Embedding', unit='text', position=1 if many_mode else None,
                  leave=False) as progress_bar:
            progress_bar.update(len(texts))
    return [found[digest] for digest in hashes]


class EmbeddingCacheWarmer:
    """Embed texts into the embedding cache in the background, coalescing many small submissions.

    Worker threads each take up to ``coalesce`` texts of queued submissions at a time and embed them with one
    :func:`embed_vectors` call, i.e. one cache lookup and one cache write, in requests of ``embedding_batch_size``
    texts. At most ``concurrency.limit`` requests are in flight (see :mod:`.concurrency`), so that they can follow
    the embedding server's metrics; ``workers`` bounds the calls running at once. Each submission's ``done``
    callback runs once its texts were embedded or failed to be: failures are left to whoever embeds the texts later,
    which then requests them again.
    """

    def __init__(self, client: OpenAI, model: str, dimensions: int, *, embedding_batch_size: int = EMBEDDING_BATCH_SIZE,
                 concurrency=None, workers: int = 64, coalesce: int | None = None):
        from .concurrency import FixedConcurrency

        self.client, self.model, self.dimensions = client, model, dimensions
        self.embedding_batch_size = embedding_batch_size
        self.coalesce = coalesce or 4 * embedding_batch_size
        self.concurrency = concurrency or FixedConcurrency(4)
        self.queue: Queue = Queue()
        self.stopped = Event()
        self.condition = Condition()
        self.in_flight = 0
        self.concurrency.start(lambda: self.in_flight)
        for _ in range(workers):
            Thread(target=self.work, daemon=True, name='embedding-cache-warmer').start()

    def submit(self, texts: Sequence[str], done: Callable[[], None]) -> None:
        self.queue.put((list(texts), done))

    def close(self) -> None:
        self.stopped.set()
        self.concurrency.stop()
        with self.condition:
            self.condition.notify_all()

    def take(self) -> list | None:
        """Queued submissions of up to ``coalesce`` texts, or ``None`` if none is queued."""

        try:
            items = [self.queue.get(timeout=.5)]
        except Empty:
            return None
        count = len(items[0][0])
        while count < self.coalesce:
            try:
                items.append(self.queue.get_nowait())
            except Empty:
                break
            count += len(items[-1][0])
        return items

    def work(self):
        while not self.stopped.is_set():
            items = self.take()
            if items is None:
                continue
            texts = [text for texts, _ in items for text in texts]
            requests = max(1, -(-len(texts) // self.embedding_batch_size))
            with self.condition:
                # Wait for room for at least one request; a call may then exceed the limit by its others.
                while not self.stopped.is_set() and self.in_flight >= self.concurrency.limit:
                    self.condition.wait(.5)
                self.in_flight += requests
            try:
                if not self.stopped.is_set():
                    embed_vectors(self.client, texts, self.model, self.dimensions, progress=False,
                                  n_jobs=requests, embedding_batch_size=self.embedding_batch_size)
            except Exception:
                pass  # Requested again, and reported, when the document is embedded.
            finally:
                with self.condition:
                    self.in_flight -= requests
                    self.condition.notify_all()
            for _, done in items:
                done()


def map_in_threads[T](
        function: Callable[[BatchRequest], list[T]], requests: Iterable[BatchRequest], n_jobs: int,
        progress_bar: tqdm | None,
) -> list[T]:
    """Run ``function`` on each request with at most ``n_jobs`` in flight and concatenate the results in order.

    Requests are submitted lazily so that a long request stream is not queued up front. On failure, queued work is
    cancelled without waiting for requests already in flight.
    """

    pending = {}
    ordered = {}
    executor = DaemonExecutor(n_jobs)
    try:
        for index, request in enumerate(requests):
            pending[executor.submit(function, request)] = (index, request.input_count)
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
    return list(chain.from_iterable(ordered[index] for index in range(len(ordered))))


def embed_vectors(
        client: OpenAI, texts: Sequence[str], model: str, dimensions: int, *, batch: bool = False,
        progress: bool = True, many_mode: bool = False, n_jobs: int = 1,
        embedding_batch_size: int = EMBEDDING_BATCH_SIZE,
        _skip_cache: bool = False,
) -> list[Vector | None]:
    """Embed texts and normalize their vectors.

    Returns one vector per text, in order, with ``None`` for texts the provider refused to embed. The cache is used
    only if the client has been flagged with ``_embedding_cache_enabled``; ``_skip_cache`` is set internally when
    the cache requests its missing entries.
    """

    if embedding_batch_size < 1:
        raise ValueError('Embedding batch size must be positive.')

    if not _skip_cache and getattr(client, '_embedding_cache_enabled', False) is True:
        return embed_cached(client, texts, model, dimensions, batch=batch, progress=progress, many_mode=many_mode,
                            n_jobs=n_jobs, embedding_batch_size=embedding_batch_size)

    # Batch mode always uses the default request size, so that batch request files (and the hashes by which
    # interrupted runs reconnect to them) do not depend on this option.
    request_size = embedding_batch_size if not batch else EMBEDDING_BATCH_SIZE
    requests = (
        BatchRequest(
            f'embeddings-{index}',
            {'model': model, 'input': inputs, 'dimensions': dimensions, 'encoding_format': 'float'},
            input_count=len(inputs),
        )
        for index, inputs in enumerate(batched(texts, request_size), start=1)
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
        """Request embeddings with content-rejection recovery.

        ``attempted`` counts the attempts already spent on this request. A rejected multi-input request is split
        into single-input requests, each of which gets the remaining attempts, so that one refused text does not
        cost the embeddings of the others. A single input that is still refused yields ``None``.
        """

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
                if is_context_overflow(exc) and 'extra_body' not in request.body:
                    # Retry with truncation, which only OpenAI-compatible servers such as vLLM understand, so it is
                    # sent only once a request has proven too long.
                    request = BatchRequest(request.custom_id, {**request.body, 'extra_body': TRUNCATE_TO_CONTEXT},
                                           input_count=request.input_count)
                    return immediate(request, attempt - 1)
                if not is_content_rejection(exc):
                    raise ValueError(f'Embedding request {request.custom_id}: {describe_api_error(exc)}') from exc
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Embedding request {request.custom_id}: {exc}') from exc

            # The content was rejected.
            if request.input_count > 1:
                return immediate(request, attempt)

        return [None]

    def recover(request: BatchRequest, failure: ValueError) -> list[Vector | None]:
        """Retry a recoverable batch request; the failed batch request counts as the first attempt."""

        if not isinstance(failure, (ContentRejected, RetryableBatchError)):
            raise failure
        return immediate(request, attempted=1)

    def embed_immediately(progress_bar: tqdm | None = None) -> list[Vector | None]:
        """Send the requests one after another, or from ``n_jobs`` threads."""

        if n_jobs > 1:
            return map_in_threads(immediate, requests, n_jobs, progress_bar)
        results = []
        for request in requests:
            results.extend(immediate(request))
            if progress_bar is not None:
                progress_bar.update(request.input_count)
        return results

    if batch:
        results = run_batches(client, '/v1/embeddings', 'Embedding', requests, parse_embeddings, recover=recover)
        vectors = list(chain.from_iterable(results))
    elif progress:
        with tqdm(total=len(texts), desc='Embedding', unit='text',
                  position=1 if many_mode else None, leave=False) as progress_bar:
            vectors = embed_immediately(progress_bar)
    else:
        vectors = embed_immediately()

    skipped = sum(vector is None for vector in vectors)
    if skipped:
        click.echo(f'Embeddings skipped after provider content rejection = {skipped}', err=True)
    return vectors
