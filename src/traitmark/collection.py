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

"""Embed or detect watermarks across a whole document collection.

Each document goes through :func:`watermarking.embed_text` or
:func:`watermarking.detect_text`. Results are committed to a SQLite checkpoint as
they complete, so an interrupted run resumes where it stopped. Outputs are rebuilt
from the checkpoint on resume, which keeps them consistent after a crash.

Output layouts:

* directory input + directory output: one file per document (text or report);
* otherwise: one JSONL file (embedding) or one CSV file (detection).
"""

import csv
import io
import json
import os
import sqlite3
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from tqdm import tqdm

from . import watermarking
from .alignment import scoring_workers
from .checkpoints import checkpoint_signature, lock_checkpoint, prepare_checkpoint, remove_checkpoint
from .detection import PreparedDetection, complete_detection_statistics
from .documents import DocumentId, check_target, confirm_overwrite, export_document, read_documents
from .summaries import render_document_detection, report_collection_summary


def result_line(key: DocumentId, text: str, statistics: dict | None, operation: str) -> str:
    """Serialize one result as a JSONL record: the text for embedding, the statistics for detection."""

    record = {'id': key, 'text': text} if operation == 'embed' else {'id': key, **statistics}
    return json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'


def is_directory_output(source: Path, output: Path, operation: str, batch: bool) -> bool:
    """Directory input writes one file per document unless the output is (or will be) a file."""

    return source.is_dir() and not batch and (output.is_dir() or (not output.exists() and operation == 'embed'))


def collection_inputs(source, output, api_key_file, operation='embed', batch=False, *, api_key_embed_file=None):
    """Read the input documents and determine their output targets."""

    directory = is_directory_output(source, output, operation, batch)
    if source == output or (source.is_dir() and output.is_relative_to(source)):
        raise click.ClickException('Output must be separate from the input and outside its directory.')
    if not directory and output.is_dir():
        raise click.ClickException('Output must be a file for file input.')

    documents = read_documents(source)
    if not documents:
        raise click.ClickException('No input documents found.')

    targets = [output / key for key, _ in documents] if directory else [output]
    inputs = {source / key for key, _ in documents} if source.is_dir() else {source}
    inputs.update(path.resolve() for path in (api_key_file, api_key_embed_file) if isinstance(path, Path))
    for target in targets:
        if directory:
            check_target(target, output)
        if target.resolve() in inputs:
            raise click.ClickException('Output must be distinct from input and API key files.')

    return documents, targets


# --------------------------------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------------------------------

def detection_columns(db) -> list[str]:
    """Collect the union of detection CSV columns stored in a checkpoint, in first-seen order."""

    columns = []
    for (saved,) in db.execute('SELECT statistics FROM results ORDER BY rowid'):
        for field in ('id', *json.loads(saved)):
            if field not in columns:
                columns.append(field)
    return columns


def export_embedding_detection(db, documents, output: Path, options: dict) -> None:
    """Export the blind-detection statistics of an embedding run in ``detect-many`` CSV format."""

    saved = {token: json.loads(statistics) for token, statistics in db.execute('SELECT id, statistics FROM results')}
    rows = []
    columns = ['id']
    for key, _ in documents:
        statistics = complete_detection_statistics(saved[json.dumps(key)]['blind_detection'], options)
        rows.append({'id': key, **statistics})
        columns.extend(field for field in statistics if field not in columns)
    with click.open_file(output.absolute(), 'w', atomic=True) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def restore_exports(db, documents, output: Path, directory: bool, operation: str) -> set[str]:
    """Rewrite the outputs of all results committed to the checkpoint.

    Returns the JSON-encoded IDs of the completed documents.
    """

    saved = {
        token: (text, statistics)
        for token, text, statistics in db.execute('SELECT id, text, statistics FROM results')
    }
    if directory:
        for token, (text, statistics) in saved.items():
            key = json.loads(token)
            if operation == 'detect':
                text = render_document_detection(key, json.loads(statistics))
            export_document(output, key, text)
        return set(saved)

    with click.open_file(output.absolute(), 'w', atomic=True) as stream:
        columns = detection_columns(db) if operation == 'detect' else []
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        if columns:
            writer.writeheader()
        for key, _ in documents:  # Input order, not completion order.
            token = json.dumps(key)
            if token not in saved:
                continue
            text, statistics = saved[token]
            if operation == 'detect':
                writer.writerow({'id': key, **json.loads(statistics)})
            else:
                stream.write(result_line(key, text, None, operation))
    return set(saved)


class ResultWriter:
    """Append each completed result to the collection's output."""

    def __init__(self, db, documents, output: Path | None, directory: bool, operation: str):
        self.db = db
        self.documents = documents
        self.output = output
        self.directory = directory
        self.operation = operation
        self.columns = detection_columns(db) if operation == 'detect' else []

    def write(self, key: DocumentId, text: str, report: str, statistics: dict) -> None:
        if self.output is None:
            return
        if self.directory:
            export_document(self.output, key, text if self.operation == 'embed' else report)
        elif self.operation == 'detect':
            self.append_csv_row(key, statistics)
        else:
            with self.output.open('a', newline='') as stream:
                stream.write(result_line(key, text, statistics, self.operation))
                stream.flush()
                os.fsync(stream.fileno())

    def append_csv_row(self, key: DocumentId, statistics: dict) -> None:
        new_fields = [field for field in ('id', *statistics) if field not in self.columns]
        if self.columns and new_fields:
            # A CSV header cannot grow in place, so rewrite the file from the checkpoint.
            restore_exports(self.db, self.documents, self.output, self.directory, self.operation)
            self.columns = detection_columns(self.db)
            return
        with self.output.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.columns or new_fields, lineterminator='\n')
            if not self.columns:
                self.columns = new_fields
                writer.writeheader()
            writer.writerow({'id': key, **statistics})


# --------------------------------------------------------------------------------------------------
# Processing
# --------------------------------------------------------------------------------------------------

def process_document(operation, key, text, input_file, rewritten, options, prepared=None):
    """Embed or detect one document via temporary files. Returns ``(text, report, statistics)``."""

    if not isinstance(prepared, PreparedDetection):
        with input_file.open('w', newline='') as stream:
            stream.write(text)
    kwargs = {**options, 'input_file': input_file}
    if not options.get('batch', False):
        # Keep per-document progress bars below the overall collection bar.
        kwargs.update(show_progress=True, many_mode=True)
    if prepared is not None:
        kwargs['prepared'] = prepared

    if operation == 'detect':
        statistics = watermarking.detect_text(**kwargs, output_file=None, render=False)
        return text, '', statistics

    report = io.StringIO()
    with redirect_stdout(report):
        statistics = watermarking.embed_text(**kwargs, output_file=rewritten)
    report_text = f'ID = {json.dumps(key, ensure_ascii=False)}\n{report.getvalue()}'
    with rewritten.open(newline='') as stream:
        return stream.read(), report_text, statistics


def score_chunk(jobs):
    """Run deferred scoring jobs in a worker process, returning exceptions instead of raising."""

    results = []
    for job in jobs:
        try:
            results.append(job() if job is not None else None)
        except Exception as exc:
            results.append(exc)
    return results


def detect_document_thread(key, text, options, pool):
    """Prepare and score one document independently of the other collection workers."""

    with TemporaryDirectory(prefix='watermark-detect-') as temporary:
        input_file = Path(temporary) / 'input.txt'
        input_file.write_text(text, newline='')
        # Scoring runs in the shared pool, so the document itself needs no workers (n_jobs=1).
        result = watermarking.detect_text(**{**options, 'input_file': input_file, 'output_file': None,
                                             'render': False, 'show_progress': False, 'many_mode': True,
                                             'n_jobs': 1})
        if callable(result):
            result = pool.apply_async(score_chunk, ([result],)).get()[0]
            if isinstance(result, Exception):
                raise result
        return result


def prefixed_error(key: DocumentId, exc: click.ClickException) -> click.ClickException:
    """Name the failing document in an error message."""

    return click.ClickException(f'Document {key}: {exc.format_message()}')


def threaded_detection(remaining, options, pool, workers):
    """Detect immediate-mode documents in threads and yield results in input order.

    Threads overlap the embedding requests of different documents; CPU-heavy scoring
    still runs in the worker ``pool``.
    """

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        queued = [(key, text, executor.submit(detect_document_thread, key, text, options, pool))
                  for _, (key, text) in remaining]
        for key, text, future in queued:
            try:
                statistics = future.result()
            except click.ClickException as exc:
                raise prefixed_error(key, exc) from exc
            yield key, text, '', complete_detection_statistics(statistics, options)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def scored_documents(operation, remaining, input_file, rewritten, options, prepared, pool, workers, chunk_size,
                     prefetcher=None):
    """Prepare documents and yield ``(key, text, report, statistics)`` in input order.

    Documents are prepared sequentially in this process. If detection defers its
    scoring, the scoring jobs are sent to ``pool`` in chunks of ``chunk_size`` and
    collected in order, with at most ``2 * workers`` chunks in flight.

    With a :class:`~.paraphrasing.ParaphrasePrefetcher`, documents are processed as their paraphrases become
    ready instead (see :func:`ready_order`), so that a slow request does not hold up the documents after it.
    """

    if operation == 'detect' and not options.get('batch', False) and workers > 1:
        yield from threaded_detection(remaining, options, pool, workers)
        return

    queued = deque()  # (chunk of documents, AsyncResult | None)
    chunk = []

    def submit():
        jobs = [score if callable(score) else None for _, _, _, score in chunk]
        result = pool.apply_async(score_chunk, (jobs,)) if pool is not None and any(jobs) else None
        queued.append((chunk.copy(), result))
        chunk.clear()

    def resolve():
        documents, result = queued.popleft()
        scores = result.get() if result is not None else [None] * len(documents)
        for (key, text, report, statistics), score in zip(documents, scores, strict=True):
            if callable(statistics):
                statistics = score
            if isinstance(statistics, click.ClickException):
                raise prefixed_error(key, statistics) from statistics
            if isinstance(statistics, Exception):
                raise statistics
            if operation == 'detect':
                statistics = complete_detection_statistics(statistics, options)
            yield key, text, report, statistics

    for _, (key, text) in (remaining if prefetcher is None else ready_order(remaining, prefetcher)):
        if prefetcher is not None:
            prefetcher.begin(key, drop_earlier=False)
        try:
            result = process_document(operation, key, text, input_file, rewritten, options, prepared.get(key))
            if prefetcher is not None:
                prefetcher.discard(key)
        except KeyboardInterrupt:
            # Keep the next result if it is already finished, without waiting for the workers.
            if queued and (queued[0][1] is None or queued[0][1].ready()):
                yield from resolve()
            raise
        except Exception as exc:
            # Commit earlier documents before reporting a preparation failure.
            if chunk:
                submit()
            while queued:
                yield from resolve()
            if isinstance(exc, click.ClickException):
                raise prefixed_error(key, exc) from exc
            raise

        chunk.append((key, *result))
        if len(chunk) == chunk_size:
            submit()
            while queued and queued[0][1] is not None and queued[0][1].ready():
                yield from resolve()
            if len(queued) >= max(1, 2 * workers):
                yield from resolve()

    if chunk:
        submit()
    while queued:
        yield from resolve()


def warm_fourier_kernels(options: dict) -> None:
    """Compile the Fourier calibration kernels once, before worker processes fork."""

    from .numba_kernels import warm_fourier, warm_fourier_sign

    if options.get('fourier_mc_method', 'key') == 'sign':
        warm_fourier_sign()
    else:
        warm_fourier()


def ready_order(remaining, prefetcher, progress: bool = True):
    """Yield the ``(index, (key, text))`` of ``remaining`` in the order their prefetched paraphrases become ready:
    the first ready one, or the first in input order if it is not prefetched (yet), whose processing then waits.

    While none is ready, a progress bar shows the paraphrases of the one closest to it."""

    from .paraphrasing import PREFETCH_POLL_SECONDS

    pending = list(remaining)
    bar = None
    try:
        while pending:
            keys = [key for _, (key, _) in pending]
            ready = prefetcher.ready_key(keys)
            if ready is None and prefetcher.is_queued(keys[0]):
                closest = prefetcher.closest(keys)
                if progress and closest is not None:
                    if bar is None:
                        bar = tqdm(total=closest[1], desc='Paraphrasing', unit='sentence', position=1, leave=False)
                    bar.total, bar.n = closest[1], closest[0]
                    bar.refresh()
                time.sleep(PREFETCH_POLL_SECONDS)
                continue
            if bar is not None:
                bar.close()
                bar = None
            position = 0 if ready is None else keys.index(ready)
            yield pending.pop(position)
    finally:
        if bar is not None:
            bar.close()


def paraphrase_prefetcher(stack: ExitStack, pending, options: dict, n_jobs):
    """Prefetch the paraphrases of the pending documents for immediate embedding, with ``n_jobs`` (a number or
    ``auto``) requests in flight."""

    from itertools import chain

    from openai import OpenAI, OpenAIError

    from .concurrency import concurrency_for
    from .paraphrasing import ParaphrasePrefetcher, prefetching

    # Documents are segmented lazily, but only up to the first that needs paraphrases before connecting.
    segmented = ((key, watermarking.paraphrased_sentences(text, **options)) for key, text in pending)
    skipped = []
    try:
        for document in segmented:
            skipped.append(document)
            if document[1]:
                break
        else:
            return None
    except click.ClickException:
        return None  # Processing the document reports the error.
    try:
        client = stack.enter_context(watermarking.api_client(watermarking.read_api_key(options['api_key_file']),
                                                             options['endpoint']))
    except OpenAIError:
        return None  # E.g. no API key: processing the first document reports the error.
    if not isinstance(client, OpenAI):
        return None
    embedder = None
    if not options.get('no_cache'):
        # Embed into the cache through the same endpoint as the documents, which then read it.
        from .provider import EmbeddingCacheWarmer
        embedding_client = client
        if options.get('endpoint_embed') is not None or options.get('api_key_embed_file') is not None:
            embedding_client = stack.enter_context(watermarking.api_client(
                watermarking.read_api_key(options.get('api_key_embed_file') or options['api_key_file']),
                options.get('endpoint_embed') or options['endpoint']))
        if isinstance(embedding_client, OpenAI):
            watermarking.enable_embedding_cache(embedding_client, True)
            embedder = EmbeddingCacheWarmer(
                embedding_client, options['embedding_model'], options['dimensions'],
                embedding_batch_size=options['embedding_batch_size'],
                concurrency=concurrency_for(n_jobs, options.get('endpoint_embed') or options['endpoint'],
                                            options['embedding_model'], label='embedding', initial=4, maximum=64))
    prefetcher = ParaphrasePrefetcher(
        client, chain(skipped, segmented), model=options['paraphrase_model'], count=options['candidates'],
        thinking_effort=options['thinking_effort'], embedder=embedder,
        concurrency=concurrency_for(n_jobs, options['endpoint'], options['paraphrase_model']))
    return stack.enter_context(prefetching(prefetcher))


class DocumentProgress:
    """The progress bar of documents processed with paraphrase prefetching, which also counts the paraphrases
    ready for documents not finished yet (see :meth:`.ParaphrasePrefetcher.progress`), so that it moves while the
    next documents are paraphrased."""

    def __init__(self, prefetcher, *, total: int, initial: int, interval: float = 1.):
        from threading import Event, Lock, Thread

        self.prefetcher, self.interval = prefetcher, interval
        self.done = initial
        self.lock = Lock()
        self.stopped = Event()
        self.bar = tqdm(total=total, initial=initial, desc='Processing', unit='document', position=0,
                        postfix=f'{initial} finished')
        self.thread = Thread(target=self.run, daemon=True, name='document-progress')

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()
        with self.lock:
            self.bar.n = self.done
            self.bar.close()

    def update(self) -> None:
        with self.lock:
            # One decimal, as the bar shows the count as it is.
            self.bar.n = round(self.done + self.prefetcher.progress(), 1)
            # The count includes partly processed documents, so the finished ones are shown as well.
            self.bar.set_postfix_str(f'{self.done} finished', refresh=False)
            self.bar.refresh()

    def finished(self, key) -> None:
        self.prefetcher.finished(key)
        with self.lock:
            self.done += 1
        self.update()

    def run(self) -> None:
        while not self.stopped.wait(self.interval):
            self.update()


def process_pending(db, operation, documents, done, output, directory, options):
    """Process the documents not yet in the checkpoint and commit their results."""

    batch_mode = options.get('batch', False)
    n_jobs = options.get('n_jobs', 1)
    if operation == 'embed':
        from .concurrency import job_count
        # Only paraphrase prefetching tunes its concurrency; other requests use a fixed number.
        options = {**options, 'n_jobs': job_count(n_jobs)}
    # A resume rebuilds the CSV from the checkpoint, so detection results can
    # share a transaction without leaving an inconsistent export after a crash.
    commit_every = 10 if operation == 'detect' else 1
    pending = [(key, text) for key, text in documents if json.dumps(key) not in done]
    writer = ResultWriter(db, documents, output, directory, operation)
    display_reports = {}

    # Detection scores whole documents in worker processes, which never spawn nested pools.
    document_workers = min(options.get('n_jobs', 1), len(pending)) if operation == 'detect' else 0
    pool_context = nullcontext()
    if document_workers > 1:
        if options.get('seeding') == 'fourier' and options.get('fourier_resamples', 1) > 1:
            warm_fourier_kernels(options)
        pool_context = scoring_workers(document_workers, len(pending), alignment=options.get('align', False))

    with pool_context as pool, TemporaryDirectory(prefix='watermark-batch-') as temporary, ExitStack() as stack:
        prefetcher = None
        if operation == 'embed' and not batch_mode and pending:
            prefetcher = paraphrase_prefetcher(stack, pending, options, n_jobs)
        prepared = {}
        if batch_mode and pending:
            from .batch_tracking import has_batches, tracking_path
            from .collection_batch import prepare_collection
            # After an interruption, resubmit the full request set so that it matches the tracked batches.
            batch_documents = documents if has_batches(tracking_path()) else pending
            prepared = prepare_collection(operation, batch_documents, options,
                                          **({'pool': pool} if pool is not None else {}))
        if pool is not None:
            options = {**options, 'defer_scoring': True}

        chunk_size = 1
        if batch_mode and pool is not None and not options.get('align') and options.get('fourier_resamples', 1) <= 1:
            # Amortize IPC for cheap scores while leaving enough chunks to balance the workers.
            chunk_size = max(1, min(16, len(pending) // (4 * document_workers)))

        remaining = ((index, document) for index, document in enumerate(documents, start=1)
                     if json.dumps(document[0]) not in done)
        results = scored_documents(operation, remaining, Path(temporary) / 'input.txt',
                                   Path(temporary) / 'rewritten.txt', options, prepared, pool,
                                   document_workers, chunk_size, prefetcher)
        progress = None
        if pending and prefetcher is not None:
            progress = stack.enter_context(DocumentProgress(prefetcher, total=len(documents),
                                                            initial=len(documents) - len(pending)))
        elif pending:
            results = tqdm(results, total=len(documents), initial=len(documents) - len(pending),
                           desc='Scoring' if batch_mode else 'Processing', unit='document', position=0)

        for index, (key, text, report, statistics) in enumerate(results, start=1):
            if progress is not None:
                progress.finished(key)
            db.execute('INSERT INTO results (id, text, report, statistics) VALUES (?, ?, ?, ?)',
                       (json.dumps(key), text, report, json.dumps(statistics) if statistics is not None else None))
            if index % commit_every == 0:
                db.commit()

            # JSONL and CSV rows are written before rendering, so a rendering failure
            # cannot lose a result; directory outputs need the rendered report.
            if not directory:
                writer.write(key, text, report, statistics)
            if operation == 'detect' and (directory or not batch_mode):
                report = render_document_detection(key, statistics)
            if directory:
                writer.write(key, text, report, statistics)
            if not batch_mode:
                display_reports[json.dumps(key)] = f'\n{report}'

        if prefetcher is not None and output is not None and not directory:
            # Documents finished in the order their paraphrases became ready: restore the input order.
            db.commit()
            restore_exports(db, documents, output, directory, operation)

        # Print reports only after the progress bar is done, so they do not interleave with it.
        for key, _ in documents:  # Input order, not completion order.
            if json.dumps(key) in display_reports:
                click.echo(display_reports[json.dumps(key)])


def saved_statistics(db) -> list[dict]:
    """All statistics committed to a checkpoint."""

    return [json.loads(saved) for (saved,) in db.execute('SELECT statistics FROM results')]


def statistics_by_id(db, documents) -> dict[DocumentId, dict]:
    """Map each document ID to its statistics, in input order."""

    saved = {token: json.loads(statistics) for token, statistics in db.execute('SELECT id, statistics FROM results')}
    return {key: saved[json.dumps(key)] for key, _ in documents if json.dumps(key) in saved}


def checkpoint_path(operation: str, output: Path, directory: bool) -> Path:
    """Locate the checkpoint of a collection run: inside an output directory, or next to an output file."""

    if directory:
        return output / f'.~{operation}-batch.sqlite3'
    return output.with_name(f'.~{output.name}.{operation}-batch.sqlite3')


def run_without_output(operation: str, source: Path, options: dict) -> dict[DocumentId, dict]:
    """Process a collection and only print the results (``detect-many`` without OUTPUT)."""

    documents = read_documents(source.resolve())
    if not documents:
        raise click.ClickException('No input documents found.')
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE results (id TEXT PRIMARY KEY, text TEXT NOT NULL, report TEXT NOT NULL, '
                   'statistics TEXT)')
        process_pending(db, operation, documents, set(), None, source.is_dir(), options)
        report_collection_summary(saved_statistics(db), operation, options)
        results = statistics_by_id(db, documents)
    click.echo(f'Completed {len(documents)} documents.', err=True)
    return results


def fsync_file_and_directory(path: Path) -> None:
    """Flush a completed file and its directory entry to disk."""

    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def detection_report_path(operation: str, source: Path, output: Path, options: dict, no_report: bool,
                          yes: bool) -> Path | None:
    """Choose where ``embed-many`` writes its blind-detection CSV, if anywhere."""

    if operation != 'embed' or no_report or options.get('no_cache', False):
        return None
    report_output = output.with_suffix('.csv')
    if report_output in (output, source):
        raise click.UsageError('The detection report would overwrite the input or embedding output.')
    transform = options.get('embedding_transform')
    if transform is not None and report_output.resolve() == transform.path:
        raise click.UsageError('The detection report would overwrite the embedding transform file.')
    if report_output.exists():
        confirm_overwrite(f'Overwrite detection report {report_output}?', yes)
    return report_output


def run_collection(operation: str, source: Path, output: Path | None, options: dict, *,
                   yes: bool = False, no_report: bool = False) -> dict[DocumentId, dict]:
    """Run or resume ``embed-many`` or ``detect-many`` and return the statistics of each document.

    ``options`` holds the per-document settings of :func:`watermarking.embed_text` or
    :func:`watermarking.detect_text`. They are validated by the CLI.
    """

    if output is None:
        return run_without_output(operation, source, options)

    source, output = source.resolve(), output.resolve()
    report_output = detection_report_path(operation, source, output, options, no_report, yes)
    batch = options.get('batch', False)
    directory = is_directory_output(source, output, operation, batch)
    documents, targets = collection_inputs(source, output, options.get('api_key_file'), operation, batch,
                                           api_key_embed_file=options.get('api_key_embed_file'))
    transform = options.get('embedding_transform')
    if transform is not None and any(target.resolve() == transform.path for target in targets):
        raise click.UsageError('Output must be distinct from the embedding transform file.')

    state = checkpoint_path(operation, output, directory)
    signature = checkpoint_signature(operation, source, output, options, documents)
    with lock_checkpoint(state):
        with closing(sqlite3.connect(state, timeout=0)) as db:
            prepare_checkpoint(db, signature, targets, output, yes, state=state, batch=batch)
            if operation == 'detect' and batch:
                # Keep committed groups durable for resume.
                db.execute('PRAGMA journal_mode=WAL').fetchone()
                db.execute('PRAGMA synchronous=FULL')

            done = restore_exports(db, documents, output, directory, operation)
            click.echo(f'{len(done)}/{len(documents)} documents already completed. '
                       f'Checkpoint: {os.path.relpath(state)}', err=True)
            try:
                process_pending(db, operation, documents, done, output, directory, options)
                if db.in_transaction:
                    db.commit()
            except (KeyboardInterrupt, Exception) as exc:
                # Keep the results completed so far, unless the database itself failed.
                if db.in_transaction and not isinstance(exc, sqlite3.Error):
                    db.commit()
                raise

            report_collection_summary(saved_statistics(db), operation, options)
            results = statistics_by_id(db, documents)
            if report_output is not None:
                export_embedding_detection(db, documents, report_output, options)
                click.echo(f'Detection report: {os.path.relpath(report_output)}', err=True)

        if operation == 'detect' and not directory:
            # The checkpoint can rebuild a partial CSV, so make sure the completed
            # file is on disk before discarding that recovery data.
            fsync_file_and_directory(output)
        remove_checkpoint(state)
    click.echo(f'Completed {len(documents)} documents. Output: {os.path.relpath(output)}', err=True)
    return results
