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

import copy
import csv
import fcntl
import hashlib
import io
import json
import os
import sqlite3
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from functools import wraps
from inspect import signature
from pathlib import Path
from statistics import fmean, median, stdev
from tempfile import TemporaryDirectory

import click
from tqdm import tqdm

from .alignment import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_EDITS, scoring_workers
from .detection import PreparedDetection, complete_detection_statistics, render_detection

type DocumentId = str | int


def confirm_overwrite(message: str, yes: bool) -> None:
    """Ask for overwrite confirmation unless already approved."""

    if not yes:
        click.confirm(message, default=False, abort=True, err=True)


def read_documents(source: Path, *, allow_extra: bool = False) -> list[tuple[DocumentId, str]]:
    """Read documents from a directory or JSONL file."""

    if source.is_dir():
        documents = []
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix.lower() == '.txt':
                with path.open(newline='') as stream:
                    documents.append((path.relative_to(source).as_posix(), stream.read().removeprefix('\ufeff')))
        return documents

    return [(record['id'], record['text']) for record in read_jsonl_records(source, allow_extra=allow_extra)]


def read_jsonl_records(source: Path, *, allow_extra: bool = False) -> list[dict]:
    """Read and validate document records from JSONL."""

    records = []
    seen = set()
    with source.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            if line_number == 1:
                line = line.removeprefix('\ufeff')
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise click.ClickException(f'JSONL line {line_number}: {exc}') from exc

            if (not isinstance(record, dict) or not {'id', 'text'} <= record.keys()
                    or (not allow_extra and set(record) != {'id', 'text'})
                    or type(record['id']) not in (str, int) or not isinstance(record['text'], str)):
                raise click.ClickException(
                    f'JSONL line {line_number} must contain id (string or integer) and text (string).')
            token = json.dumps(record['id'])
            if token in seen:
                raise click.ClickException(f'Duplicate input ID on JSONL line {line_number}: {token}')

            seen.add(token)
            records.append(record)
    return records


def atomic_text(path: Path, text: str) -> None:
    """Write text atomically to a file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with click.open_file(path.absolute(), 'w', atomic=True) as stream:
        stream.write(text)


def result_line(key: DocumentId, text: str, statistics: dict | None, operation: str) -> str:
    """Serialize an embedding result as a JSONL record."""

    record = {'id': key, 'text': text} if operation == 'embed' else {'id': key, **statistics}
    return json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'


def remove_checkpoint(state: Path) -> None:
    """Remove a checkpoint and its SQLite sidecars."""

    for suffix in ('-journal', '-wal', '-shm', ''):
        Path(str(state) + suffix).unlink(missing_ok=True)


@contextmanager
def lock_checkpoint(state):
    """Hold an exclusive lock while using a checkpoint."""

    state.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state.with_name(state.name + '.lock')
    with lock_path.open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise click.ClickException('Another process is using this checkpoint.') from exc
        try:
            yield
        finally:
            if state.exists():
                with closing(sqlite3.connect(state)) as db:
                    cancelled = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'cancel_requested'").fetchone()
                if cancelled:
                    remove_checkpoint(state)
            lock_path.unlink(missing_ok=True)


def report_statistic_table(rows: list[dict], fields: tuple[tuple[str, str], ...]) -> None:
    """Print summary statistics for selected fields."""

    click.echo('Per-document statistics (each document has equal weight)')
    click.echo(f'{'Statistic':<16} {'Mean':>12} {'SD':>12} {'Median':>12} {'Min':>12} {'Max':>12}')
    for field, label in fields:
        values = [row[field] for row in rows if row.get(field) is not None]
        if not values:
            continue

        sd = f'{stdev(values):.6g}' if len(values) > 1 else 'n/a'
        click.echo(f'{label:<16} {fmean(values):>12.6g} {sd:>12} {median(values):>12.6g} '
                   f'{min(values):>12.6g} {max(values):>12.6g}')


def report_detection_summary(statistics: list[dict | None], scoring: str, alpha: float,
                             title: str = 'Detection summary',
                             one_sided: bool = False) -> None:
    """Summarize detection results across documents."""

    scored = [item for item in statistics if item is not None and item['count'] > 0]
    tested = [item for item in scored if item['p_value'] is not None]
    rejected = sum(item['rejected'] for item in tested)
    click.echo(f'\n{title}')
    click.echo(f'Scoring = {scoring}, alpha = {alpha}')
    if one_sided:
        click.echo('Test alternative = one-sided')
    click.echo(f'Documents processed = {len(statistics)}')
    click.echo(f'Documents with scores = {len(scored)}')
    click.echo(f'Documents with estimable tests = {len(tested)}')
    click.echo(f'Documents without an estimable test = {len(statistics) - len(tested)}')
    unit = 'sentence' if scoring in ('ordinary', 'semfield') else 'pair'
    if scored:
        unit = scored[0].get('score_unit', unit)
    click.echo(f'Total scored {unit} count = {sum(item['count'] for item in scored)}')
    rate = f'{rejected / len(tested):.1%}' if tested else 'n/a'
    click.echo(f'Null hypotheses rejected = {rejected}/{len(tested)} ({rate})')
    click.echo(f'Null hypotheses not rejected = {len(tested) - rejected}')
    if scored:
        fields = [('mean_score', 'Mean score'), ('z_score', 'Z-score')]
        if not one_sided:
            scored = [{**item, 'abs_z_score': abs(item['z_score']) if item.get('z_score') is not None else None}
                      for item in scored]
            fields.append(('abs_z_score', 'Absolute z-score'))
        fields.append(('p_value', 'P-value'))
        report_statistic_table(scored, fields)


def report_embedding_summary(statistics: list[dict], scoring: str, alpha: float, one_sided: bool = False) -> None:
    """Summarize embedding results across documents."""

    click.echo('\nEmbedding summary')
    click.echo(f'Documents processed = {len(statistics)}')
    click.echo(f'Documents with an unpaired sentence copied = '
               f'{sum(item['unpaired_sentence_copied'] for item in statistics)}')
    dependent = any(item['blind_detection'].get('seeding', 'positional') != 'positional' or
                    (scoring == 'contrastive' and item['blind_detection'].get('score_unit') == 'adjacent pair')
                    for item in statistics)
    if not dependent:
        paired = [item['paired_comparison'] for item in statistics if item['paired_comparison'] is not None]
        tested = [item for item in paired if item['p_value'] is not None]
        rejected = sum(item['rejected'] for item in tested)
        click.echo(f'\nPaired improvement summary (two-sided t-test, alpha = {alpha})')
        click.echo(f'Documents with estimable tests = {len(tested)}')
        click.echo(f'Documents without an estimable test = {len(statistics) - len(tested)}')
        rate = f'{rejected / len(tested):.1%}' if tested else 'n/a'
        click.echo(f'Null hypotheses rejected = {rejected}/{len(tested)} ({rate})')
        click.echo(f'Null hypotheses not rejected = {len(tested) - rejected}')
        rows = [{**item, **(item['paired_comparison'] or {})} for item in statistics]
        if any(row.get('original_mean') is not None for row in rows):
            report_statistic_table(rows, (('original_mean', 'Original mean'), ('rewritten_mean', 'Rewrite mean'),
                                          ('mean_delta', 'Mean delta'), ('d_z', 'Paired effect'),
                                          ('p_value', 'Paired p-value')))
    report_detection_summary([item['blind_detection'] for item in statistics], scoring, alpha,
                             title='Blind detection summary', one_sided=one_sided)


def collection_inputs(source, output, api_key_file, operation='embed', batch=False, *, api_key_embed_file=None):
    """Read collection inputs and determine output targets."""

    directory = source.is_dir() and not batch and (output.is_dir() or (not output.exists() and operation == 'embed'))
    if source == output or (source.is_dir() and output.is_relative_to(source)):
        raise click.ClickException('Output must be separate from the input and outside its directory.')
    if not directory and output.is_dir():
        raise click.ClickException('Output must be a file for file input.')

    documents = read_documents(source)
    if not documents:
        raise click.ClickException('No input documents found.')

    targets = [output / key for key, _ in documents] if directory else [output]
    inputs = {source / key for key, _ in documents} if source.is_dir() else {source}
    inputs.update(path.resolve() for path in (api_key_file, api_key_embed_file) if path is not None)
    for target in targets:
        if directory:
            check_target(target, output)
        if target.resolve() in inputs:
            raise click.ClickException('Output must be distinct from input and API key files.')

    return documents, targets


def check_target(target, output):
    """Check that a document output remains inside its directory."""

    if not target.resolve().is_relative_to(output):
        raise click.ClickException(f'Output path escapes the output directory: {target}')


def checkpoint_signature(operation, source, output, options, documents):
    """Match resumable work by content and settings without storing credentials."""

    settings = {key: value for key, value in options.items()
                if key not in {
                    'api_key_file', 'api_key_embed_file', 'n_jobs', 'embedding_batch_size', 'batch', 'cancel', 'no_cache', 'no_report'}}
    transform = settings.pop('embedding_transform', None)
    if transform is not None:
        settings.update(transform.metadata())
    if settings.get('endpoint_embed') is None:
        settings.pop('endpoint_embed', None)
    if settings.get('scoring') == 'semstamp':
        settings.pop('seeding', None)
    if settings.get('scoring') == 'semfield':
        for key in ('seeding', 'semstamp_bits', 'semstamp_margin'):
            settings.pop(key, None)
    if settings.get('seeding') != 'lsh':
        for key in ('lsh_bits', 'lsh_margin'):
            settings.pop(key, None)
    if settings.get('seeding') != 'fourier':
        settings.pop('fourier_bandwidth', None)
        settings.pop('fourier_resamples', None)
    elif settings.get('fourier_resamples') == 1:
        settings.pop('fourier_resamples')
    if settings.get('fourier_mc_method') == 'key':
        settings.pop('fourier_mc_method')
    drift = settings.pop('alignment_drift', DEFAULT_ALIGNMENT_DRIFT)
    if settings.get('align'):
        settings['alignment_calibration'] = (
            'weighted-fixed-and-search-contrast-gap-v2'
            if settings.get('scoring') == 'contrastive'
            else 'weighted-fixed-and-search-v1')
        if drift < settings.get('alignment_edits', DEFAULT_ALIGNMENT_EDITS):
            settings['alignment_drift'] = drift
    else:
        for key in ('align', 'alignment_edits', 'alignment_resamples'):
            settings.pop(key, None)
    if settings.get('max_candidate_sets') == 1:
        settings.pop('max_candidate_sets')
    settings['endpoint'] = settings.get('endpoint') or os.environ.get('OPENAI_BASE_URL')
    return json.dumps({
        'operation': operation, 'source': str(source), 'output': str(output),
        'settings': settings, 'organization': os.environ.get('OPENAI_ORG_ID'),
        'project': os.environ.get('OPENAI_PROJECT_ID'),
        'documents': [(key, hashlib.sha256(text.encode()).hexdigest()) for key, text in documents],
    }, sort_keys=True)


def prepare_checkpoint(db, signature, targets, output, yes, *, state, batch):
    """Initialize or resume a collection checkpoint."""

    db.execute('CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)')
    saved = db.execute('SELECT signature FROM metadata').fetchone()
    db.execute('CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, text TEXT NOT NULL, '
               'report TEXT NOT NULL, statistics TEXT NOT NULL)')
    db.commit()
    restarting = saved is not None and saved[0] != signature
    if restarting:
        confirm_overwrite('Input or settings changed. Restart this batch and overwrite its outputs?', yes)
    elif saved:
        resume = yes or click.confirm('Resume interrupted batch? Choose no to restart and overwrite output.',
                                      default=True)
        restarting = not resume

    if restarting:
        from .batch_tracking import cancel_batches, has_batches
        if has_batches(state):
            cancel_batches(state)
            db.execute('DELETE FROM api_batches')
        db.execute('DELETE FROM results')
        db.execute('DELETE FROM metadata')
        saved = None

    existing = sum(target.exists() for target in targets)
    if existing and not saved and not restarting:
        confirm_overwrite(f'Overwrite {existing} existing output file(s) at {output}?', yes)
    if not saved:
        db.execute('INSERT INTO metadata VALUES (?)', (signature,))
        db.commit()

    if not batch:
        db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('UPDATE metadata SET signature = signature')
        db.commit()


def render_document_detection(key, statistics):
    """Format a document detection report."""

    if statistics.get('scoring') == 'semstamp':
        from .semstamp import render
        report = render(statistics)
    else:
        report = render_detection(statistics)
    return f'ID = {json.dumps(key, ensure_ascii=False)}\n{report}'


def export_document(output, key, text):
    """Write a document result into an output directory."""

    target = output / key
    check_target(target, output)
    atomic_text(target, text)


def detection_columns(db):
    """Collect the detection CSV columns stored in a checkpoint."""

    columns = []
    for saved, report in db.execute('SELECT statistics, report FROM results ORDER BY rowid'):
        statistics = json.loads(saved)
        for field in ('id', *statistics):
            if field not in columns:
                columns.append(field)
    return columns


def export_embedding_detection(db, documents, output, options):
    """Export the saved blind-detection statistics in detect-many CSV format."""

    saved = {token: json.loads(statistics) for token, statistics in
             db.execute('SELECT id, statistics FROM results')}
    rows = []
    columns = ['id']
    for key, _ in documents:
        result = saved[json.dumps(key)]
        statistics = complete_detection_statistics(result['blind_detection'], options)
        rows.append({'id': key, **statistics})
        for field in statistics:
            if field not in columns:
                columns.append(field)
    with click.open_file(output.absolute(), 'w', atomic=True) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def restore_exports(db, documents, output, directory, operation):
    """Restore outputs from results committed before an interrupted export."""

    saved = {
        token: (text, report, statistics)
        for token, text, report, statistics in db.execute('SELECT id, text, report, statistics FROM results')
    }
    if directory:
        for token, (text, report, statistics) in saved.items():
            key = json.loads(token)
            if operation == 'detect':
                detection = json.loads(statistics)
                text = render_document_detection(key, detection)
            export_document(output, key, text)
        return set(saved)

    with click.open_file(output.absolute(), 'w', atomic=True) as stream:
        columns = detection_columns(db) if operation == 'detect' else []
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        if columns:
            writer.writeheader()
        for key, _ in documents:
            token = json.dumps(key)
            if token not in saved:
                continue
            text, report, statistics = saved[token]
            detection = json.loads(statistics) if operation == 'detect' else None
            if operation == 'detect':
                writer.writerow({'id': key, **detection})
            else:
                stream.write(result_line(key, text, detection, operation))
    return set(saved)


def process_document(command, key, text, input_file, rewritten, options, prepared=None):
    """Embed or detect a single collection document."""

    if not isinstance(prepared, PreparedDetection):
        with input_file.open('w', newline='') as stream:
            stream.write(text)
    kwargs = {**options, 'input_file': input_file, 'yes': True, 'cancel': False}
    if command.name == 'embed' and not options.get('batch', False):
        # Keep per-document stage bars below the overall collection bar.
        kwargs.update(show_progress=True, many_mode=True)
    if prepared is not None:
        kwargs['prepared'] = prepared
    if command.name == 'detect':
        if not options.get('batch', False):
            kwargs.update(show_progress=True, many_mode=True)
        statistics = command.callback(**kwargs, output_file=None, render=False)
        return text, '', statistics

    report = io.StringIO()
    with redirect_stdout(report):
        statistics = command.callback(**kwargs, output_file=rewritten)
    report_text = f'ID = {json.dumps(key, ensure_ascii=False)}\n{report.getvalue()}'
    with rewritten.open(newline='') as stream:
        return stream.read(), report_text, statistics


def score_chunk(jobs):
    """Run a group of scoring jobs and return only their statistics."""

    results = []
    for job in jobs:
        try:
            results.append(job() if job is not None else None)
        except Exception as exc:
            results.append(exc)
    return results


def detect_document_thread(command, key, text, options, pool):
    """Prepare and score a document independently of other collection workers."""

    with TemporaryDirectory(prefix='watermark-detect-') as temporary:
        input_file = Path(temporary) / 'input.txt'
        input_file.write_text(text, newline='')
        kwargs = {**options, 'input_file': input_file, 'yes': True, 'cancel': False,
                  'output_file': None, 'render': False, 'show_progress': False,
                  'many_mode': True, 'n_jobs': 1}
        result = command.callback(**kwargs)
        if callable(result):
            result = pool.apply_async(score_chunk, ([result],)).get()[0]
            if isinstance(result, Exception):
                raise result
        return result


def scored_documents(command, remaining, input_file, rewritten, options, prepared, pool, workers, chunk_size):
    """Prepare documents and yield their scores in input order."""

    queued = deque()
    chunk = []

    if command.name == 'detect' and not options.get('batch', False) and workers > 1:
        executor = ThreadPoolExecutor(max_workers=workers)

        try:
            for _, (key, text) in remaining:
                future = executor.submit(detect_document_thread, command, key, text, options, pool)
                queued.append((key, text, future))
            for key, text, future in queued:
                try:
                    statistics = future.result()
                except click.ClickException as exc:
                    raise click.ClickException(f'Document {key}: {exc.format_message()}') from exc
                yield key, text, '', complete_detection_statistics(statistics, options)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        return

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
                raise click.ClickException(f'Document {key}: {statistics.format_message()}') from statistics
            if isinstance(statistics, Exception):
                raise statistics
            if command.name == 'detect':
                statistics = complete_detection_statistics(statistics, options)
            yield key, text, report, statistics

    for _, (key, text) in remaining:
        try:
            result = process_document(command, key, text, input_file, rewritten, options, prepared.get(key))
        except KeyboardInterrupt:
            # Preserve the next completed result without waiting for scoring workers.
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
                raise click.ClickException(f'Document {key}: {exc.format_message()}') from exc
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


def process_pending(db, command, documents, done, output, directory, options):
    """Process and checkpoint the remaining documents."""

    operation = command.name
    columns = detection_columns(db) if operation == 'detect' else []
    batch_mode = options.get('batch', False)
    # A resume rebuilds the CSV from the checkpoint, so detection results can
    # share a transaction without leaving an inconsistent export after a crash.
    commit_every = 10 if operation == 'detect' else 1
    pending = [(key, text) for key, text in documents if json.dumps(key) not in done]
    display_reports = []

    pool_context = nullcontext()
    jobs = options.get('n_jobs', 1)
    document_workers = min(jobs, len(pending)) if operation == 'detect' else 0
    if document_workers > 1:
        # Workers score whole documents, including calibration, without spawning nested pools.
        if options.get('seeding') == 'fourier' and options.get('fourier_resamples', 1) > 1:
            from .numba_kernels import warm_fourier, warm_fourier_sign
            if options.get('fourier_mc_method', 'key') == 'sign':
                warm_fourier_sign()
            else:
                warm_fourier()
        pool_context = scoring_workers(document_workers, len(pending), alignment=options.get('align', False))
    with pool_context as pool, TemporaryDirectory(prefix='watermark-batch-') as temporary:
        prepared = {}
        if batch_mode and pending:
            from .collection_batch import prepare_collection
            from .batch_tracking import has_batches, tracking_path
            preparation_options = {'pool': pool} if pool is not None else {}
            prepared = prepare_collection(operation, documents if has_batches(tracking_path()) else pending, options,
                                          **preparation_options)
        if pool is not None:
            options = {**options, 'defer_scoring': True}
        input_file = Path(temporary) / 'input.txt'
        rewritten = Path(temporary) / 'rewritten.txt'
        remaining = ((index, document) for index, document in enumerate(documents, start=1)
                     if json.dumps(document[0]) not in done)
        chunk_size = 1
        if batch_mode and pool is not None and not options.get('align') and options.get('fourier_resamples', 1) <= 1:
            # Amortize IPC for cheaper scores while leaving enough chunks to balance the workers.
            chunk_size = max(1, min(16, len(pending) // (4 * document_workers)))
        results = scored_documents(command, remaining, input_file, rewritten, options, prepared, pool,
                                   document_workers, chunk_size)
        if pending:
            description = 'Scoring' if batch_mode else 'Processing'
            results = tqdm(results, total=len(documents), initial=len(documents) - len(pending),
                           desc=description, unit='document', position=0)
        for index, (key, text, report, statistics) in enumerate(results, start=1):
            token = json.dumps(key)

            db.execute('INSERT INTO results (id, text, report, statistics) VALUES (?, ?, ?, ?)',
                       (token, text, report, json.dumps(statistics) if statistics is not None else None))
            if index % commit_every == 0:
                db.commit()

            if output is not None and not directory and operation == 'detect':
                new_fields = [field for field in ('id', *statistics) if field not in columns]
                if columns and new_fields:
                    restore_exports(db, documents, output, directory, operation)
                    columns = detection_columns(db)
                else:
                    with output.open('a', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=columns or new_fields, lineterminator='\n')
                        if not columns:
                            columns = new_fields
                            writer.writeheader()
                        writer.writerow({'id': key, **statistics})
            elif output is not None and not directory:
                with output.open('a', newline='') as stream:
                    stream.write(result_line(key, text, statistics, operation))
                    stream.flush()
                    os.fsync(stream.fileno())

            if operation == 'detect' and (directory or not batch_mode):
                report = render_document_detection(key, statistics)
            if output is not None and directory:
                export_document(output, key, text if operation == 'embed' else report)

            if not batch_mode:
                display_reports.append(f'\n{report}')

        for report in display_reports:
            click.echo(report)


def summarize_collection(db, operation, options):
    """Print the final summary for a collection."""

    if options['scoring'] == 'semstamp':
        statistics = [json.loads(saved) for (saved,) in db.execute('SELECT statistics FROM results')]
        if operation == 'embed':
            measured = [item for item in statistics if item.get('no_green_candidate_count') is not None]
            missing = sum(item['no_green_candidate_count'] for item in measured)
            positions = sum(item['candidate_position_count'] for item in measured)
            rate = f'{missing / positions:.1%}' if positions else 'n/a'
            click.echo(f'Positions without a green paraphrase = {missing}/{positions} ({rate})')
            if len(measured) != len(statistics):
                click.echo(f'Documents without candidate availability counts = {len(statistics) - len(measured)}')
            statistics = [item['blind_detection'] for item in statistics]
        report_detection_summary(statistics, 'semstamp', options['alpha'], one_sided=True)
        return

    if operation == 'detect':
        summarize = report_detection_summary
    else:
        summarize = report_embedding_summary
    statistics = [json.loads(saved) for (saved,) in db.execute('SELECT statistics FROM results')]
    summarize(statistics, options['scoring'], options['alpha'], one_sided=options.get('one_sided', False))
    if operation == 'embed':
        skipped = sum(item.get('boundary_skipped', 0) for item in statistics)
        click.echo(f'Candidates skipped to preserve sentence boundaries = {skipped}')
        if options['scoring'] != 'semfield' and options.get('seeding') == 'lsh':
            fallbacks = sum(item.get('lsh_margin_fallbacks', 0) for item in statistics)
            click.echo(f'Original sentences retained because of the LSH margin = {fallbacks}')


def validate_pairing(scoring, seeding, pairing):
    """Validate contrastive pairing options."""

    if pairing is not None and scoring != 'contrastive':
        raise click.UsageError('--pairing requires --scoring contrastive.')
    if seeding != 'positional' and scoring == 'contrastive' and pairing == 'non-overlapping':
        raise click.UsageError('--seeding lsh/fourier requires overlapping contrastive pairs.')


def validate_alignment(align, scoring, seeding):
    """Check whether the requested watermark uses positional key vectors."""

    if align and (seeding != 'positional' or scoring not in ('ordinary', 'contrastive')):
        raise click.UsageError(
            '--align requires positional key vectors (ordinary or contrastive with --seeding positional).')


def validate_fourier_mc(scoring, seeding, resamples, method):
    """Check that sign flipping is enabled for a supported score."""

    if method == 'sign':
        if seeding != 'fourier' or scoring not in ('ordinary', 'contrastive'):
            raise click.UsageError('--fourier-mc-method sign requires Fourier seeding with ordinary or contrastive scoring.')
        if resamples <= 1:
            raise click.UsageError('--fourier-mc-method sign requires --fourier-resamples greater than 1.')


def run_collection(command: click.Command, source: Path, output: Path | None, options: dict) -> None:
    """Run or resume an embedding or detection collection."""

    options = options.copy()
    yes = options.pop('yes', False)
    no_report = options.pop('no_report', False)

    validate_pairing(options.get('scoring'), options.get('seeding', 'positional'), options.get('pairing'))
    validate_alignment(options.get('align'), options.get('scoring'), options.get('seeding', 'positional'))

    if options.get('batch') and output is None:
        raise click.UsageError('--batch requires an output file.')
    if options.get('batch') and output.is_dir():
        raise click.UsageError('--batch requires an output file.')
    if options.pop('cancel', False):
        from .batch_tracking import cancel_current_batches
        cancel_current_batches(options['batch'])
        return

    transform = options.get('embedding_transform')
    if transform is None:
        options.pop('embedding_transform', None)
    else:
        transform.validate(options['embedding_model'], options['dimensions'])

    validate_fourier_mc(options.get('scoring'), options.get('seeding'), options.get('fourier_resamples', 1),
                        options.get('fourier_mc_method', 'key'))

    if command.name == 'embed' and options.get('batch', False) and options['max_candidate_sets'] > 1:
        raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')

    if output is None:
        documents = read_documents(source.resolve())
        if not documents:
            raise click.ClickException('No input documents found.')
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE TABLE results (id TEXT PRIMARY KEY, text TEXT NOT NULL, report TEXT NOT NULL, '
                       'statistics TEXT)')
            process_pending(db, command, documents, set(), None, source.is_dir(), options)
            summarize_collection(db, command.name, options)
        click.echo(f'Completed {len(documents)} documents.', err=True)
        return

    source, output = source.resolve(), output.resolve()
    report_output = (output.with_suffix('.csv') if command.name == 'embed' and not no_report
                                                   and not options.get('no_cache', False) else None)
    if report_output is not None:
        if report_output == output or report_output == source:
            raise click.UsageError('The detection report would overwrite the input or embedding output.')
        if transform is not None and report_output.resolve() == transform.path:
            raise click.UsageError('The detection report would overwrite the embedding transform file.')
        if report_output.exists():
            confirm_overwrite(f'Overwrite detection report {report_output}?', yes)
    directory = source.is_dir() and not options.get('batch', False) and (
            output.is_dir() or (not output.exists() and command.name == 'embed'))
    documents, targets = collection_inputs(source, output, options.get('api_key_file'), command.name,
                                           options.get('batch', False),
                                           api_key_embed_file=options.get('api_key_embed_file'))
    if transform is not None and any(target.resolve() == transform.path for target in targets):
        raise click.UsageError('Output must be distinct from the embedding transform file.')

    operation = command.name
    state = output / f'.~{operation}-batch.sqlite3' if directory else output.with_name(
        f'.~{output.name}.{operation}-batch.sqlite3'
    )
    signature = checkpoint_signature(operation, source, output, options, documents)
    with lock_checkpoint(state):
        with closing(sqlite3.connect(state, timeout=0)) as db:
            prepare_checkpoint(db, signature, targets, output, yes, state=state, batch=options.get('batch', False))
            if operation == 'detect' and options.get('batch'):
                # Keep committed groups durable for resume.
                db.execute('PRAGMA journal_mode=WAL').fetchone()
                db.execute('PRAGMA synchronous=FULL')
            done = restore_exports(db, documents, output, directory, operation)
            click.echo(f'{len(done)}/{len(documents)} documents already completed. '
                       f'Checkpoint: {os.path.relpath(state)}', err=True)
            try:
                process_pending(db, command, documents, done, output, directory, options)
                if db.in_transaction:
                    db.commit()
            except (KeyboardInterrupt, Exception) as exc:
                if db.in_transaction and not isinstance(exc, sqlite3.Error):
                    db.commit()
                raise
            summarize_collection(db, operation, options)
            if report_output is not None:
                export_embedding_detection(db, documents, report_output, options)
                click.echo(f'Detection report: {os.path.relpath(report_output)}', err=True)
        if operation == 'detect' and not directory:
            # The checkpoint can rebuild a partial CSV. Sync the completed file
            # and its directory entry before discarding that recovery data.
            with output.open('rb') as stream:
                os.fsync(stream.fileno())
            directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        remove_checkpoint(state)
    click.echo(f'Completed {len(documents)} documents. Output: {os.path.relpath(output)}', err=True)


def register_many_commands(group: click.Group, embed: click.Command, detect: click.Command) -> None:
    """Register collection variants of the CLI commands."""

    for command in (embed, detect):
        def callback(input_path, output, _command=command, **options):
            """Run a collection command with its configured operation."""

            try:
                run_collection(_command, input_path, output, options)
            except (OSError, UnicodeError, sqlite3.Error) as exc:
                raise click.ClickException(str(exc)) from exc

        parameters = [
            click.Argument(['input_path'], type=click.Path(exists=True, path_type=Path)),
            click.Argument(['output'], type=click.Path(path_type=Path), required=command.name != 'detect'),
            *([click.Option(['--no-report'], is_flag=True, help='Do not write a detection CSV report.')]
              if command.name == 'embed' else []),
            *(copy.copy(param) for param in command.params if param.name not in {'input_file', 'output_file'}),
        ]
        group.add_command(click.Command(
            f'{command.name}-many', callback=callback, params=parameters,
            help=(f'{command.name.title()} a directory of .txt files or JSONL file.' +
                  (' Print results when OUTPUT is omitted.' if command.name == 'detect' else '')),
        ))


def checkpointed[Result](function: Callable[..., Result], **callback_defaults: object) -> Callable[..., Result]:
    """Supply internal callback defaults and wrap single-document batch runs."""

    from .batch_tracking import tracking_path

    @wraps(function)
    def wrapper(*args: object, **kwargs: object) -> Result:
        """Run a command with its checkpoint when needed."""

        if args:
            kwargs = signature(function).bind_partial(*args, **kwargs).arguments
        if not kwargs.get('batch') or kwargs.get('prepared') is not None or kwargs.get('cancel'):
            return function(**(callback_defaults | kwargs))
        if kwargs.get('max_candidate_sets', 1) > 1:
            raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')
        source = kwargs['input_file'].resolve()
        output = kwargs.get('output_file')
        if output is None:
            raise click.UsageError('--batch requires an output file.')
        output = output.resolve()
        state = tracking_path()
        options = {key: value for key, value in kwargs.items()
                   if key not in {'input_file', 'output_file', 'prepared', 'render', 'yes'}}
        checkpoint = checkpoint_signature(function.__name__, source, output, options,
                                          [(source.name, source.read_text())])
        with lock_checkpoint(state):
            with closing(sqlite3.connect(state, timeout=0)) as db:
                prepare_checkpoint(db, checkpoint, [output], output, kwargs.get('yes', False), state=state, batch=True)
                result = function(**(callback_defaults | kwargs | {'yes': True}))
            remove_checkpoint(state)
        return result

    return wrapper
