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

"""Resumable SQLite checkpoints for long-running embedding and detection runs.

A checkpoint stores a *signature* of the run (inputs, output, and every setting that
affects the results) plus the results completed so far. Rerunning the same command
resumes from the checkpoint; changing inputs or settings asks to restart instead.
"""

import fcntl
import hashlib
import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing, contextmanager
from pathlib import Path

import click

from .defaults import DEFAULT_ALIGNMENT_DRIFT, DEFAULT_ALIGNMENT_EDITS
from .documents import confirm_overwrite

# Options that affect only how a run executes, never what it produces.
EXECUTION_OPTIONS = frozenset({
    'api_key_file', 'api_key_embed_file', 'n_jobs', 'embedding_batch_size', 'batch', 'cancel', 'no_cache', 'no_report',
})


def remove_checkpoint(state: Path) -> None:
    """Remove a checkpoint and its SQLite sidecar files."""

    for suffix in ('-journal', '-wal', '-shm', ''):
        Path(str(state) + suffix).unlink(missing_ok=True)


@contextmanager
def lock_checkpoint(state: Path):
    """Hold an exclusive lock on a checkpoint for the duration of a run.

    A checkpoint whose batches were cancelled while the lock was held is removed on release.
    """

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


def result_settings(options: dict) -> dict:
    """Reduce command options to the settings that determine the results.

    Options that a run ignores (for example LSH parameters with Fourier seeding) and
    options left at defaults that older checkpoints did not record are dropped, so
    equivalent runs produce the same signature.
    """

    settings = {key: value for key, value in options.items() if key not in EXECUTION_OPTIONS}
    # --segmenter and --resplit-long-sentences are recorded as part of the segmentation language, as the commands
    # pass them on.
    if ('resplit_long_sentences' in settings or 'segmenter' in settings) and 'language' in settings:
        from .rewrites import segmentation_language
        resplit = settings.pop('resplit_long_sentences', False)
        settings['language'] = segmentation_language(settings['language'], resplit, settings.pop('segmenter', 'pysbd'))

    transform = settings.pop('embedding_transform', None)
    if transform is not None:
        settings.update(transform.metadata())
    if settings.get('endpoint_embed') is None:
        settings.pop('endpoint_embed', None)

    # Drop settings belonging to scoring or seeding methods that are not in use.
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

    # Alignment settings only matter with --align. The calibration tag invalidates
    # checkpoints written by earlier, incompatible alignment implementations.
    drift = settings.pop('alignment_drift', DEFAULT_ALIGNMENT_DRIFT)
    if settings.get('align'):
        settings['alignment_calibration'] = 'edit-search-random-key-v1'
        if drift < settings.get('alignment_edits', DEFAULT_ALIGNMENT_EDITS):
            settings['alignment_drift'] = drift
    else:
        for key in ('align', 'alignment_edits', 'alignment_resamples'):
            settings.pop(key, None)

    if settings.get('max_candidate_sets') == 1:
        settings.pop('max_candidate_sets')
    settings['endpoint'] = settings.get('endpoint') or os.environ.get('OPENAI_BASE_URL')
    return settings


def checkpoint_signature(operation: str, source: Path, output: Path, options: dict, documents) -> str:
    """Identify a run by its inputs and result settings, without storing credentials."""

    return json.dumps({
        'operation': operation,
        'source': str(source),
        'output': str(output),
        'settings': result_settings(options),
        'organization': os.environ.get('OPENAI_ORG_ID'),
        'project': os.environ.get('OPENAI_PROJECT_ID'),
        'documents': [(key, hashlib.sha256(text.encode()).hexdigest()) for key, text in documents],
    }, sort_keys=True)


def prepare_checkpoint(db, signature: str, targets: list[Path], output: Path, yes: bool, *,
                       state: Path, batch: bool) -> None:
    """Initialize a new checkpoint or decide whether to resume an existing one."""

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
        # Batches submitted for the old settings would otherwise keep running and be billed.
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
        # Immediate runs keep the database locked so that a concurrent run cannot interleave results.
        db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('UPDATE metadata SET signature = signature')
        db.commit()


def run_with_batch_checkpoint[Result](operation: str, function: Callable[..., Result], options: dict) -> Result:
    """Run a single-document command in Batch API mode under a checkpoint.

    The checkpoint records the submitted API batches, so an interrupted run can
    reconnect to them instead of submitting (and paying for) them again.
    """

    from .batch_tracking import tracking_path

    output = options.get('output_file')
    if output is None:
        raise click.UsageError('--batch requires an output file.')

    source = options['input_file'].resolve()
    output = output.resolve()
    state = tracking_path()
    settings = {key: value for key, value in options.items() if key not in {'input_file', 'output_file', 'yes'}}
    signature = checkpoint_signature(operation, source, output, settings, [(source.name, source.read_text())])

    with lock_checkpoint(state):
        with closing(sqlite3.connect(state, timeout=0)) as db:
            prepare_checkpoint(db, signature, [output], output, options.get('yes', False), state=state, batch=True)
            result = function(**{key: value for key, value in options.items() if key != 'yes'})
        remove_checkpoint(state)
    return result
