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

"""Record submitted API batches next to a command's output checkpoint.

Each batch is stored with the hash of its request file and the API key file and endpoint that submitted it. This
lets an interrupted command reconnect to its batches instead of resubmitting them, and lets ``--cancel`` cancel them
with the right credentials later.
"""

import os
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

import click
from openai import OpenAIError

SQLITE_TIMEOUT_SECONDS = 30
# Batch statuses that cancellation can no longer change.
UNCANCELLABLE_STATUSES = {'completed', 'failed', 'expired', 'cancelled', 'cancelling'}


def tracking_path():
    """Return the output checkpoint path for the current command.

    Returns ``None`` outside a CLI command or for commands without an output option, which disables tracking.
    Single and ``-many`` variants of a command share the same checkpoint name.
    """

    context = click.get_current_context(silent=True)
    if context is None:
        return None
    output = context.params.get('output') or context.params.get('output_file')
    if output is None:
        return None
    output = Path(output).resolve()
    name = context.command.name
    operation = name.removesuffix('-many')
    return output.with_name(f'.~{output.name}.{operation}-batch.sqlite3')


@contextmanager
def connect(path, *, create):
    """Open the SQLite batch tracking store.

    Yields ``None`` if tracking is disabled or, unless ``create`` is set, if no store exists yet.
    """

    if path is None or (not create and not path.exists()):
        yield None
        return
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=SQLITE_TIMEOUT_SECONDS)
    db.execute('CREATE TABLE IF NOT EXISTS api_batches (id TEXT NOT NULL, request_hash TEXT NOT NULL, '
               'api_key_file TEXT, endpoint TEXT, PRIMARY KEY (id, request_hash))')
    db.commit()
    with closing(db):
        yield db


# Stored instead of a key file path for keys given directly, which must never be written to disk.
DIRECT_KEY_PREFIX = 'direct-key:'


def key_reference(key_file) -> str | None:
    """Describe the credentials of a batch for the tracking store, without storing a secret."""

    from .provider import ApiKey

    if isinstance(key_file, ApiKey):
        return DIRECT_KEY_PREFIX + key_file.fingerprint()
    return str(key_file.resolve()) if key_file else None


def resolve_key_reference(reference: str | None):
    """Recover the key file, or the matching directly given key of the current run, from a stored reference."""

    if not reference or not reference.startswith(DIRECT_KEY_PREFIX):
        return Path(reference) if reference else None

    from .provider import ApiKey

    context = click.get_current_context(silent=True)
    params = context.params if context is not None else {}
    for key in (params.get('api_key_file'), params.get('api_key_embed_file')):
        if isinstance(key, ApiKey) and DIRECT_KEY_PREFIX + key.fingerprint() == reference:
            return key
    raise click.ClickException('These batches were submitted with an API key given in code. '
                               'Pass the same key to cancel them.')


def remember_batch(batch_id, request_hash, *, embedding):
    """Record a submitted batch and the provider that owns it."""

    with connect(tracking_path(), create=True) as db:
        if db is not None:
            options = click.get_current_context().params
            key_file = options.get('api_key_file')
            endpoint = options.get('endpoint')
            # Embedding requests may go to a separate provider.
            if embedding:
                key_file = options.get('api_key_embed_file') or key_file
                endpoint = options.get('endpoint_embed') or endpoint
            db.execute('INSERT OR REPLACE INTO api_batches VALUES (?, ?, ?, ?)',
                       (batch_id, request_hash, key_reference(key_file),
                        endpoint or os.environ.get('OPENAI_BASE_URL')))
            db.commit()


def find_batch(request_hash):
    """Find the previously submitted batch for a request hash."""

    with connect(tracking_path(), create=False) as db:
        if db is None:
            return None
        row = db.execute('SELECT id FROM api_batches WHERE request_hash = ? ORDER BY rowid DESC LIMIT 1',
                         (request_hash,)).fetchone()
        return row[0] if row else None


def has_batches(path):
    """Check whether the current checkpoint has submitted batches."""

    with connect(path, create=False) as db:
        return bool(db and db.execute('SELECT 1 FROM api_batches LIMIT 1').fetchone())


def matches_checkpoint(path):
    """Check whether the current command matches the checkpoint signature.

    Prevents ``--cancel`` from cancelling batches of a different run that happens to share the output path.
    """

    from .checkpoints import checkpoint_signature
    from .documents import read_documents

    context = click.get_current_context()
    params = context.params
    many = context.command.name.endswith('-many')
    source = Path(params['input_path'] if many else params['input_file']).resolve()
    output = Path(params.get('output') or params['output_file']).resolve()
    # Options that do not affect the results are not part of the signature.
    excluded = {'input_path', 'output', 'yes', 'cancel'} if many else {
        'input_file', 'output_file', 'prepared', 'render', 'yes', 'cancel'}
    options = {key: value for key, value in params.items() if key not in excluded}
    documents = read_documents(source) if many else [(source.name, source.read_text())]
    signature = checkpoint_signature(context.command.name.removesuffix('-many'), source, output, options, documents)

    with closing(sqlite3.connect(path)) as db:
        saved = db.execute('SELECT signature FROM metadata').fetchone()
    return bool(saved and saved[0] == signature)


def cancel_current_batches(batch):
    """Cancel batches belonging to the current command."""

    if not batch:
        raise click.UsageError('--cancel requires --batch.')
    path = tracking_path()
    if path is None or not path.exists() or not matches_checkpoint(path):
        click.echo('No submitted batches found for this command.')
        return
    status = cancel_batches(path)
    if status == 'cancelled':
        remove_cancelled_checkpoint(path)
    elif not status:
        discard_empty_checkpoint(path)


def remove_cancelled_checkpoint(path):
    """Remove a cancelled checkpoint when it is no longer in use.

    If another process holds the checkpoint, a ``cancel_requested`` marker makes that process remove the
    checkpoint when it releases its lock.
    """

    from .checkpoints import lock_checkpoint, remove_checkpoint

    try:
        with lock_checkpoint(path):
            remove_checkpoint(path)
            click.echo('Removed cancelled batch checkpoint.')
    except click.ClickException:
        with connect(path, create=False) as db:
            if db is not None:
                db.execute('CREATE TABLE IF NOT EXISTS cancel_requested (requested INTEGER)')
                db.commit()
        # The other process may have stopped before it saw the marker. Taking and releasing the lock
        # ourselves then removes the checkpoint, since releasing honours the marker.
        try:
            with lock_checkpoint(path):
                pass
        except click.ClickException:
            click.echo('Cancellation requested. The active process will remove its checkpoint when it stops.')


def discard_empty_checkpoint(path):
    """Remove an interrupted checkpoint only when it belongs to this command and has no work."""

    if path is None or not path.exists():
        return

    from .checkpoints import lock_checkpoint, remove_checkpoint

    try:
        with lock_checkpoint(path):
            with closing(sqlite3.connect(path)) as db:
                results = db.execute('SELECT 1 FROM results LIMIT 1').fetchone()
                batches = db.execute('SELECT 1 FROM api_batches LIMIT 1').fetchone()
            if not results and not batches:
                remove_checkpoint(path)
                click.echo('Removed empty checkpoint. No API batch had been submitted.')
    except click.ClickException:
        click.echo('The checkpoint is in use. No submitted batch was found for this command.')


def cancel_batches(path):
    """Request cancellation of the batches in a checkpoint.

    Returns ``False`` if there are no batches, ``'cancelled'`` if at least one batch is (being) cancelled, and
    ``'finished'`` if all batches had already finished.
    """

    with connect(path, create=False) as db:
        if db is None:
            click.echo('No submitted batches found for this command.')
            return False

        # Group batches by the credentials and endpoint that submitted them.
        routes = defaultdict(list)
        for batch_id, key_file, url in db.execute('SELECT id, api_key_file, endpoint FROM api_batches'):
            routes[resolve_key_reference(key_file), url].append(batch_id)
        if not routes:
            click.echo('No submitted batches found for this command.')
            return False

        from .provider import api_client, describe_api_error, read_api_key

        try:
            cancelled = False
            for (key_file, url), batch_ids in routes.items():
                with api_client(read_api_key(key_file), url) as client:
                    for batch_id in batch_ids:
                        batch = client.batches.retrieve(batch_id)
                        if batch.status in UNCANCELLABLE_STATUSES:
                            click.echo(f'Batch {batch_id} is already {batch.status}.')
                        else:
                            batch = client.batches.cancel(batch_id)
                            click.echo(f'Batch {batch_id}: {batch.status}.')
                        cancelled |= batch.status in {'cancelling', 'cancelled'}
        except (OpenAIError, OSError, ValueError) as exc:
            raise click.ClickException(describe_api_error(exc)) from exc

        return 'cancelled' if cancelled else 'finished'
