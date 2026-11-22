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

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import click
from openai import OpenAIError


def tracking_path():
    """Return the output checkpoint path for the current command."""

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
    """Open the SQLite batch tracking store."""

    if path is None or (not create and not path.exists()):
        yield None
        return
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute('CREATE TABLE IF NOT EXISTS api_batches (id TEXT PRIMARY KEY, request_hash TEXT NOT NULL)')
    db.commit()
    with closing(db):
        yield db


def remember_batch(batch_id, request_hash):
    """Record a submitted batch and its request hash."""

    with connect(tracking_path(), create=True) as db:
        if db is not None:
            db.execute('INSERT OR REPLACE INTO api_batches VALUES (?, ?)', (batch_id, request_hash))
            db.commit()


def find_batch(request_hash):
    """Find the previously submitted batch for a request hash."""

    with connect(tracking_path(), create=False) as db:
        if db is None:
            return None
        row = db.execute('SELECT id FROM api_batches WHERE request_hash = ? ORDER BY rowid DESC LIMIT 1',
                         (request_hash,)).fetchone()
        return row[0] if row else None


def has_batches():
    """Check whether the current checkpoint has submitted batches."""

    with connect(tracking_path(), create=False) as db:
        return bool(db and db.execute('SELECT 1 FROM api_batches LIMIT 1').fetchone())


def matches_checkpoint(path):
    """Check whether the current command matches the checkpoint signature."""

    from .document_batches import checkpoint_signature, read_documents

    context = click.get_current_context()
    params = context.params
    many = context.command.name.endswith('-many')
    source = Path(params['input_path'] if many else params['input_file']).resolve()
    output = Path(params.get('output') or params['output_file']).resolve()
    excluded = {'input_path', 'output', 'yes', 'cancel'} if many else {
        'input_file', 'output_file', 'prepared', 'render', 'yes', 'cancel'}
    options = {key: value for key, value in params.items() if key not in excluded}
    documents = read_documents(source) if many else [(source.name, source.read_text())]
    signature = checkpoint_signature(context.command.name.removesuffix('-many'), source, output, options, documents)

    with closing(sqlite3.connect(path)) as db:
        saved = db.execute('SELECT signature FROM metadata').fetchone()
    return bool(saved and saved[0] == signature)


def cancel_current_batches(api_key_file, endpoint, batch):
    """Cancel batches belonging to the current command."""

    if not batch:
        raise click.UsageError('--cancel requires --batch.')
    path = tracking_path()
    if path is None or not path.exists() or not matches_checkpoint(path):
        click.echo('No submitted batches found for this command.')
        return
    status = cancel_batches(path, api_key_file, endpoint)
    if status == 'cancelled':
        remove_cancelled_checkpoint(path)
    elif not status:
        discard_empty_checkpoint(path)


def remove_cancelled_checkpoint(path):
    """Remove a cancelled checkpoint when it is no longer in use."""

    from .document_batches import lock_checkpoint, remove_checkpoint

    try:
        with lock_checkpoint(path):
            remove_checkpoint(path)
            click.echo('Removed cancelled batch checkpoint.')
    except click.ClickException:
        with connect(path, create=False) as db:
            if db is not None:
                db.execute('CREATE TABLE IF NOT EXISTS cancel_requested (requested INTEGER)')
                db.commit()
        try:
            with lock_checkpoint(path):
                pass
        except click.ClickException:
            click.echo('Cancellation requested. The active process will remove its checkpoint when it stops.')


def discard_empty_checkpoint(path):
    """Remove an interrupted checkpoint only when it belongs to this command and has no work."""

    if path is None or not path.exists():
        return

    from .document_batches import lock_checkpoint, remove_checkpoint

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


def cancel_batches(path, api_key_file, endpoint):
    """Request cancellation of the batches in a checkpoint."""

    with connect(path, create=False) as db:
        if db is None:
            click.echo('No submitted batches found for this command.')
            return False

        rows = db.execute('SELECT id FROM api_batches').fetchall()
        if not rows:
            click.echo('No submitted batches found for this command.')
            return False

        from .provider import api_client, describe_api_error, read_api_key

        try:
            cancelled = False
            with api_client(read_api_key(api_key_file), endpoint) as client:
                for (batch_id,) in rows:
                    batch = client.batches.retrieve(batch_id)
                    if batch.status in {'completed', 'failed', 'expired', 'cancelled', 'cancelling'}:
                        click.echo(f'Batch {batch_id} is already {batch.status}.')
                    else:
                        batch = client.batches.cancel(batch_id)
                        click.echo(f'Batch {batch_id}: {batch.status}.')
                    cancelled |= batch.status in {'cancelling', 'cancelled'}
        except (OpenAIError, OSError, ValueError) as exc:
            raise click.ClickException(describe_api_error(exc)) from exc

        return 'cancelled' if cancelled else 'finished'
