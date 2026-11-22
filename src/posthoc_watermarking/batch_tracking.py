"""Track submitted API batches in the output's SQLite checkpoint."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import click
from openai import OpenAIError


def invocation_id():
    context = click.get_current_context(silent=True)
    if context is None or not context.params:
        return None
    params = {key: str(value) if isinstance(value, Path) else value
              for key, value in context.params.items() if key not in {'cancel', 'yes', 'n_jobs'}}
    identity = json.dumps({'command': context.command.name, 'params': params,
                           'base_url': os.environ.get('OPENAI_BASE_URL'),
                           'organization': os.environ.get('OPENAI_ORG_ID'),
                           'project': os.environ.get('OPENAI_PROJECT_ID')}, sort_keys=True, default=str)
    return hashlib.sha256(identity.encode()).hexdigest()


def tracking_path():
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
    if path is None or (not create and not path.exists()):
        yield None
        return
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute('CREATE TABLE IF NOT EXISTS api_batches '
               '(id TEXT PRIMARY KEY, invocation TEXT NOT NULL, request_hash TEXT NOT NULL)')
    db.commit()
    with closing(db):
        yield db


def remember_batch(batch_id, request_hash):
    with connect(tracking_path(), create=True) as db:
        if db is not None:
            db.execute('INSERT OR REPLACE INTO api_batches VALUES (?, ?, ?)',
                       (batch_id, invocation_id(), request_hash))
            db.commit()


def find_batch(request_hash):
    with connect(tracking_path(), create=False) as db:
        if db is None:
            return None
        row = db.execute('SELECT id FROM api_batches WHERE invocation = ? AND request_hash = ? '
                         'ORDER BY rowid DESC LIMIT 1', (invocation_id(), request_hash)).fetchone()
        return row[0] if row else None


def has_batches():
    with connect(tracking_path(), create=False) as db:
        return bool(db and db.execute('SELECT 1 FROM api_batches WHERE invocation = ? LIMIT 1',
                                      (invocation_id(),)).fetchone())


def cancel_current_batches(api_key_file, endpoint, batch):
    if not batch:
        raise click.UsageError('--cancel requires --batch.')
    path = tracking_path()
    if not cancel_batches(path, api_key_file, endpoint, invocation_id()):
        discard_empty_checkpoint(path)


def discard_empty_checkpoint(path):
    """Remove an interrupted checkpoint only when it belongs to this command and has no work."""
    if path is None or not path.exists():
        return

    from .document_batches import lock_checkpoint, remove_checkpoint

    try:
        with lock_checkpoint(path):
            with closing(sqlite3.connect(path)) as db:
                saved = db.execute('SELECT invocation FROM batch_identity').fetchone()
                results = db.execute('SELECT 1 FROM results LIMIT 1').fetchone()
                batches = db.execute('SELECT 1 FROM api_batches LIMIT 1').fetchone()
            if saved and saved[0] == invocation_id() and not results and not batches:
                remove_checkpoint(path)
                click.echo('Removed empty checkpoint. No API batch had been submitted.')
    except click.ClickException:
        click.echo('The checkpoint is in use. No submitted batch was found for this command.')


def cancel_batches(path, api_key_file, endpoint, invocation=None):
    with connect(path, create=False) as db:
        if db is None:
            click.echo('No submitted batches found for this command.')
            return False
        rows = (db.execute('SELECT id FROM api_batches WHERE invocation = ?', (invocation,)).fetchall()
                if invocation else db.execute('SELECT id FROM api_batches').fetchall())
        if not rows:
            click.echo('No submitted batches found for this command.')
            return False
        from .provider import api_client, describe_api_error, read_api_key
        try:
            with api_client(read_api_key(api_key_file), endpoint) as client:
                for (batch_id,) in rows:
                    batch = client.batches.retrieve(batch_id)
                    if batch.status in {'completed', 'failed', 'expired', 'cancelled', 'cancelling'}:
                        click.echo(f'Batch {batch_id} is already {batch.status}.')
                    else:
                        batch = client.batches.cancel(batch_id)
                        click.echo(f'Batch {batch_id}: {batch.status}.')
        except (OpenAIError, OSError, ValueError) as exc:
            raise click.ClickException(describe_api_error(exc)) from exc
        return True
