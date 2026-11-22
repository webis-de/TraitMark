"""Track API batches by CLI invocation so they can be cancelled later."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import click
from openai import OpenAIError

from .api_errors import describe_api_error


def tracking_path():
    context = click.get_current_context(silent=True)
    if context is None or not context.params:
        return None
    params = {key: str(value) if isinstance(value, Path) else value
              for key, value in context.params.items() if key not in {'cancel', 'yes', 'n_jobs'}}
    identity = json.dumps({'command': context.command.name, 'params': params,
                           'base_url': os.environ.get('OPENAI_BASE_URL'),
                           'organization': os.environ.get('OPENAI_ORG_ID'),
                           'project': os.environ.get('OPENAI_PROJECT_ID')}, sort_keys=True, default=str)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return Path.cwd() / '.posthoc-watermarking-batches' / f'{digest}.json'


@contextmanager
def tracked_batches(path, *, create):
    if path is None or (not create and not path.exists()):
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, 'r+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        content = stream.read()
        ids = json.loads(content) if content else []
        try:
            yield ids
        finally:
            stream.seek(0)
            json.dump(ids, stream)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
            fcntl.flock(stream, fcntl.LOCK_UN)


def remember_batch(batch_id, request_hash):
    with tracked_batches(tracking_path(), create=True) as ids:
        if ids is not None:
            ids.append({'id': batch_id, 'request_hash': request_hash})


def find_batch(request_hash):
    with tracked_batches(tracking_path(), create=False) as ids:
        return next((item['id'] for item in reversed(ids or []) if item['request_hash'] == request_hash), None)


def clear_batches():
    with tracked_batches(tracking_path(), create=False) as ids:
        if ids is not None:
            ids.clear()


def has_batches():
    with tracked_batches(tracking_path(), create=False) as ids:
        return bool(ids)


def cancel_current_batches(api_key_file, endpoint, batch):
    if not batch:
        raise click.UsageError('--cancel requires --batch.')
    cancel_batches(tracking_path(), api_key_file, endpoint)


def cancel_batches(path, api_key_file, endpoint):
    with tracked_batches(path, create=False) as ids:
        if not ids:
            click.echo('No submitted batches found for this command.')
            return
        from .provider import api_client, read_api_key
        try:
            with api_client(read_api_key(api_key_file), endpoint) as client:
                for item in ids.copy():
                    batch_id = item['id']
                    batch = client.batches.retrieve(batch_id)
                    if batch.status in {'completed', 'failed', 'expired', 'cancelled'}:
                        click.echo(f'Batch {batch_id} is already {batch.status}.')
                        ids.remove(item)
                    elif batch.status == 'cancelling':
                        click.echo(f'Batch {batch_id} is already cancelling.')
                    else:
                        batch = client.batches.cancel(batch_id)
                        click.echo(f'Batch {batch_id}: {batch.status}.')
                        if batch.status in {'completed', 'failed', 'expired', 'cancelled'}:
                            ids.remove(item)
        except (OpenAIError, OSError, ValueError) as exc:
            raise click.ClickException(describe_api_error(exc)) from exc
