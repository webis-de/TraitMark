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

"""Submit, resume and collect OpenAI Batch API jobs.

Requests are written to JSONL files that respect the Batch API size limits, and each file is identified by a hash of
its contents. An interrupted command that rebuilds the same requests therefore reconnects to the batch it submitted
before instead of paying for it again (see :mod:`.batch_tracking`).

Requests the provider refuses on content-policy grounds, and requests that fail transiently inside a batch, can be
handed to a ``recover`` callback that retries them as immediate requests.
"""

import json
import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from tempfile import TemporaryFile
from contextvars import ContextVar
from threading import Event
from time import sleep
from typing import BinaryIO, Literal

import click
from openai import APIStatusError, OpenAI
from openai.types import Batch
from tqdm import tqdm

from .batch_tracking import find_batch, remember_batch

# Batch API limits per input file.
MAX_BATCH_INPUTS = 50_000
MAX_BATCH_BYTES = 200_000_000
POLL_SECONDS = 10

# Set by the asynchronous Python API: once the event is set, the run stops at its next status check.
cancel_requested: ContextVar[Event | None] = ContextVar('cancel_requested', default=None)
TERMINAL_STATUSES = {'completed', 'failed', 'expired', 'cancelled'}
# Terminal statuses after which an identical request file is submitted again instead of reconnected to.
RESUBMIT_STATUSES = {'failed', 'expired', 'cancelled'}
HASH_CHUNK_BYTES = 1024 * 1024
# Total attempts per request (including the first) before content is given up on.
MAX_CONTENT_ATTEMPTS = 3
# HTTP statuses with which providers report content rejections.
CONTENT_REJECTION_STATUSES = (400, 403, 422)
# Providers disagree on how they report refused content, so match known codes and message phrases.
CONTENT_REJECTION_CODES = {
    'content_filter', 'content_policy_violation', 'content_policy', 'content_rejected',
    'moderation_blocked', 'responsibleaipolicyviolation', 'safety_violation', 'safety_system',
}
CONTENT_REJECTION_MESSAGES = (
    'content policy', 'content filter', 'safety policy', 'safety system', 'blocked by moderation',
    'usage policies', 'blocked by a guardrail', 'triggered a guardrail',
)

type Endpoint = Literal['/v1/responses', '/v1/embeddings']


@dataclass(frozen=True)
class BatchRequest:
    """One API request, identified by a custom ID that is unique within a run.

    ``input_count`` is the number of inputs the request carries (e.g. texts in an embedding request).
    """

    custom_id: str
    body: dict
    input_count: int = 1


class ContentRejected(ValueError):
    """The provider refused to process the content."""

    def __init__(self):
        """Initialize a content-rejection error."""

        super().__init__('Provider declined the content.')


class RetryableBatchError(ValueError):
    """A request failed in the batch and can be retried independently."""


def is_content_rejection(details: APIStatusError | dict | None) -> bool:
    """Check whether a provider response indicates content rejection.

    Accepts an API error or a (possibly nested) error/response dictionary. Nested ``error`` and
    ``incomplete_details`` entries are searched recursively.
    """

    if isinstance(details, APIStatusError):
        return details.status_code in CONTENT_REJECTION_STATUSES and (
                is_content_rejection(details.body)
                or is_content_rejection({'code': details.code, 'type': details.type, 'message': str(details)})
        )
    if not isinstance(details, dict):
        return False
    return (
            any(str(details.get(key, '')).casefold() in CONTENT_REJECTION_CODES for key in ('code', 'type', 'reason'))
            or any(phrase in str(details.get('message', '')).casefold() for phrase in CONTENT_REJECTION_MESSAGES)
            or is_content_rejection(details.get('error'))
            or is_content_rejection(details.get('incomplete_details'))
    )


def submit_batch(
        client: OpenAI, requests: BinaryIO, endpoint: Endpoint, stage: str, size: int
) -> Batch:
    """Upload requests and submit an API batch."""

    requests.seek(0)
    file = client.files.create(file=(f'{stage.lower()}.jsonl', requests), purpose='batch')
    batch = client.batches.create(input_file_id=file.id, endpoint=endpoint, completion_window='24h')
    click.echo(f'Submitted {stage.lower()} batch {batch.id} with {size:,} requests.', err=True)
    return batch


def request_file_hash(requests: BinaryIO, endpoint: Endpoint) -> str:
    """Hash a request file together with its endpoint to recognize a resubmission of the same batch."""

    requests.seek(0)
    digest = hashlib.sha256(endpoint.encode())
    for chunk in iter(lambda: requests.read(HASH_CHUNK_BYTES), b''):
        digest.update(chunk)
    return digest.hexdigest()


def submit_or_reconnect(client: OpenAI, requests: BinaryIO, endpoint: Endpoint, stage: str, size: int) -> Batch:
    """Reconnect to a batch previously submitted for the same request file, or submit a new one."""

    request_hash = request_file_hash(requests, endpoint)
    previous = find_batch(request_hash)
    batch = client.batches.retrieve(previous) if previous else None
    if batch is not None and batch.status == 'cancelling':
        raise ValueError(f'Batch {batch.id} is still cancelling. Try again after it finishes.')
    if batch is None or batch.status in RESUBMIT_STATUSES:
        batch = submit_batch(client, requests, endpoint, stage, size)
        remember_batch(batch.id, request_hash, embedding=endpoint == '/v1/embeddings')
    else:
        click.echo(f'Reconnected to {stage.lower()} batch {batch.id} ({batch.status}).', err=True)
    return batch


def pause(seconds: float) -> None:
    """Wait between status checks, stopping early if the asynchronous caller was cancelled.

    A cancelled run stops like an interrupted one: the submitted batches keep running and
    are tracked, so running the same command again reconnects to them.
    """

    event = cancel_requested.get()
    if event is None:
        sleep(seconds)
    elif event.wait(seconds) or event.is_set():
        raise KeyboardInterrupt


def wait_for_batches(client: OpenAI, batches: list[Batch], stage: str, total: int) -> list[Batch]:
    """Poll API batches until they finish."""

    with tqdm(total=total, desc=stage, unit='request') as progress:
        while True:
            counts = [batch.request_counts for batch in batches if batch.request_counts is not None]
            completed = sum(count.completed for count in counts)
            failed = sum(count.failed for count in counts)
            statuses = Counter(batch.status for batch in batches)
            progress.n = completed + failed
            progress.set_postfix({
                'completed': completed,
                'failed': failed,
                'batches': ', '.join(f'{number} {status}' for status, number in statuses.items()),
            })
            if all(status in TERMINAL_STATUSES for status in statuses):
                return batches
            pause(POLL_SECONDS)
            # Only refresh batches that can still change.
            batches = [
                batch if batch.status in TERMINAL_STATUSES else client.batches.retrieve(batch.id)
                for batch in batches
            ]


def output_file_id(batch: Batch, stage: str) -> str:
    """Return the output file ID for a successful batch."""

    failed = batch.request_counts.failed if batch.request_counts is not None else 0
    if batch.status != 'completed' or failed or batch.error_file_id:
        message = f'{stage} batch {batch.id} has status {batch.status} and {failed} failed requests.'
        if batch.errors and batch.errors.data:
            message += f' {batch.errors.data[0].message}'
        if batch.error_file_id:
            message += f' Error file ID is {batch.error_file_id}.'
        if batch.output_file_id:
            message += f' Output file ID is {batch.output_file_id}.'
        raise ValueError(message)
    if not batch.output_file_id:
        raise ValueError(f'{stage} batch {batch.id} completed without an output file.')
    return batch.output_file_id


def read_batch_records(client: OpenAI, files: Iterable[str | None]) -> Iterator[dict]:
    """Stream records from batch result files."""

    for file_id in filter(None, files):
        with client.files.with_streaming_response.content(file_id) as output:
            for line in output.iter_lines():
                if line.strip():
                    yield json.loads(line)


def batch_line(request: BatchRequest, endpoint: Endpoint) -> bytes:
    """Encode a request as one line of a Batch API input file."""

    return (json.dumps({
        'custom_id': request.custom_id,
        'method': 'POST',
        'url': endpoint,
        'body': request.body,
    }, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def batch_rejected_content(batch: Batch) -> bool:
    """Check whether a batch failed as a whole only because of content rejections."""

    errors = batch.errors.data if batch.errors and batch.errors.data else []
    return batch.status == 'failed' and bool(errors) and all(
        is_content_rejection({'code': error.code, 'message': error.message}) for error in errors
    )


def result_files(batch: Batch, stage: str, recoverable: bool) -> tuple[str | None, ...]:
    """Select the result files to read for a finished batch.

    With recovery, a completed batch's error file is read as well so that its failed requests can be retried.
    Otherwise, any failure in the batch is an error.
    """

    if not recoverable or batch.status != 'completed' or not (batch.output_file_id or batch.error_file_id):
        return (output_file_id(batch, stage),)
    return batch.output_file_id, batch.error_file_id


def unsuccessful_record_error(record: dict, batch: Batch, recoverable: bool) -> ValueError:
    """Return the recoverable error for an unsuccessful batch record, or raise if it cannot be recovered."""

    custom_id = record['custom_id']
    response = record.get('response') or {}
    body = response.get('body')
    status = response.get('status_code')
    if (recoverable and status in (None, *CONTENT_REJECTION_STATUSES)
            and (is_content_rejection(record.get('error')) or is_content_rejection(body))):
        return ContentRejected()

    message = f'Batch {batch.id} returned an unsuccessful response for {custom_id}'
    if status is not None:
        message += f' (status {status})'
    error = record.get('error') or (body.get('error') if isinstance(body, dict) else None)
    if isinstance(error, dict) and error.get('code'):
        message += f': {error["code"]}'
    # A status of zero indicates that no HTTP response was recorded. Like server errors, it is transient.
    if recoverable and isinstance(status, int) and (status == 0 or 500 <= status < 600):
        return RetryableBatchError(message)
    raise ValueError(message)


def run_batches[T](
        client: OpenAI,
        endpoint: Endpoint,
        stage: str,
        requests: Iterable[BatchRequest],
        parse_result: Callable[[dict, int], T],
        *,
        recover: Callable[[BatchRequest, ValueError], T] | None = None,
) -> list[T]:
    """Submit, resume and collect batches of API requests.

    ``parse_result`` turns a successful response body into a result, given the request's input count. Without
    ``recover``, any failed request is an error. With it, content rejections, transient failures and unparsable
    responses are collected and passed to ``recover`` together with their request once all batches have finished.
    Results are returned in request order.
    """

    expected: dict[str, BatchRequest] = {}
    batches = []
    batch_ids = {}  # Batch ID -> custom IDs of the requests in that batch.
    pending = []  # Custom IDs of the requests in the file being written.
    failures: dict[str, ValueError] = {}
    input_count = 0

    def submit(file: BinaryIO) -> None:
        """Submit or reconnect to one batch request file."""

        try:
            batch = submit_or_reconnect(client, file, endpoint, stage, len(pending))
        except APIStatusError as exc:
            # The provider may refuse a whole upload because of its content. Retry its requests individually.
            if recover is None or not is_content_rejection(exc):
                raise
            failures.update((key, ContentRejected()) for key in pending)
        else:
            batches.append(batch)
            batch_ids[batch.id] = pending.copy()

    # Split the requests into as few files as the Batch API limits allow.
    with TemporaryFile() as file:
        for request in requests:
            line = batch_line(request, endpoint)
            if len(line) > MAX_BATCH_BYTES or request.input_count > MAX_BATCH_INPUTS:
                raise ValueError(f'Request {request.custom_id} exceeds the Batch API file limits.')
            # Each request has at least one input, so this also caps the number of requests.
            if input_count + request.input_count > MAX_BATCH_INPUTS or file.tell() + len(line) > MAX_BATCH_BYTES:
                submit(file)
                file.seek(0)
                file.truncate()
                pending.clear()
                input_count = 0
            file.write(line)
            expected[request.custom_id] = request
            pending.append(request.custom_id)
            input_count += request.input_count
        if pending:
            submit(file)

    results = {}
    completed = wait_for_batches(client, batches, stage, len(expected) - len(failures)) if batches else []
    for batch in completed:
        if recover is not None and batch_rejected_content(batch):
            failures.update((key, ContentRejected()) for key in batch_ids[batch.id])
            continue

        records = tqdm(read_batch_records(client, result_files(batch, stage, recover is not None)),
                       total=len(batch_ids[batch.id]), desc=f'Reading {stage.lower()} results', unit='request')
        for record in records:
            custom_id = record['custom_id']
            if custom_id not in expected or custom_id in results or custom_id in failures:
                raise ValueError(f'Batch {batch.id} returned an unexpected or duplicate ID {custom_id}.')
            response = record.get('response') or {}
            body = response.get('body')
            if response.get('status_code') != 200 or not isinstance(body, dict):
                failures[custom_id] = unsuccessful_record_error(record, batch, recover is not None)
                continue

            try:
                results[custom_id] = parse_result(body, expected[custom_id].input_count)
            except (KeyError, TypeError, ValueError) as exc:
                message = f'Batch {batch.id}, request {custom_id}: {exc}'
                if recover is None:
                    raise ValueError(message) from exc
                failures[custom_id] = exc if isinstance(exc, ContentRejected) else ValueError(message)

    if recover is not None and failures:
        with tqdm(total=len(failures), desc=f'Retrying {stage.lower()} requests', unit='request') as progress:
            for key, error in failures.items():
                results[key] = recover(expected[key], error)
                progress.update()

    if len(results) != len(expected):
        missing = next(custom_id for custom_id in expected if custom_id not in results)
        raise ValueError(f'The {stage.lower()} batches returned no result for {missing}.')

    return [results[custom_id] for custom_id in expected]
