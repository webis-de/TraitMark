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

import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from tempfile import TemporaryFile
from time import sleep
from typing import BinaryIO, Literal

import click
from openai import OpenAI
from openai.types import Batch
from tqdm import tqdm

MAX_BATCH_INPUTS = 50_000
MAX_BATCH_BYTES = 200_000_000
POLL_SECONDS = 10
TERMINAL_STATUSES = {'completed', 'failed', 'expired', 'cancelled'}

type Endpoint = Literal['/v1/responses', '/v1/embeddings']


@dataclass(frozen=True)
class BatchRequest:
    custom_id: str
    body: dict
    input_count: int = 1


def submit_batch(
        client: OpenAI, requests: BinaryIO, endpoint: Endpoint, stage: str, size: int
) -> Batch:
    requests.seek(0)
    file = client.files.create(file=(f'{stage.lower()}.jsonl', requests), purpose='batch')
    batch = client.batches.create(input_file_id=file.id, endpoint=endpoint, completion_window='24h')
    click.echo(f'Submitted {stage.lower()} batch {batch.id} with {size:,} requests.', err=True)
    return batch


def wait_for_batches(client: OpenAI, batches: list[Batch], stage: str, total: int) -> list[Batch]:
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
            sleep(POLL_SECONDS)
            batches = [
                batch if batch.status in TERMINAL_STATUSES else client.batches.retrieve(batch.id)
                for batch in batches
            ]


def output_file_id(batch: Batch, stage: str) -> str:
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


def run_batches[T](
        client: OpenAI,
        endpoint: Endpoint,
        stage: str,
        requests: Iterable[BatchRequest],
        parse_result: Callable[[dict, int], T],
) -> list[T]:
    expected = {}
    batches = []
    request_count = input_count = 0
    with TemporaryFile() as file:
        for request in requests:
            line = (json.dumps({
                'custom_id': request.custom_id,
                'method': 'POST',
                'url': endpoint,
                'body': request.body,
            }, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
            if len(line) > MAX_BATCH_BYTES or request.input_count > MAX_BATCH_INPUTS:
                raise ValueError(f'Request {request.custom_id} exceeds the Batch API file limits.')
            # Each request has at least one input, so this also caps the number of requests.
            if input_count + request.input_count > MAX_BATCH_INPUTS or file.tell() + len(line) > MAX_BATCH_BYTES:
                batches.append(submit_batch(client, file, endpoint, stage, request_count))
                file.seek(0)
                file.truncate()
                request_count = input_count = 0
            file.write(line)
            expected[request.custom_id] = request.input_count
            request_count += 1
            input_count += request.input_count
        if request_count:
            batches.append(submit_batch(client, file, endpoint, stage, request_count))
    if not batches:
        return []

    results = {}
    for batch in wait_for_batches(client, batches, stage, len(expected)):
        with client.files.with_streaming_response.content(output_file_id(batch, stage)) as output:
            for line in output.iter_lines():
                if not line.strip():
                    continue
                record = json.loads(line)
                custom_id = record['custom_id']
                if custom_id not in expected or custom_id in results:
                    raise ValueError(f'Batch {batch.id} returned an unexpected or duplicate ID {custom_id}.')
                response = record.get('response') or {}
                if response.get('status_code') != 200 or not isinstance(response.get('body'), dict):
                    raise ValueError(f'Batch {batch.id} returned an unsuccessful response for {custom_id}.')
                try:
                    results[custom_id] = parse_result(response['body'], expected[custom_id])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f'Batch {batch.id}, request {custom_id}: {exc}') from exc
    if len(results) != len(expected):
        missing = next(custom_id for custom_id in expected if custom_id not in results)
        raise ValueError(f'The {stage.lower()} batches returned no result for {missing}.')
    return [results[custom_id] for custom_id in expected]
