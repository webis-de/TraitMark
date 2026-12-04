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

"""Generate sentence paraphrase candidates through the Responses API.

Each sentence is paraphrased by one request that asks for a fixed number of candidates as structured JSON output.
Requests are sent immediately from a small pool of worker threads or through the Batch API. Failed requests are
retried a few times; a sentence that still yields no valid paraphrases falls back to the original sentence as its
only candidate, so that a single refusal never aborts a whole collection.
"""

import json
from collections.abc import Callable
from concurrent.futures import CancelledError
from queue import Empty, Queue
from threading import Event, Lock, Thread

import click
from openai import APIStatusError, OpenAI, OpenAIError
from tqdm import tqdm

from .batches import BatchRequest, ContentRejected, MAX_CONTENT_ATTEMPTS, RetryableBatchError, is_content_rejection, \
    run_batches
from .provider import describe_api_error

MAX_PARAPHRASE_ATTEMPTS = MAX_CONTENT_ATTEMPTS
# How long idle workers wait for a job before checking whether they should stop.
WORKER_POLL_SECONDS = .05


def paraphrase_body(sentence: str, model: str, count: int, *, thinking_effort: str = 'low') -> dict:
    """Build an API request for sentence paraphrases."""

    return {
        'model': model,
        'store': False,
        'reasoning': {'effort': thinking_effort},
        'instructions': (
            f'Generate {count} distinct paraphrases of the input. '
            'Preserve its language, meaning, facts, and tone. '
            'Keep each paraphrase on one line and preserve the input\'s sentence boundaries. '
            'Rewrite a complete sentence as exactly one sentence and a fragment as a fragment. '
            'Keep the same ending punctuation, leaving the ending unpunctuated if the input is. '
            'Rewrite only the supplied text. Return paraphrases without explanations, '
            'introductions, or follow-up questions. '
            f'Return a JSON object with a "paraphrases" array of exactly {count} nonempty strings.'
        ),
        'input': sentence,
        'text': {
            'format': {
                'type': 'json_schema',
                'name': 'paraphrases',
                'strict': True,
                'schema': {
                    'type': 'object',
                    'properties': {
                        'paraphrases': {
                            'type': 'array',
                            'items': {'type': 'string'},
                            'minItems': count,
                            'maxItems': count,
                        },
                    },
                    'required': ['paraphrases'],
                    'additionalProperties': False,
                },
            },
        },
    }


def parse_paraphrases(body: dict, count: int) -> list[str]:
    """Extract and validate paraphrases from an API response."""

    if is_content_rejection(body):
        raise ContentRejected()
    content = [
        part
        for item in body.get('output', [])
        if item['type'] == 'message'
        for part in item['content']
    ]
    # A model refusal arrives as a message part rather than as an API error.
    if any(part['type'] == 'refusal' for part in content):
        raise ContentRejected()
    text = ''.join(part['text'] for part in content if part['type'] == 'output_text')
    if body.get('status') != 'completed' or not text:
        raise ValueError(f'Response returned no completed paraphrases (status: {body.get('status')}).')
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError('Expected a JSON object containing a paraphrases array.')
    candidates = payload.get('paraphrases')
    if not isinstance(candidates, list):
        raise ValueError(f'Expected {count} nonempty paraphrases; paraphrases is not an array.')
    if len(candidates) != count:
        raise ValueError(f'Expected {count} nonempty paraphrases; received {len(candidates)} entries.')
    invalid = [index for index, candidate in enumerate(candidates, start=1)
               if not isinstance(candidate, str) or not candidate.strip()]
    if invalid:
        raise ValueError(f'Expected {count} nonempty paraphrases; invalid entries at positions {invalid}.')
    return [candidate.strip() for candidate in candidates]


def corrected_body(body: dict, count: int) -> dict:
    """Repeat a request whose response was invalid, reminding the model of the expected output."""

    return {
        **body, 'instructions': body['instructions'] + (
            f' The previous response was invalid. Return exactly {count} nonempty '
            'strings in the paraphrases array.'
        ),
    }


def map_in_daemon_threads[T, R](
        function: Callable[[int, T], R], items: list[T], n_jobs: int, stopped: Event, progress_bar: tqdm,
) -> list[R]:
    """Apply ``function(index, item)`` to each item from up to ``n_jobs`` worker threads, preserving order.

    The first exception raised by ``function`` is re-raised. ``stopped`` is set when this returns or fails, which
    stops the workers; ``function`` can check it to abandon its work early.
    """

    results: list = [None] * len(items)
    jobs = Queue(maxsize=n_jobs)
    outcomes = Queue()

    def worker():
        """Process queued items until stopped."""

        while not stopped.is_set():
            try:
                index, item = jobs.get(timeout=WORKER_POLL_SECONDS)
            except Empty:
                continue

            if stopped.is_set():
                return

            try:
                result = function(index, item)
            except BaseException as exc:
                outcomes.put((index, None, exc))
            else:
                outcomes.put((index, result, None))

    # Daemon workers let SIGINT exit even while an HTTP request is blocked.
    # Unlike ThreadPoolExecutor, these are not joined by an interpreter exit hook.
    workers = [Thread(target=worker, daemon=True) for _ in range(min(n_jobs, len(items)))]
    remaining = iter(enumerate(items))
    try:
        # Keep at most one queued job per worker, refilling as results arrive, so that nothing is left to
        # cancel beyond the requests in flight.
        for _ in workers:
            jobs.put(next(remaining))

        for thread in workers:
            thread.start()

        for _ in items:
            index, result, error = outcomes.get()
            if error is not None:
                raise error
            results[index] = result
            progress_bar.update()
            item = next(remaining, None)
            if item is not None:
                jobs.put(item)
    finally:
        stopped.set()
    return results


def generate_paraphrases(
        client: OpenAI, sentences: list[str], model: str, count: int, *, batch: bool = False,
        n_jobs: int = 4,
        thinking_effort: str = 'low',
        progress: bool = True,
        many_mode: bool = False,
) -> list[list[str]]:
    """Generate paraphrase candidates for a collection of sentences.

    Returns ``count`` candidates per sentence, or the original sentence alone if every attempt failed.
    """

    if n_jobs < 1:
        raise ValueError('Number of jobs must be at least 1.')
    stopped = Event()
    lock = Lock()
    counts = {'retries': 0, 'fallbacks': 0}

    def report_counts():
        """Report aggregate paraphrasing retries and fallbacks."""

        if counts['retries'] or counts['fallbacks']:
            click.echo(f'Paraphrasing retries = {counts["retries"]}, '
                       f'original sentences retained after failed attempts = {counts["fallbacks"]}', err=True)

    def generate(index: int, body: dict, failure: Exception | None = None) -> list[str]:
        """Generate candidates for one sentence with retries.

        ``failure`` is the error of a failed batch request, which then counts as the first attempt. Rejected and
        transiently failed requests are repeated as they are; after an invalid response, the model is reminded
        of the expected output format.
        """

        first_attempt = 2 if failure is not None else 1
        for attempt in range(first_attempt, MAX_PARAPHRASE_ATTEMPTS + 1):
            if stopped.is_set():
                raise CancelledError()
            request_body = body

            if failure is not None:
                with lock:
                    counts['retries'] += 1
                if not isinstance(failure, (ContentRejected, RetryableBatchError)):
                    request_body = corrected_body(body, count)

            try:
                response = client.responses.create(**request_body)
            except APIStatusError as exc:
                if not is_content_rejection(exc):
                    raise ValueError(f'Paraphrasing sentence {index}: {describe_api_error(exc)}') from exc
                failure = ContentRejected()
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Paraphrasing sentence {index}: {exc}') from exc
            else:
                if stopped.is_set():
                    raise CancelledError()
                try:
                    return parse_paraphrases(response.model_dump(), count)
                except (KeyError, TypeError, ValueError) as exc:
                    failure = exc

        with lock:
            counts['fallbacks'] += 1
        return [body['input']]

    if not batch:
        def paraphrase(index: int, sentence: str) -> list[str]:
            """Paraphrase one sentence by its zero-based index."""

            return generate(index + 1, paraphrase_body(sentence, model, count, thinking_effort=thinking_effort))

        with tqdm(total=len(sentences), desc='Paraphrasing', unit='sentence', disable=not progress,
                  position=1 if many_mode else None, leave=False) as progress_bar:
            paraphrases = map_in_daemon_threads(paraphrase, sentences, n_jobs, stopped, progress_bar)
        report_counts()
        return paraphrases

    requests = (
        BatchRequest(f'sentence-{index}', paraphrase_body(sentence, model, count, thinking_effort=thinking_effort))
        for index, sentence in enumerate(sentences, start=1)
    )
    paraphrases = run_batches(
        client, '/v1/responses', 'Paraphrasing', requests,
        lambda body, _: parse_paraphrases(body, count),
        recover=lambda request, failure: generate(
            int(request.custom_id.removeprefix('sentence-')), request.body, failure,
        ),
    )
    report_counts()
    return paraphrases
