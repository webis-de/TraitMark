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
from concurrent.futures import CancelledError
from queue import Empty, Queue
from threading import Event, Lock, Thread

import click
from openai import APIStatusError, OpenAI, OpenAIError
from .provider import describe_api_error
from tqdm import tqdm

from .batches import BatchRequest, ContentRejected, MAX_CONTENT_ATTEMPTS, RetryableBatchError, is_content_rejection, \
    run_batches

MAX_PARAPHRASE_ATTEMPTS = MAX_CONTENT_ATTEMPTS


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


def generate_paraphrases(
        client: OpenAI, sentences: list[str], model: str, count: int, *, batch: bool = False,
        n_jobs: int = 4,
        thinking_effort: str = 'low',
        progress: bool = True,
        many_mode: bool = False,
) -> list[list[str]]:
    """Generate paraphrase candidates for a collection of sentences."""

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
        """Generate candidates for one sentence with retries."""

        first_attempt = 2 if failure is not None else 1
        for attempt in range(first_attempt, MAX_PARAPHRASE_ATTEMPTS + 1):
            if stopped.is_set():
                raise CancelledError()
            request_body = body

            if failure is not None:
                with lock:
                    counts['retries'] += 1
                if not isinstance(failure, (ContentRejected, RetryableBatchError)):
                    request_body = {
                        **body, 'instructions': body['instructions'] + (
                            f' The previous response was invalid. Return exactly {count} nonempty '
                            'strings in the paraphrases array.'
                        ),
                    }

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
        paraphrases = [[] for _ in sentences]
        jobs = Queue(maxsize=n_jobs)
        results = Queue()

        def worker():
            """Process queued paraphrasing requests."""

            while not stopped.is_set():
                try:
                    index, sentence = jobs.get(timeout=.05)
                except Empty:
                    continue

                if stopped.is_set():
                    return

                try:
                    body = paraphrase_body(sentence, model, count, thinking_effort=thinking_effort)
                    result = generate(index + 1, body)
                except BaseException as exc:
                    results.put((index, None, exc))
                else:
                    results.put((index, result, None))

        # Daemon workers let SIGINT exit even while an HTTP request is blocked.
        # Unlike ThreadPoolExecutor, these are not joined by an interpreter exit hook.
        workers = [Thread(target=worker, daemon=True) for _ in range(min(n_jobs, len(sentences)))]
        remaining = iter(enumerate(sentences))
        try:
            for _ in workers:
                jobs.put(next(remaining))

            for thread in workers:
                thread.start()

            with tqdm(total=len(sentences), desc='Paraphrasing', unit='sentence', disable=not progress,
                      position=1 if many_mode else None, leave=False) as progress_bar:
                for _ in sentences:
                    index, result, error = results.get()
                    if error is not None:
                        raise error
                    paraphrases[index] = result
                    progress_bar.update()
                    item = next(remaining, None)
                    if item is not None:
                        jobs.put(item)
        finally:
            stopped.set()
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
