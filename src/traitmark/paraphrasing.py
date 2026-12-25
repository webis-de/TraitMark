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
import math
import re
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import CancelledError, Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Condition, Event, Lock, Thread

import click
from openai import APIStatusError, OpenAI, OpenAIError
from tqdm import tqdm

from .batches import BatchRequest, ContentRejected, MAX_CONTENT_ATTEMPTS, RetryableBatchError, is_content_rejection, \
    run_batches
from .provider import describe_api_error

MAX_PARAPHRASE_ATTEMPTS = MAX_CONTENT_ATTEMPTS
# How long idle workers wait for a job before checking whether they should stop.
WORKER_POLL_SECONDS = .05
# How often waiting threads check for interruptions and for changes of the concurrency limit.
PREFETCH_POLL_SECONDS = .5
# Paraphrases of upcoming documents are requested up to this many times the concurrency limit ahead, but at least
# PREFETCH_MIN_LOOKAHEAD sentences, so that a slow request of the current document does not idle the server, even
# with long documents. Prefetched paraphrases take little memory but are lost if the run is interrupted.
PREFETCH_LOOKAHEAD = 4
PREFETCH_MIN_LOOKAHEAD = 2048
# A document whose paraphrases are all ready still needs selecting rewrites, so it counts as almost finished.
PREFETCH_PROGRESS_CAP = .99


# Output tokens a paraphrase may take per input character (about four characters make a token, and a paraphrase may
# be twice as long) and per paraphrase for its JSON string, plus those of the JSON object.
PARAPHRASE_TOKENS_PER_CHARACTER = .5
PARAPHRASE_TOKENS_PER_CANDIDATE = 32
PARAPHRASE_TOKENS_OVERHEAD = 64
# Reasoning tokens count as output; without a limit for an effort, requests have no output limit.
REASONING_TOKEN_ALLOWANCE = {'none': 0, 'minimal': 1024, 'low': 4096}
# The output limit leaves room for the prompt within the server's context length: at most this many tokens per
# character of the instructions and input (generous, as English text averages about a quarter), plus the chat template.
PROMPT_TOKENS_PER_CHARACTER = .5
PROMPT_TOKENS_OVERHEAD = 256
# After the server rejects a request as longer than its context, its output limit is lowered by this factor.
CONTEXT_OVERFLOW_SHRINK = .75


def paraphrase_token_limit(sentence: str, count: int, thinking_effort: str) -> int | None:
    """The output token limit of a paraphrase request, or ``None`` for none.

    Models occasionally repeat themselves until they reach the server's output limit, which takes minutes and holds
    up the document; with this limit, such a response fails quickly and is requested again.
    """

    if thinking_effort not in REASONING_TOKEN_ALLOWANCE:
        return None
    per_candidate = math.ceil(len(sentence) * PARAPHRASE_TOKENS_PER_CHARACTER) + PARAPHRASE_TOKENS_PER_CANDIDATE
    return count * per_candidate + PARAPHRASE_TOKENS_OVERHEAD + REASONING_TOKEN_ALLOWANCE[thinking_effort]


def model_context_length(client, model: str) -> int | None:
    """The context length (``max_model_len``) that a vLLM server reports for ``model``, or ``None``."""

    try:
        for entry in client.models.list():
            if entry.id == model:
                length = entry.model_dump().get('max_model_len')
                return length if isinstance(length, int) and length > 0 else None
    except Exception:  # Other providers need not list models or report their context.
        return None
    return None


def fit_output_limit(body: dict, context_length: int | None, scale: float = 1.) -> dict:
    """``body`` with its output limit scaled by ``scale`` and lowered to fit the prompt into ``context_length``."""

    if 'max_output_tokens' not in body:
        return body
    limit = math.floor(body['max_output_tokens'] * scale)
    if context_length is not None:
        prompt = math.ceil((len(body.get('instructions', '')) + len(str(body.get('input', ''))))
                           * PROMPT_TOKENS_PER_CHARACTER) + PROMPT_TOKENS_OVERHEAD
        limit = min(limit, context_length - prompt)
    return {**body, 'max_output_tokens': max(1, limit)}


def is_context_overflow(exc: APIStatusError) -> bool:
    """Whether the server rejected a request as longer than its context."""

    message = str(getattr(exc, 'message', '') or exc).lower()
    return exc.status_code == 400 and ('max_model_len' in message or 'context length' in message)


class ContextOverflow(ValueError):
    """The server rejected a request as longer than its context."""


def paraphrase_body(sentence: str, model: str, count: int, *, thinking_effort: str = 'low') -> dict:
    """Build an API request for sentence paraphrases."""

    limit = paraphrase_token_limit(sentence, count, thinking_effort)
    return {
        **({'max_output_tokens': limit} if limit is not None else {}),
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


# Quotation marks and brackets at a sentence's edges usually belong to a quotation or parenthesis that spans several
# sentences, or were attached to the sentence by the segmenter (e.g. the opening quotation mark of the next one).
# Models tend to drop or change them, which moves sentence boundaries when the rewritten text is segmented again,
# so that the candidate must be discarded. Single quotation marks only count if whitespace separates them from the
# sentence, as they may otherwise be apostrophes (e.g. "'em", "dressin'").
_EDGE_MARKS = '"\u201c\u201d\u201e\u00ab\u00bb()[]'
_LEADING_EDGE = re.compile(rf"^(?:[{re.escape(_EDGE_MARKS)}\s]|['\u2018\u2019](?=\s))+")
_TRAILING_EDGE = re.compile(rf"(?:[{re.escape(_EDGE_MARKS)}\s]|(?<=\s)['\u2018\u2019])+$")


_MARK_STYLES = str.maketrans('\u201c\u201d\u201e\u00ab\u00bb\u2018\u2019', '"""""\'\'')
_SPACED_SINGLE_QUOTE = re.compile(r"(?<=\s)'|'(?=\s)")


def _marks(text: str) -> tuple:
    """The quotation marks and brackets of ``text``, regardless of their style. Single quotation marks only count
    if whitespace separates them from a word."""

    text = text.strip().translate(_MARK_STYLES)
    return (sorted(char for char in text if char in '"()[]'), len(_SPACED_SINGLE_QUOTE.findall(text)))


_FINAL_PUNCTUATION = re.compile(r'[.!?\u2026]+$')


def restore_final_punctuation(sentence: str, candidate: str) -> str:
    """``candidate`` with the final punctuation of ``sentence`` if it has none, which would merge it with the next
    sentence. Punctuation goes before trailing quotation marks and brackets."""

    def split(text):
        match = _TRAILING_EDGE.search(text)
        return (text[:match.start()], text[match.start():]) if match else (text, '')

    body, _ = split(sentence.strip())
    final = _FINAL_PUNCTUATION.search(body)
    candidate_body, marks = split(candidate)
    if final is None or not candidate_body.strip() or candidate_body.rstrip()[-1] in '.!?\u2026,;:':
        return candidate
    return candidate_body.rstrip() + final.group() + marks


def restore_edge_marks(sentence: str, candidate: str) -> str:
    """``candidate`` with the quotation marks and brackets at the start and end of ``sentence`` in place of its own,
    if it has other quotation marks or brackets than ``sentence`` and that gives it the same.

    Candidates with the same marks, if perhaps in another style or place, are returned unchanged, as are those that
    dropped or added marks inside the sentence.
    """

    if _marks(sentence) == _marks(candidate):
        return candidate
    original = candidate
    for edge, attach in ((_LEADING_EDGE, lambda marks, text: marks + text),
                         (_TRAILING_EDGE, lambda marks, text: text + marks)):
        match = edge.search(sentence.strip())
        marks = match.group().strip() if match else ''
        own = edge.search(candidate)
        own_marks = own.group().strip() if own else ''
        if marks == own_marks:
            continue
        if own is None:
            rest = candidate
        else:
            rest = candidate[:own.start()] if edge is _TRAILING_EDGE else candidate[own.end():]
        if not rest.strip():
            continue
        # Keep the sentence's whitespace between the marks and the text, e.g. "lady. '".
        if edge is _LEADING_EDGE:
            marks = match.group().lstrip() if match else ''
            candidate = attach(marks, rest.lstrip())
        else:
            marks = match.group().rstrip() if match else ''
            candidate = attach(marks, rest.rstrip())
    # Marks dropped or added inside the sentence cannot be restored: the boundary check decides.
    return candidate if _marks(candidate) == _marks(sentence) else original


def restore_sentence_edges(sentence: str, candidate: str) -> str:
    """Repair a paraphrase ``candidate`` of ``sentence`` whose edges would move sentence boundaries: see
    :func:`restore_edge_marks` and :func:`restore_final_punctuation`."""

    return restore_final_punctuation(sentence, restore_edge_marks(sentence, candidate))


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


class ParaphraseRequester:
    """Request the paraphrases of single sentences with retries, counting retries and fallbacks.

    ``stopped`` abandons the requests early: they raise :class:`CancelledError`.
    """

    def __init__(self, client: OpenAI, count: int, stopped: Event | None = None):
        self.client, self.count = client, count
        self.stopped = stopped or Event()
        self.lock = Lock()
        self.counts = {'retries': 0, 'fallbacks': 0}
        self.context_lengths: dict[str, int | None] = {}

    def context_length(self, model: str) -> int | None:
        """The server's context length for ``model``, looked up once."""

        with self.lock:
            if model not in self.context_lengths:
                self.context_lengths[model] = model_context_length(self.client, model)
            return self.context_lengths[model]

    def report_counts(self):
        """Report aggregate paraphrasing retries and fallbacks."""

        if self.counts['retries'] or self.counts['fallbacks']:
            click.echo(f'Paraphrasing retries = {self.counts["retries"]}, '
                       f'original sentences retained after failed attempts = {self.counts["fallbacks"]}', err=True)

    def request(self, index: int, body: dict, failure: Exception | None = None) -> list[str]:
        """Generate candidates for one sentence with retries.

        ``failure`` is the error of a failed batch request, which then counts as the first attempt. Rejected and
        transiently failed requests are repeated as they are; after an invalid response, the model is reminded
        of the expected output format.
        """

        first_attempt = 2 if failure is not None else 1
        scale = 1.
        for attempt in range(first_attempt, MAX_PARAPHRASE_ATTEMPTS + 1):
            if self.stopped.is_set():
                raise CancelledError()
            request_body = body

            if failure is not None:
                with self.lock:
                    self.counts['retries'] += 1
                if not isinstance(failure, (ContentRejected, RetryableBatchError, ContextOverflow)):
                    request_body = corrected_body(body, self.count)
            request_body = fit_output_limit(request_body, self.context_length(body['model']), scale)

            try:
                response = self.client.responses.create(**request_body)
            except APIStatusError as exc:
                if is_context_overflow(exc) and 'max_output_tokens' in request_body:
                    scale *= CONTEXT_OVERFLOW_SHRINK
                    failure = ContextOverflow()
                    continue
                if not is_content_rejection(exc):
                    raise ValueError(f'Paraphrasing sentence {index}: {describe_api_error(exc)}') from exc
                failure = ContentRejected()
            except (OpenAIError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Paraphrasing sentence {index}: {exc}') from exc
            else:
                if self.stopped.is_set():
                    raise CancelledError()
                try:
                    return [restore_sentence_edges(body['input'], candidate)
                            for candidate in parse_paraphrases(response.model_dump(), self.count)]
                except (KeyError, TypeError, ValueError) as exc:
                    failure = exc

        with self.lock:
            self.counts['fallbacks'] += 1
        return [body['input']]


@dataclass(eq=False)
class PrefetchedDocument:
    """The paraphrase requests of one upcoming document."""

    key: object
    sentences: list[str]
    futures: list[Future] = field(default_factory=list)
    submitted: int = 0
    claimed: bool = False
    dropped: bool = False


class ParaphrasePrefetcher:
    """Paraphrase the sentences of upcoming documents while earlier ones are still processed.

    A collection is watermarked one document at a time, which alone would never send more requests than a document
    has sentences, and would wait for each document's slowest sentence. This requests the sentences of the next
    documents in order from daemon threads, keeping as many in flight as ``concurrency.limit`` allows and at most
    ``lookahead`` (by default :data:`PREFETCH_LOOKAHEAD` times as many, but at least :data:`PREFETCH_MIN_LOOKAHEAD`)
    requested for documents not yet processed.

    With an ``embedder`` (an :class:`~.provider.EmbeddingCacheWarmer`), each sentence and its paraphrases are also
    embedded into the embedding cache before its result is handed over, so that embedding the document only reads
    the cache.

    ``documents`` yields ``(key, sentences)`` in processing order, computed lazily. Before processing a document,
    call :meth:`begin` with its key; :func:`generate_paraphrases` then takes its paraphrases from here (see
    :meth:`claim`) if it asks for exactly that document's sentences with this model, count and thinking effort.
    """

    def __init__(self, client: OpenAI, documents: Iterable[tuple[object, list[str]]], *, model: str, count: int,
                 thinking_effort: str, concurrency, min_lookahead: int = PREFETCH_MIN_LOOKAHEAD, embedder=None):
        self.model, self.count, self.thinking_effort = model, count, thinking_effort
        self.embedder = embedder
        self.min_lookahead = min_lookahead
        self.concurrency = concurrency
        self.stopped = Event()
        self.requester = ParaphraseRequester(client, count, self.stopped)
        self.documents: Iterator[tuple[object, list[str]]] = iter(documents)
        self.queued: deque[PrefetchedDocument] = deque()
        # Documents fed and not yet finished by the caller (see progress).
        self.tracked: list[PrefetchedDocument] = []
        self.condition = Condition()
        self.in_flight = 0
        # Requests submitted for documents that are not processed yet.
        self.outstanding = 0
        self.exhausted = False
        self.current = None
        # Whether documents queued before the current one are dropped (see begin).
        self.drop_earlier = True
        # The key of the last claimed document, which later claims of it must not wait for.
        self.claimed_key = None
        self.feeder = Thread(target=self.feed, daemon=True, name='paraphrase-prefetch')

    def __enter__(self):
        self.concurrency.start(lambda: self.in_flight)
        self.feeder.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.concurrency.stop()
        if self.embedder is not None:
            self.embedder.close()
        with self.condition:
            self.condition.notify_all()
        self.requester.report_counts()

    def can_submit(self) -> bool:
        return (self.in_flight < self.concurrency.limit
                and self.outstanding < max(self.min_lookahead, PREFETCH_LOOKAHEAD * self.concurrency.limit))

    def feed(self):
        """Submit the requests of all documents in order, as the limits allow."""

        try:
            for key, sentences in self.documents:
                document = PrefetchedDocument(key, sentences, [Future() for _ in sentences])
                with self.condition:
                    if self.stopped.is_set():
                        return
                    self.queued.append(document)
                    self.tracked.append(document)
                    self.condition.notify_all()
                for index, (sentence, future) in enumerate(zip(sentences, document.futures), start=1):
                    with self.condition:
                        while not (self.stopped.is_set() or document.dropped or self.can_submit()):
                            self.condition.wait(PREFETCH_POLL_SECONDS)
                        if self.stopped.is_set():
                            return
                        if document.dropped:
                            break
                        self.in_flight += 1
                        document.submitted += 1
                        if not document.claimed:
                            self.outstanding += 1
                    Thread(target=self.run, args=(index, sentence, future), daemon=True).start()
        except Exception as exc:
            # A document that cannot be segmented here fails when it is processed; stop prefetching.
            click.echo(f'Paraphrase prefetching stopped: {exc}', err=True)
        finally:
            with self.condition:
                self.exhausted = True
                self.condition.notify_all()

    def run(self, index: int, sentence: str, future: Future):
        """Request one sentence's paraphrases into ``future``."""

        try:
            body = paraphrase_body(sentence, self.model, self.count, thinking_effort=self.thinking_effort)
            result = self.requester.request(index, body)
        except BaseException as exc:
            future.set_exception(exc)
            return
        finally:
            # Embedding takes no paraphrase request slot.
            with self.condition:
                self.in_flight -= 1
                self.condition.notify_all()
        if self.embedder is None:
            future.set_result(result)
        else:
            self.embedder.submit([sentence, *result], lambda: future.set_result(result))

    def progress(self) -> float:
        """How many documents' worth of paraphrases are ready, of those fed and not finished: each counts its share
        of completed sentences, at most :data:`PREFETCH_PROGRESS_CAP` until it is finished."""

        with self.condition:
            documents = [document for document in self.tracked if document.futures and not document.dropped]
        return sum(min(PREFETCH_PROGRESS_CAP, sum(future.done() for future in document.futures) / len(document.futures))
                   for document in documents)

    def finished(self, key) -> None:
        """Stop counting the progress of document ``key``, which the caller has finished."""

        with self.condition:
            self.tracked = [document for document in self.tracked if document.key != key]

    def begin(self, key, *, drop_earlier: bool = True) -> None:
        """Mark ``key`` as the document processed next, dropping the prefetches of documents before it unless
        documents are processed out of order (see :meth:`ready_key`), which then must :meth:`discard` each."""

        with self.condition:
            self.current = key
            self.drop_earlier = drop_earlier
            self.drop_before_current()
            self.condition.notify_all()

    def drop_before_current(self) -> None:
        """Drop the prefetches of documents queued before the current one, if :meth:`begin` asked for that. Must
        hold the condition."""

        if self.drop_earlier and any(document.key == self.current for document in self.queued):
            while self.queued[0].key != self.current:
                self.release(self.queued.popleft(), dropped=True)

    def ready_key(self, keys):
        """The first queued document among ``keys`` whose paraphrases are all ready, or ``None``."""

        with self.condition:
            for document in self.queued:
                if document.key in keys and all(future.done() for future in document.futures):
                    return document.key
        return None

    def closest(self, keys) -> tuple[int, int] | None:
        """The ready and total sentences of the queued document among ``keys`` that is closest to having all of its
        paraphrases ready, or ``None``."""

        with self.condition:
            counts = [(sum(future.done() for future in document.futures), len(document.futures))
                      for document in self.queued if document.key in keys and document.futures]
        return max(counts, key=lambda count: count[0] / count[1], default=None)

    def is_queued(self, key) -> bool:
        """Whether document ``key`` is prefetched and not yet claimed."""

        with self.condition:
            return any(document.key == key for document in self.queued)

    def discard(self, key) -> None:
        """Drop the prefetches of document ``key`` if it was processed without claiming them."""

        with self.condition:
            for document in self.queued:
                if document.key == key:
                    self.queued.remove(document)
                    self.release(document, dropped=True)
                    break

    def claim(self, sentences: list[str], model: str, count: int, thinking_effort: str) -> list[Future] | None:
        """The paraphrase futures of the current document, if it has exactly these ``sentences`` and settings and
        they were not claimed before (e.g. by the first of several candidate sets), else ``None``."""

        if (model, count, thinking_effort) != (self.model, self.count, self.thinking_effort) or self.current is None:
            return None
        with self.condition:
            while True:
                if self.claimed_key == self.current:
                    # Claimed by an earlier request for the document, e.g. of its first candidate set.
                    return None
                self.drop_before_current()
                document = next((document for document in self.queued if document.key == self.current), None)
                if document is not None:
                    if document.claimed or document.sentences != sentences:
                        return None
                    self.queued.remove(document)
                    self.release(document, dropped=False)
                    self.claimed_key = self.current
                    return document.futures
                if self.exhausted or self.stopped.is_set():
                    return None
                # The feeder has not segmented the current document yet.
                self.condition.wait(PREFETCH_POLL_SECONDS)

    def release(self, document: PrefetchedDocument, *, dropped: bool) -> None:
        """Stop counting a document's requests as prefetched. Must hold the condition."""

        document.claimed, document.dropped = True, dropped
        self.outstanding -= document.submitted
        self.condition.notify_all()


ACTIVE_PREFETCHER: ParaphrasePrefetcher | None = None


@contextmanager
def prefetching(prefetcher: ParaphrasePrefetcher):
    """Let :func:`generate_paraphrases` take paraphrases from ``prefetcher`` while the block runs."""

    global ACTIVE_PREFETCHER
    with prefetcher:
        ACTIVE_PREFETCHER = prefetcher
        try:
            yield prefetcher
        finally:
            ACTIVE_PREFETCHER = None


def wait_for_results(futures: list[Future], progress_bar: tqdm) -> list[list[str]]:
    """Collect prefetched paraphrases in order, staying responsive to interruptions. The progress bar counts them as
    they finish, which need not be in order."""

    from concurrent.futures import FIRST_COMPLETED, wait

    # The same future may stand for several equal sentences.
    occurrences = Counter(futures)
    pending = set(occurrences)
    while pending:
        done, pending = wait(pending, timeout=PREFETCH_POLL_SECONDS, return_when=FIRST_COMPLETED)
        if done:
            progress_bar.update(sum(occurrences[future] for future in done))
    return [future.result() for future in futures]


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
    if not batch and ACTIVE_PREFETCHER is not None:
        futures = ACTIVE_PREFETCHER.claim(sentences, model, count, thinking_effort)
        if futures is not None:
            with tqdm(total=len(sentences), desc='Paraphrasing', unit='sentence', disable=not progress,
                      position=1 if many_mode else None, leave=False) as progress_bar:
                return wait_for_results(futures, progress_bar)

    stopped = Event()
    requester = ParaphraseRequester(client, count, stopped)

    if not batch:
        def paraphrase(index: int, sentence: str) -> list[str]:
            """Paraphrase one sentence by its zero-based index."""

            return requester.request(index + 1,
                                     paraphrase_body(sentence, model, count, thinking_effort=thinking_effort))

        with tqdm(total=len(sentences), desc='Paraphrasing', unit='sentence', disable=not progress,
                  position=1 if many_mode else None, leave=False) as progress_bar:
            paraphrases = map_in_daemon_threads(paraphrase, sentences, n_jobs, stopped, progress_bar)
        requester.report_counts()
        return paraphrases

    requests = (
        BatchRequest(f'sentence-{index}', paraphrase_body(sentence, model, count, thinking_effort=thinking_effort))
        for index, sentence in enumerate(sentences, start=1)
    )
    paraphrases = run_batches(
        client, '/v1/responses', 'Paraphrasing', requests,
        lambda body, _: parse_paraphrases(body, count),
        recover=lambda request, failure: requester.request(
            int(request.custom_id.removeprefix('sentence-')), request.body, failure,
        ),
    )
    requester.report_counts()
    return [[restore_sentence_edges(sentence, candidate) for candidate in candidates]
            for sentence, candidates in zip(sentences, paraphrases)]
