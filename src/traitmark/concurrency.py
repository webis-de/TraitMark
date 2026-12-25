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

"""How many paraphrase requests to keep in flight: a fixed number, or as many as a vLLM server runs well (``-j auto``).

A vLLM server starts every request whose prompt fits into its KV cache, up to its ``--max-num-seqs``. Each running
request's cache then grows with its answer. Once the cache is full, vLLM preempts requests and later computes them
again from the start, which wastes the work. :class:`VLLMConcurrency` therefore reads the server's Prometheus
metrics and sends more requests while the cache has room and none waits, and fewer once vLLM preempts requests or
they queue up.
"""

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from concurrent.futures import Future
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import click

AUTO = 'auto'
# Concurrent requests where -j auto cannot tune them: with other providers, without vLLM metrics, and for
# embedding requests.
DEFAULT_CONCURRENCY = 10
METRICS_TIMEOUT_SECONDS = 10
MODEL_LABEL = re.compile(r'model_name="((?:[^"\\]|\\.)*)"')
# Hosted APIs without vLLM metrics, which are never probed for them.
HOSTED_API_HOSTS = {'api.openai.com'}


class JobsType(click.ParamType):
    """A positive number of jobs, or ``auto``."""

    name = 'INTEGER|auto'

    def convert(self, value, param, ctx):
        if isinstance(value, int) or value == AUTO:
            return value
        try:
            number = int(value)
        except (TypeError, ValueError):
            self.fail(f'{value!r} is neither a positive integer nor {AUTO!r}.', param, ctx)
        if number < 1:
            self.fail(f'{number} is not a positive integer.', param, ctx)
        return number


def job_count(n_jobs: int | str) -> int:
    """The fixed number of jobs for ``n_jobs``, with ``auto`` meaning :data:`DEFAULT_CONCURRENCY`."""

    return DEFAULT_CONCURRENCY if n_jobs == AUTO else n_jobs


class FixedConcurrency:
    """Keep the same number of requests in flight."""

    adaptive = False

    def __init__(self, limit: int):
        self.limit = limit

    def start(self, in_flight: Callable[[], int]) -> None:
        pass

    def stop(self) -> None:
        pass


@dataclass(frozen=True)
class ServerLoad:
    """A vLLM server's state, from its metrics."""

    running: float
    waiting: float
    kv_cache_usage: float
    preemptions: float


def model_lines(text: str, model: str | None) -> list[str]:
    """The vLLM metric lines of ``model``, which an endpoint serving several models (such as ``traitmark serve``)
    labels with ``model_name``, the name requests use. Metrics of other models, e.g. of the paraphrase model where
    an older ``traitmark serve`` exposes only those, never stand in for ``model``'s."""

    lines = [line for line in text.splitlines() if line.startswith('vllm:')]
    if model is None:
        return lines
    return [line for line in lines if (match := MODEL_LABEL.search(line)) and match.group(1) == model]


def parse_metrics(text: str, model: str | None = None) -> ServerLoad | None:
    """Read the load of ``model`` (by default of any) from vLLM's Prometheus metrics, summed over engines (the
    cache usage of the fullest), or ``None`` if they are not vLLM's or name other models only."""

    values: dict[str, list[float]] = {}
    for line in model_lines(text, model):
        name = line.split('{', 1)[0].split(' ', 1)[0]
        rest = line.rsplit('}', 1)[1] if '{' in line else line[len(name):]
        try:
            values.setdefault(name, []).append(float(rest.split()[0]))
        except (ValueError, IndexError):
            continue
    if 'vllm:num_requests_running' not in values:
        return None
    usage = values.get('vllm:kv_cache_usage_perc') or values.get('vllm:gpu_cache_usage_perc') or [0.]
    return ServerLoad(sum(values['vllm:num_requests_running']), sum(values.get('vllm:num_requests_waiting', [0.])),
                      max(usage), sum(values.get('vllm:num_preemptions_total', [0.])))


def metrics_url(endpoint: str) -> str:
    """The metrics of the vLLM server of an OpenAI-compatible endpoint, e.g. ``http://host:8000/v1``."""

    parts = urlsplit(endpoint)
    return f'{parts.scheme}://{parts.netloc}/metrics'


class VLLMConcurrency:
    """Keep as many requests in flight as a vLLM server runs without preempting or queueing them.

    Starting at ``initial``, the limit grows by a quarter every ``interval`` seconds while all requests in flight
    run, the KV cache is less than ``target_usage`` full and no request was preempted. Preemptions cut it to 80% of
    the requests that ran, and requests that keep waiting (the server runs as many as its --max-num-seqs or cache
    allow) set a ceiling just above those that run, for ``ceiling_checks`` checks. Each cut is followed by
    ``cooldown`` checks without growth, as running requests fill the cache only gradually. Without vLLM metrics, the
    limit stays at ``fallback``.
    """

    adaptive = True

    def __init__(self, url: str, *, model: str | None = None, label: str = 'paraphrase', initial: int = 8,
                 maximum: int = 1024, interval: float = 5., target_usage: float = .8, cooldown: int = 4,
                 ceiling_checks: int = 20, fallback: int = DEFAULT_CONCURRENCY):
        self.url, self.model, self.label = url, model, label
        self.limit, self.maximum, self.interval = initial, maximum, interval
        self.target_usage, self.cooldown_checks, self.ceiling_checks = target_usage, cooldown, ceiling_checks
        self.fallback = fallback
        self.preemptions = None
        self.cooldown = 0
        self.waited = False
        self.ceiling, self.ceiling_left = None, 0
        self.stopped = Event()

    def read(self) -> ServerLoad | None:
        # vLLM serves its metrics without authentication, so no API key is ever sent with this request.
        try:
            with urlopen(Request(self.url), timeout=METRICS_TIMEOUT_SECONDS) as response:
                return parse_metrics(response.read().decode('utf-8', errors='replace'), self.model)
        except (OSError, ValueError):
            return None

    def update(self, load: ServerLoad, in_flight: int) -> None:
        """Adjust the limit to the server's load."""

        preempted = load.preemptions - self.preemptions if self.preemptions is not None else 0
        self.preemptions = load.preemptions
        waiting, self.waited = self.waited and load.waiting > 0, load.waiting > 0
        if self.ceiling_left:
            self.ceiling_left -= 1
        elif self.ceiling is not None:
            self.ceiling = None
        if preempted > 0:
            self.limit = max(1, math.floor(min(self.limit, max(load.running, 1)) * .8))
            self.cooldown = self.cooldown_checks
        elif waiting:
            self.ceiling = max(1, round(load.running) + max(1, round(load.running) // 16))
            self.ceiling_left = self.ceiling_checks
            self.limit = min(self.limit, self.ceiling)
            self.cooldown = self.cooldown_checks // 2
        elif self.cooldown:
            self.cooldown -= 1
        elif load.waiting == 0 and load.kv_cache_usage < self.target_usage and in_flight >= self.limit:
            grown = max(self.limit + 2, math.ceil(self.limit * 1.25))
            self.limit = min(grown, self.maximum, self.ceiling or self.maximum)

    def start(self, in_flight: Callable[[], int]) -> None:
        """Tune the limit from a daemon thread until :meth:`stop`. ``in_flight()`` counts the requests in flight."""

        load = self.read()
        if load is None:
            model = f' for {self.model}' if self.model else ''
            click.echo(f'No vLLM metrics{model} at {self.url}: sending {self.fallback} {self.label} requests at a '
                       'time. Pass -j to choose another number.', err=True)
            self.limit, self.adaptive = self.fallback, False
            return
        self.preemptions = load.preemptions

        def tune():
            while not self.stopped.wait(self.interval):
                load = self.read()
                if load is not None:
                    self.update(load, in_flight())

        Thread(target=tune, daemon=True, name=f'vllm-concurrency-{self.label}').start()

    def stop(self) -> None:
        self.stopped.set()


def concurrency_for(n_jobs: int | str, endpoint: str | None, model: str | None = None, *, label: str = 'paraphrase',
                    **tuning) -> FixedConcurrency | VLLMConcurrency:
    """Concurrency of ``model``'s requests for ``-j``: a number, or with ``auto`` a :class:`VLLMConcurrency` for a
    custom endpoint such as a local inference server, else :data:`DEFAULT_CONCURRENCY`. ``tuning`` goes to
    :class:`VLLMConcurrency`.

    The OpenAI API (the default endpoint) is never probed for metrics. Other endpoints without vLLM metrics fall
    back to :data:`DEFAULT_CONCURRENCY` after one unauthenticated request.
    """

    if n_jobs != AUTO:
        return FixedConcurrency(n_jobs)
    endpoint = endpoint or os.environ.get('OPENAI_BASE_URL')
    if not endpoint or (urlsplit(endpoint).hostname or '').lower() in HOSTED_API_HOSTS:
        return FixedConcurrency(DEFAULT_CONCURRENCY)
    return VLLMConcurrency(metrics_url(endpoint), model=model, label=label, **tuning)


class DaemonExecutor:
    """A minimal thread pool executor whose workers are daemon threads.

    :class:`~concurrent.futures.ThreadPoolExecutor` joins its workers when the interpreter exits, even after
    ``shutdown(wait=False)``, so a failed run would only exit once every request in flight had finished (or timed
    out after all retries). Daemon workers are abandoned at exit instead. Workers start as needed, up to
    ``max_workers``; :meth:`shutdown` cancels the queued work and lets the workers end after their current call.
    """

    def __init__(self, max_workers: int):
        self.max_workers = max_workers
        self.jobs = SimpleQueue()
        self.stopped = Event()
        self.lock = Lock()
        self.workers = 0
        self.idle = 0

    def submit(self, function, /, *args, **kwargs) -> Future:
        """Schedule ``function(*args, **kwargs)`` and return its future."""

        if self.stopped.is_set():
            raise RuntimeError('Cannot schedule new work after shutdown.')
        future = Future()
        self.jobs.put((future, function, args, kwargs))
        with self.lock:
            if self.idle:
                self.idle -= 1
            elif self.workers < self.max_workers:
                self.workers += 1
                Thread(target=self.work, daemon=True, name='daemon-executor').start()
        return future

    def work(self):
        """Run queued jobs until shut down."""

        while not self.stopped.is_set():
            try:
                future, function, args, kwargs = self.jobs.get(timeout=.1)
            except Empty:
                continue
            if self.stopped.is_set() or not future.set_running_or_notify_cancel():
                future.cancel()
                continue
            try:
                result = function(*args, **kwargs)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)
            with self.lock:
                self.idle += 1

    def shutdown(self, wait: bool = False, *, cancel_futures: bool = True):
        """Stop the workers after their current call and cancel queued work; never waits."""

        self.stopped.set()
        if cancel_futures:
            while True:
                try:
                    self.jobs.get_nowait()[0].cancel()
                except Empty:
                    break
