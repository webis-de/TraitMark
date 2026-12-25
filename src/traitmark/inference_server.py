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

"""Serve an embedding and a paraphrasing model locally behind one OpenAI-compatible endpoint.

vLLM serves one model per process, so ``serve`` starts one backend per model and runs a small HTTP proxy that
routes embedding requests to the embedding backend and everything else to the paraphrasing backend.

The paraphrasing backend may run many requests at once (``--paraphrase-max-num-seqs``), as many as its KV cache
holds, for ``embed-many -j auto`` to fill. If vLLM runs out of memory while starting with that many, it is restarted
with half as many, or as many as it reports it can run.
"""

import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError
from urllib.request import urlopen

from threading import Thread

import click

BACKEND_HOST = '127.0.0.1'
# Generation requests can take long, so give backends ample time to respond.
BACKEND_TIMEOUT_SECONDS = 3600
MODEL_LIST_TIMEOUT_SECONDS = 10
# Metrics are read every few seconds, so an unresponsive backend must not hold them up for long.
METRICS_TIMEOUT_SECONDS = 2
HEALTH_CHECK_TIMEOUT_SECONDS = 2
STOP_TIMEOUT_SECONDS = 10
STREAM_CHUNK_BYTES = 65536
# Every response closes its connection, so each request opens a new one, and jobs with thousands of requests in
# flight reconnect in bursts. Python's default queue of five pending connections then overflows, and clients time out
# connecting. The kernel caps the queue at net.core.somaxconn.
LISTEN_BACKLOG = 4096
# Output by which vLLM reports that it cannot start for lack of memory.
OUT_OF_MEMORY = ('CUDA out of memory', 'OutOfMemoryError', 'No available memory for the cache blocks',
                 'CUBLAS_STATUS_ALLOC_FAILED')
# Hybrid models need a cache block per sequence, and vLLM says how many it has.
SEQUENCE_LIMIT = re.compile(r'lower max_num_seqs to at most (\d+)')
# Seconds that vLLM may take to exit once it reports running out of memory, e.g. after an error in a worker.
OUT_OF_MEMORY_EXIT_SECONDS = 120
# Hop-by-hop headers apply to a single connection and must not be forwarded.
REQUEST_HEADERS_NOT_FORWARDED = {'host', 'connection', 'transfer-encoding'}
RESPONSE_HEADERS_NOT_FORWARDED = {'connection', 'transfer-encoding', 'content-length'}


class ProxyHandler(BaseHTTPRequestHandler):
    """Route API requests to the embedding or paraphrasing backend."""

    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        """Forward an incoming GET request, answering model listings and metrics from both backends."""

        path = self.path.split('?', 1)[0]
        if path not in ('/v1/models', '/metrics'):
            self.forward()
            return
        try:
            if path == '/metrics':
                body, content_type = self.collect_metrics().encode(), 'text/plain; version=0.0.4; charset=utf-8'
            else:
                body, content_type = json.dumps({'object': 'list', 'data': self.list_models()}).encode(), \
                    'application/json'
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (OSError, ValueError, KeyError) as exc:
            click.echo(f'Could not query the backends for {path}: {exc}', err=True)
            self.send_error(502, 'Backend unavailable')

    def collect_metrics(self) -> str:
        """The Prometheus metrics of the backends that answer, one after the other. vLLM labels them with
        ``model_name``. Fails only if no backend answers, so that one unresponsive backend leaves the other's."""

        texts, error = [], None
        for port in (self.server.paraphrase_port, self.server.embedding_port):
            if port is None:
                continue
            try:
                with urlopen(f'http://{BACKEND_HOST}:{port}/metrics', timeout=METRICS_TIMEOUT_SECONDS) as response:
                    texts.append(response.read().decode('utf-8', errors='replace').rstrip('\n') + '\n')
            except OSError as exc:
                error = exc
                click.echo(f'Could not read the metrics of the backend on port {port}: {exc}', err=True)
        if not texts and error is not None:
            raise error
        return ''.join(texts)

    def list_models(self) -> list[dict]:
        """Collect the models served by both backends."""

        models = []
        for port in (self.server.embedding_port, self.server.paraphrase_port):
            if port is None:
                continue
            with urlopen(f'http://{BACKEND_HOST}:{port}/v1/models', timeout=MODEL_LIST_TIMEOUT_SECONDS) as response:
                models.extend(json.load(response)['data'])
        return models

    def backend_port(self) -> int | None:
        """Select the backend for the requested path."""

        path = self.path.split('?', 1)[0]
        if path == '/v1/embeddings':
            return self.server.embedding_port
        return self.server.paraphrase_port

    def forward(self):
        """Forward a request to the selected backend and stream its response back."""

        port = self.backend_port()
        if port is None:
            self.send_error(404, 'Requested model backend is not configured')
            self.close_connection = True
            return
        length = int(self.headers.get('Content-Length', '0'))
        body = self.rfile.read(length) if length else None
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() not in REQUEST_HEADERS_NOT_FORWARDED}
        connection = http.client.HTTPConnection(BACKEND_HOST, port, timeout=BACKEND_TIMEOUT_SECONDS)
        headers_sent = False
        try:
            connection.request(self.command, self.path, body=body, headers=headers)
            response = connection.getresponse()
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() not in RESPONSE_HEADERS_NOT_FORWARDED:
                    self.send_header(key, value)
            # The body is relayed as it arrives (e.g. streamed tokens) without a known length, so its end is
            # signalled by closing the connection.
            self.send_header('Connection', 'close')
            self.end_headers()
            headers_sent = True
            self.close_connection = True
            while chunk := response.read1(STREAM_CHUNK_BYTES):
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError as exc:
            # Once headers are out, an error response can no longer be sent; closing the connection is all we can do.
            if not headers_sent:
                self.send_error(502, 'Backend unavailable')
            self.close_connection = True
            click.echo(f'Proxy connection failed: {exc}', err=True)
        finally:
            connection.close()

    do_POST = forward
    do_DELETE = forward


class ProxyServer(ThreadingHTTPServer):
    """Threaded proxy server that knows the ports of both backends."""

    daemon_threads = True
    request_queue_size = LISTEN_BACKLOG

    def __init__(self, address, embedding_port, paraphrase_port):
        """Initialize the inference proxy handler."""

        self.embedding_port = embedding_port
        self.paraphrase_port = paraphrase_port
        super().__init__(address, ProxyHandler)


def stop_process(process):
    """Stop a subprocess and what is left of its process group (e.g. vLLM's engine processes, which hold GPU
    memory), and wait for it to exit."""

    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if isinstance(process.pid, int):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def startup_failure(text: str) -> int | None:
    """The --max-num-seqs vLLM can start with, if ``text`` reports that it cannot with the current one (else None).

    0 means fewer than now, but not how many.
    """

    match = SEQUENCE_LIMIT.search(text)
    if match:
        return int(match.group(1))
    return 0 if any(marker in text for marker in OUT_OF_MEMORY) else None


class OutputMonitor:
    """Pass on a backend's output and watch it for a failed start for lack of memory (see :func:`startup_failure`).

    Reads until the backend closes its output, so that it never blocks on a full pipe.
    """

    def __init__(self, stream):
        self.stream = stream
        self.failure: int | None = None
        self.failed_at: float | None = None
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        output = sys.stderr.buffer
        tail = ''
        for line in iter(self.stream.readline, b''):
            output.write(line)
            output.flush()
            text = tail + line.decode('utf-8', errors='replace')
            found = startup_failure(text)
            if found is not None and (self.failure is None or found):
                self.failure = found
                self.failed_at = self.failed_at or time.monotonic()
            tail = text[-4096:]


def served_model_args(model: str, extra_args: tuple[str, ...]) -> list[str]:
    """Serve a local model directory under its basename instead of its full path.

    Hugging Face model IDs keep their ID. Returns no arguments if the extra vLLM arguments already set a name.
    """

    if any(arg == '--served-model-name' or arg.startswith('--served-model-name=') for arg in extra_args):
        return []
    if not os.path.isdir(model):
        return []
    return ['--served-model-name', os.path.basename(os.path.normpath(model))]


def wait_for_backend(name: str, process, port: int, timeout: int, monitor: OutputMonitor | None = None) -> None:
    """Wait until a backend is ready. Fails if it exits, if the timeout passes, or if it keeps running for
    :data:`OUT_OF_MEMORY_EXIT_SECONDS` after reporting that it ran out of memory."""

    deadline = time.monotonic() + timeout
    while True:
        if process.poll() is not None:
            raise click.ClickException(f'{name} server exited with status {process.returncode}.')
        try:
            with urlopen(f'http://{BACKEND_HOST}:{port}/health', timeout=HEALTH_CHECK_TIMEOUT_SECONDS) as response:
                if response.status == 200:
                    click.echo(f'{name} server ready.', err=True)
                    return
        except (OSError, URLError):
            pass  # Not accepting connections yet.
        now = time.monotonic()
        failed_at = monitor.failed_at if monitor is not None else None
        if failed_at is not None and now - failed_at > OUT_OF_MEMORY_EXIT_SECONDS:
            raise click.ClickException(f'{name} server ran out of memory and did not exit.')
        if now >= deadline:
            raise click.ClickException(f'Timed out waiting for {name} server.')
        time.sleep(1)


def start_backend(name: str, build, env: dict, port: int, timeout: int, max_num_seqs: int | None, stack: ExitStack):
    """Start a backend with the command ``build(max_num_seqs)`` and wait until it is ready.

    With a ``max_num_seqs``, a backend that runs out of memory while starting is restarted with half as many
    sequences, or as many as it reports it can run. Returns the process.
    """

    while True:
        command = build(max_num_seqs)
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        stack.callback(stop_process, process)
        # The output is always read, or vLLM blocks once the pipe is full.
        monitor = OutputMonitor(process.stdout)
        try:
            wait_for_backend(name, process, port, timeout, monitor if max_num_seqs is not None else None)
            return process
        except click.ClickException:
            stop_process(process)
            if max_num_seqs is None:
                raise
            monitor.thread.join(timeout=STOP_TIMEOUT_SECONDS)
            if monitor.failure is None:
                raise
            limit = monitor.failure
            lower = limit if 0 < limit < max_num_seqs else max_num_seqs // 2
            if lower < 1:
                raise click.ClickException(f'The {name.lower()} server runs out of memory while starting even with '
                                           '--max-num-seqs 1. Lower its maximum model length or raise its GPU memory '
                                           'utilization, or use more GPUs.') from None
            click.echo(f'The {name.lower()} server ran out of memory while starting with --max-num-seqs '
                       f'{max_num_seqs}. Restarting it with {lower}.', err=True)
            max_num_seqs = lower


def serve(*, embedding_model: str | None, paraphrase_model: str | None, host: str, port: int, embedding_port: int,
          paraphrase_port: int, embedding_gpu_memory_utilization: float, paraphrase_gpu_memory_utilization: float,
          embedding_arg: tuple[str, ...], paraphrase_arg: tuple[str, ...], startup_timeout: int,
          vllm_arg: tuple[str, ...] = (), tensor_parallel_size: int = 1,
          embedding_device: str | None = None, paraphrase_device: str | None = None,
          paraphrase_max_num_seqs: int = 512, paraphrase_max_model_len: int = 16384) -> None:
    """Start one vLLM server per model and expose both through a single proxy endpoint.

    Runs until interrupted or until a backend exits, and stops both backends on exit.
    """

    commands = {
        'Embedding': (embedding_model, embedding_port, embedding_gpu_memory_utilization, embedding_arg),
        'Paraphrase': (paraphrase_model, paraphrase_port, paraphrase_gpu_memory_utilization, paraphrase_arg),
    }
    commands = {name: config for name, config in commands.items() if config[0]}
    if not commands:
        raise click.UsageError('Specify at least one model.')
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(_signum, _frame):
        """Stop the inference server processes."""

        # Handle SIGTERM like Ctrl+C, so that the exit stack below stops the backends.
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        with ExitStack() as stack:
            proxy = ProxyServer((host, port), embedding_port if embedding_model else None,
                                paraphrase_port if paraphrase_model else None)
            stack.callback(proxy.server_close)
            servers = {}
            for name, (model, backend_port, memory, extra) in commands.items():
                device = embedding_device if name == 'Embedding' else paraphrase_device
                env = os.environ.copy()
                if device is not None:
                    env['CUDA_VISIBLE_DEVICES'] = '' if device.lower() == 'cpu' else device

                def build(max_num_seqs, name=name, model=model, backend_port=backend_port, memory=memory,
                          extra=extra, device=device):
                    return ['vllm', 'serve', model, '--host', BACKEND_HOST, '--port', str(backend_port),
                            '--gpu-memory-utilization', str(memory),
                            '--tensor-parallel-size', str(tensor_parallel_size),
                            *(['--device', 'cpu'] if device and device.lower() == 'cpu' else []),
                            *(['--hf-overrides', '{"is_matryoshka":true}'] if name == 'Embedding' else []),
                            *served_model_args(model, (*vllm_arg, *extra)),
                            *(['--max-num-seqs', str(max_num_seqs), '--max-model-len',
                               str(paraphrase_max_model_len)] if name == 'Paraphrase' else []), *vllm_arg, *extra]

                click.echo(f'Starting {name.lower()} model {model}.', err=True)
                # Start backends one at a time, so that each sizes its GPU memory share after the previous one
                # has claimed its own.
                process = start_backend(name, build, env, backend_port, startup_timeout,
                                        paraphrase_max_num_seqs if name == 'Paraphrase' else None, stack)
                servers[name] = (process, backend_port)
            click.echo(f'OpenAI-compatible endpoint: http://{host}:{port}/v1', err=True)
            click.echo('Use immediate requests with the watermark CLI.', err=True)
            # Handle requests with a short timeout, so that a backend that exits is noticed promptly.
            while all(process.poll() is None for process, _ in servers.values()):
                proxy.timeout = 1
                proxy.handle_request()
            failed = next(name for name, (process, _) in servers.items() if process.poll() is not None)
            raise click.ClickException(f'{failed} server exited unexpectedly.')
    except FileNotFoundError as exc:
        raise click.ClickException('vLLM executable not found. Install vLLM in the active environment.') from exc
    except KeyboardInterrupt:
        click.echo('Stopping inference servers.', err=True)
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)

