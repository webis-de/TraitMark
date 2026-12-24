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
"""

import http.client
import json
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError
from urllib.request import urlopen

import click

BACKEND_HOST = '127.0.0.1'
# Generation requests can take long, so give backends ample time to respond.
BACKEND_TIMEOUT_SECONDS = 3600
MODEL_LIST_TIMEOUT_SECONDS = 10
HEALTH_CHECK_TIMEOUT_SECONDS = 2
STOP_TIMEOUT_SECONDS = 10
STREAM_CHUNK_BYTES = 65536
# Hop-by-hop headers apply to a single connection and must not be forwarded.
REQUEST_HEADERS_NOT_FORWARDED = {'host', 'connection', 'transfer-encoding'}
RESPONSE_HEADERS_NOT_FORWARDED = {'connection', 'transfer-encoding', 'content-length'}


class ProxyHandler(BaseHTTPRequestHandler):
    """Route API requests to the embedding or paraphrasing backend."""

    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        """Forward an incoming GET request, answering model listings from both backends."""

        if self.path.split('?', 1)[0] != '/v1/models':
            self.forward()
            return
        try:
            body = json.dumps({'object': 'list', 'data': self.list_models()}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (OSError, ValueError, KeyError) as exc:
            click.echo(f'Could not list backend models: {exc}', err=True)
            self.send_error(502, 'Backend unavailable')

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

    def __init__(self, address, embedding_port, paraphrase_port):
        """Initialize the inference proxy handler."""

        self.embedding_port = embedding_port
        self.paraphrase_port = paraphrase_port
        super().__init__(address, ProxyHandler)


def stop_process(process):
    """Stop a subprocess and wait for it to exit."""

    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def wait_for_servers(servers, timeout):
    """Wait until the given inference backends are ready.

    ``servers`` maps backend names to ``(process, port)``. Fails if a backend exits or the timeout passes.
    """

    deadline = time.monotonic() + timeout
    pending = dict(servers)
    while pending:
        for name, (process, port) in list(pending.items()):
            if process.poll() is not None:
                raise click.ClickException(f'{name} server exited with status {process.returncode}.')
            try:
                with urlopen(f'http://{BACKEND_HOST}:{port}/health', timeout=HEALTH_CHECK_TIMEOUT_SECONDS) as response:
                    if response.status == 200:
                        del pending[name]
                        click.echo(f'{name} server ready.', err=True)
            except (OSError, URLError):
                pass  # Not accepting connections yet.
        if pending and time.monotonic() >= deadline:
            raise click.ClickException(f'Timed out waiting for {", ".join(pending)} server(s).')
        if pending:
            time.sleep(1)


def served_model_args(model: str, extra_args: tuple[str, ...]) -> list[str]:
    """Serve a local model directory under its basename instead of its full path.

    Hugging Face model IDs keep their ID. Returns no arguments if the extra vLLM arguments already set a name.
    """

    if any(arg == '--served-model-name' or arg.startswith('--served-model-name=') for arg in extra_args):
        return []
    if not os.path.isdir(model):
        return []
    return ['--served-model-name', os.path.basename(os.path.normpath(model))]


def serve(*, embedding_model: str | None, paraphrase_model: str | None, host: str, port: int, embedding_port: int,
          paraphrase_port: int, embedding_gpu_memory_utilization: float, paraphrase_gpu_memory_utilization: float,
          embedding_arg: tuple[str, ...], paraphrase_arg: tuple[str, ...], startup_timeout: int,
          vllm_arg: tuple[str, ...] = (), tensor_parallel_size: int = 1,
          embedding_device: str | None = None, paraphrase_device: str | None = None,
          paraphrase_max_num_seqs: int = 32, paraphrase_max_model_len: int = 16384) -> None:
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
                cmd = ['vllm', 'serve', model, '--host', BACKEND_HOST, '--port', str(backend_port),
                       '--gpu-memory-utilization', str(memory), '--tensor-parallel-size', str(tensor_parallel_size),
                       *(['--device', 'cpu'] if device and device.lower() == 'cpu' else []),
                       *(['--hf-overrides', '{"is_matryoshka":true}'] if name == 'Embedding' else []),
                       *served_model_args(model, (*vllm_arg, *extra)),
                       *(['--max-num-seqs', str(paraphrase_max_num_seqs), '--max-model-len',
                          str(paraphrase_max_model_len)] if name == 'Paraphrase' else []), *vllm_arg, *extra]
                click.echo(f'Starting {name.lower()} model {model}.', err=True)
                process = subprocess.Popen(cmd, env=env)
                stack.callback(stop_process, process)
                servers[name] = (process, backend_port)
                # Start backends one at a time, so that each sizes its GPU memory share after the previous one
                # has claimed its own.
                wait_for_servers({name: (process, backend_port)}, startup_timeout)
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

