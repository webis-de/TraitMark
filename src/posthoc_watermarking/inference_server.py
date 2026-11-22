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

import http.client
import json
import signal
import subprocess
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError
from urllib.request import urlopen

import click


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        """Forward an incoming GET request."""

        if self.path.split('?', 1)[0] != '/v1/models':
            self.forward()
            return
        try:
            models = []
            for port in (self.server.embedding_port, self.server.paraphrase_port):
                with urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=10) as response:
                    models.extend(json.load(response)['data'])
            body = json.dumps({'object': 'list', 'data': models}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (OSError, ValueError, KeyError) as exc:
            click.echo(f'Could not list backend models: {exc}', err=True)
            self.send_error(502, 'Backend unavailable')

    def forward(self):
        """Forward a request to the selected backend."""

        path = self.path.split('?', 1)[0]
        if path == '/v1/embeddings':
            port = self.server.embedding_port
        else:
            port = self.server.paraphrase_port

        length = int(self.headers.get('Content-Length', '0'))
        body = self.rfile.read(length) if length else None
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() not in {'host', 'connection', 'transfer-encoding'}}
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=3600)
        headers_sent = False
        try:
            connection.request(self.command, self.path, body=body, headers=headers)
            response = connection.getresponse()
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() not in {'connection', 'transfer-encoding', 'content-length'}:
                    self.send_header(key, value)
            self.send_header('Connection', 'close')
            self.end_headers()
            headers_sent = True
            self.close_connection = True
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError as exc:
            if not headers_sent:
                self.send_error(502, 'Backend unavailable')
            self.close_connection = True
            click.echo(f'Proxy connection failed: {exc}', err=True)
        finally:
            connection.close()

    do_POST = forward
    do_DELETE = forward


class ProxyServer(ThreadingHTTPServer):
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
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def wait_for_servers(servers, timeout):
    """Wait until both inference backends are ready."""

    deadline = time.monotonic() + timeout
    pending = dict(servers)
    while pending:
        for name, (process, port) in list(pending.items()):
            if process.poll() is not None:
                raise click.ClickException(f'{name} server exited with status {process.returncode}.')
            try:
                with urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                    if response.status == 200:
                        del pending[name]
                        click.echo(f'{name} server ready.', err=True)
            except (OSError, URLError):
                pass
        if pending and time.monotonic() >= deadline:
            raise click.ClickException(f'Timed out waiting for {", ".join(pending)} server(s).')
        if pending:
            time.sleep(1)


@click.command(context_settings={'help_option_names': ['-h', '--help']})
@click.option('--embedding-model', required=True, help='Hugging Face embedding model or local path.')
@click.option('--paraphrase-model', required=True, help='Hugging Face generative model or local path.')
@click.option('--host', default='127.0.0.1', show_default=True, help='Address for the shared endpoint.')
@click.option('--port', type=click.IntRange(1, 65535), default=8000, show_default=True)
@click.option('--embedding-port', type=click.IntRange(1, 65535), default=8001, show_default=True)
@click.option('--paraphrase-port', type=click.IntRange(1, 65535), default=8002, show_default=True)
@click.option('--embedding-gpu-memory-utilization', type=click.FloatRange(min=0, max=1, min_open=True),
              default=0.4, show_default=True)
@click.option('--paraphrase-gpu-memory-utilization', type=click.FloatRange(min=0, max=1, min_open=True),
              default=0.4, show_default=True)
@click.option('--embedding-arg', multiple=True,
              help='Additional vLLM argument for the embedding server. Repeat as needed.')
@click.option('--paraphrase-arg', multiple=True,
              help='Additional vLLM argument for the paraphrase server. Repeat as needed.')
@click.option('--startup-timeout', type=click.IntRange(min=1), default=900, show_default=True)
def main(embedding_model, paraphrase_model, host, port, embedding_port, paraphrase_port,
         embedding_gpu_memory_utilization, paraphrase_gpu_memory_utilization,
         embedding_arg, paraphrase_arg, startup_timeout):
    """Serve an embedding model and a paraphrase model through one endpoint."""

    if len({port, embedding_port, paraphrase_port}) != 3:
        raise click.UsageError('The endpoint and backend ports must be distinct.')
    commands = {
        'Embedding': (embedding_model, embedding_port, embedding_gpu_memory_utilization, embedding_arg),
        'Paraphrase': (paraphrase_model, paraphrase_port, paraphrase_gpu_memory_utilization, paraphrase_arg),
    }
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(_signum, _frame):
        """Stop the inference server processes."""

        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        with ExitStack() as stack:
            proxy = ProxyServer((host, port), embedding_port, paraphrase_port)
            stack.callback(proxy.server_close)
            servers = {}
            for name, (model, backend_port, memory, extra) in commands.items():
                cmd = ['vllm', 'serve', model, '--host', '127.0.0.1', '--port', str(backend_port),
                       '--gpu-memory-utilization', str(memory), *extra]
                click.echo(f'Starting {name.lower()} model {model}.', err=True)
                process = subprocess.Popen(cmd)
                stack.callback(stop_process, process)
                servers[name] = (process, backend_port)
                wait_for_servers({name: (process, backend_port)}, startup_timeout)
            click.echo(f'OpenAI-compatible endpoint: http://{host}:{port}/v1', err=True)
            click.echo('Use immediate requests with the watermark CLI.', err=True)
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


if __name__ == '__main__':
    main()
