import io
import json
import os
import tempfile
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from click.testing import CliRunner

from traitmark.cli import main
from traitmark import inference_server
from traitmark.inference_server import ProxyHandler, served_model_args, start_backend, startup_failure


class InferenceServerTests(unittest.TestCase):
    def test_lists_both_backend_models(self):
        """Check that lists both backend models."""

        handler = ProxyHandler.__new__(ProxyHandler)
        handler.server = SimpleNamespace(embedding_port=8001, paraphrase_port=8002)
        handler.path, handler.wfile = '/v1/models', io.BytesIO()
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        with patch('traitmark.inference_server.urlopen',
                   side_effect=[io.BytesIO(b'{"data":[{"id":"embed"}]}'),
                                io.BytesIO(b'{"data":[{"id":"generate"}]}')]):
            handler.do_GET()
        self.assertEqual(json.loads(handler.wfile.getvalue()),
                         {'object': 'list', 'data': [{'id': 'embed'}, {'id': 'generate'}]})

    def test_metrics_of_both_backends(self):
        handler = ProxyHandler.__new__(ProxyHandler)
        handler.server = SimpleNamespace(embedding_port=8001, paraphrase_port=8002)
        handler.path, handler.wfile = '/metrics', io.BytesIO()
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        with patch('traitmark.inference_server.urlopen',
                   side_effect=[io.BytesIO(b'vllm:a{model_name="p"} 1.0\n'),
                                io.BytesIO(b'vllm:a{model_name="e"} 2.0')]) as request:
            handler.do_GET()
        self.assertEqual(handler.wfile.getvalue(), b'vllm:a{model_name="p"} 1.0\nvllm:a{model_name="e"} 2.0\n')
        self.assertEqual([call.args[0] for call in request.call_args_list],
                         ['http://127.0.0.1:8002/metrics', 'http://127.0.0.1:8001/metrics'])

    def test_metrics_survive_an_unresponsive_backend(self):
        handler = ProxyHandler.__new__(ProxyHandler)
        handler.server = SimpleNamespace(embedding_port=8001, paraphrase_port=8002)
        with patch('traitmark.inference_server.urlopen',
                   side_effect=[io.BytesIO(b'vllm:a{model_name="p"} 1.0\n'), TimeoutError('timed out')]):
            self.assertEqual(handler.collect_metrics(), 'vllm:a{model_name="p"} 1.0\n')
        with patch('traitmark.inference_server.urlopen', side_effect=TimeoutError('timed out')), \
             self.assertRaises(TimeoutError):
            handler.collect_metrics()

    def test_backend_output_is_always_read(self):
        """Also a backend without restarts has its output read, or vLLM blocks on a full pipe."""

        process = Mock(stdout=io.BytesIO(b'log line\n' * 10000), pid=None)
        with patch('traitmark.inference_server.subprocess.Popen', return_value=process), \
             patch('traitmark.inference_server.wait_for_backend'), ExitStack() as stack:
            start_backend('Embedding', lambda seqs: ['vllm'], {}, 8001, 5, None, stack)
            deadline = time.monotonic() + 5
            size = len(process.stdout.getvalue())
            while process.stdout.tell() < size and time.monotonic() < deadline:
                time.sleep(.01)
        self.assertEqual(process.stdout.tell(), len(process.stdout.getvalue()))

    def test_proxy_queues_bursts_of_connections(self):
        """Check that a burst of new connections waits for the proxy instead of timing out."""

        import socket
        server = inference_server.ProxyServer(('127.0.0.1', 0), None, None)
        clients = []
        try:
            # The server accepts nothing here, so connections beyond its queue would not be established.
            for _ in range(64):
                clients.append(socket.create_connection(server.server_address, timeout=1))
        finally:
            for client in clients:
                client.close()
            server.server_close()
        self.assertEqual(len(clients), 64)

    def test_proxy_routes_embeddings_and_responses(self):
        """Check that proxy routes embeddings and responses."""

        for path, port in (('/v1/embeddings', 8001), ('/v1/responses', 8002)):
            with self.subTest(path=path):
                handler = ProxyHandler.__new__(ProxyHandler)
                handler.server = SimpleNamespace(embedding_port=8001, paraphrase_port=8002)
                handler.path, handler.command = path, 'POST'
                handler.headers = {'Content-Length': '2', 'Content-Type': 'application/json'}
                handler.rfile, handler.wfile = io.BytesIO(b'{}'), io.BytesIO()
                handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
                response = Mock(status=200, reason='OK')
                response.getheaders.return_value = [('Content-Type', 'application/json')]
                response.read1.side_effect = [b'{"ok":true}', b'']
                connection = Mock()
                connection.getresponse.return_value = response
                with patch('traitmark.inference_server.http.client.HTTPConnection', return_value=connection) as factory:
                    handler.forward()
                factory.assert_called_once_with('127.0.0.1', port, timeout=3600)
                connection.request.assert_called_once_with('POST', path, body=b'{}', headers=handler.headers)
                self.assertEqual(handler.wfile.getvalue(), b'{"ok":true}')
                connection.close.assert_called_once()

    def test_backend_startup_failure_stops_started_process(self):
        """Check that backend startup failure stops started process."""

        process = Mock()
        process.poll.return_value = None
        with patch('traitmark.inference_server.ProxyServer'), \
             patch('traitmark.inference_server.subprocess.Popen', side_effect=[process, FileNotFoundError]), \
             patch('traitmark.inference_server.wait_for_backend'):
            result = CliRunner().invoke(main, ['serve', '--paraphrase-model', 'generate', '--embedding-model', 'embed'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('vLLM executable not found', result.output)
        process.terminate.assert_called_once()
        process.wait.assert_called_once()

    def test_serve_arguments_are_forwarded(self):
        with patch('traitmark.inference_server.serve') as serve:
            result = CliRunner().invoke(main, ['serve', '--paraphrase-model', 'generate', '--embedding-model', 'embed', '-p', '2',
                                              '--vllm-arg=--max-model-len', '-a', '4096'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(serve.call_args.kwargs['paraphrase_model'], 'generate')
        self.assertEqual(serve.call_args.kwargs['embedding_model'], 'embed')
        self.assertEqual(serve.call_args.kwargs['tensor_parallel_size'], 2)
        self.assertEqual(serve.call_args.kwargs['vllm_arg'], ('--max-model-len', '4096'))

    def test_one_model_or_missing_model(self):
        runner = CliRunner()
        self.assertNotEqual(runner.invoke(main, ['serve']).exit_code, 0)
        for option in ('--embedding-model', '--paraphrase-model'):
            with self.subTest(option=option), patch('traitmark.inference_server.serve') as serve:
                result = runner.invoke(main, ['serve', option, 'model'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(serve.call_args.kwargs[option[2:].replace('-', '_')], 'model')

    def test_missing_backend_and_model_list(self):
        handler = ProxyHandler.__new__(ProxyHandler)
        handler.server = SimpleNamespace(embedding_port=8001, paraphrase_port=None)
        handler.path, handler.command = '/v1/responses', 'POST'
        handler.send_error = Mock()
        handler.forward()
        handler.send_error.assert_called_once_with(404, 'Requested model backend is not configured')
        with patch('traitmark.inference_server.urlopen',
                   return_value=io.BytesIO(b'{"data":[{"id":"embed"}]}')) as request:
            self.assertEqual(handler.list_models(), [{'id': 'embed'}])
            self.assertEqual(request.call_count, 1)

    def test_single_model_starts_only_its_backend(self):
        for option, name, ports in (('--embedding-model', 'Embedding', (8001, None)),
                                    ('--paraphrase-model', 'Paraphrase', (None, 8002))):
            process = Mock()
            process.poll.side_effect = [1, 1, 1]
            with self.subTest(option=option), \
                 patch('traitmark.inference_server.ProxyServer') as proxy, \
                 patch('traitmark.inference_server.subprocess.Popen', return_value=process) as popen, \
                 patch('traitmark.inference_server.wait_for_backend'):
                result = CliRunner().invoke(main, ['serve', option, 'model'])
                self.assertIn(f'{name} server exited unexpectedly', result.output)
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(proxy.call_args.args[1:], ports)

    def test_local_model_directory_is_served_under_basename(self):
        """Check that local model directories are served under their basename and model IDs unchanged."""

        with tempfile.TemporaryDirectory() as root:
            model = os.path.join(root, 'qwen-3.8-27b')
            os.mkdir(model)
            for path in (model, model + '/'):
                with self.subTest(path=path):
                    self.assertEqual(served_model_args(path, ()), ['--served-model-name', 'qwen-3.8-27b'])
            self.assertEqual(served_model_args(model, ('--served-model-name', 'custom')), [])
            self.assertEqual(served_model_args(model, ('--served-model-name=custom',)), [])
        self.assertEqual(served_model_args('Qwen/Qwen3-8B', ()), [])

    def test_startup_failure_markers(self):
        self.assertEqual(startup_failure('torch.OutOfMemoryError: CUDA out of memory.'), 0)
        self.assertEqual(startup_failure('ValueError: ... lower max_num_seqs to at most 96 ...'), 96)
        self.assertIsNone(startup_failure('INFO: Application startup complete.'))

    def backend(self, output: bytes, ready: bool):
        process = Mock(stdout=io.BytesIO(output), pid=None)
        process.poll.return_value = None if ready else 1
        process.returncode = None if ready else 1
        return process

    def test_out_of_memory_halves_max_num_seqs(self):
        """A backend that runs out of memory while starting is restarted with fewer sequences until it starts."""

        processes = [self.backend(b'torch.OutOfMemoryError: CUDA out of memory\n', ready=False),
                     self.backend(b'lower max_num_seqs to at most 100\n', ready=False),
                     self.backend(b'Application startup complete\n', ready=True)]
        commands = []

        def wait(name, process, port, timeout, monitor):
            monitor.thread.join()
            if process.poll() is not None:
                raise inference_server.click.ClickException('exited')

        with patch('traitmark.inference_server.subprocess.Popen', side_effect=processes), \
             patch('traitmark.inference_server.wait_for_backend', side_effect=wait), ExitStack() as stack:
            process = start_backend('Paraphrase', lambda seqs: commands.append(seqs) or ['vllm'], {}, 8002, 5, 512,
                                    stack)
        self.assertIs(process, processes[2])
        self.assertEqual(commands, [512, 256, 100])

    def test_other_startup_failures_are_not_retried(self):
        with patch('traitmark.inference_server.subprocess.Popen',
                   return_value=self.backend(b'model not found\n', ready=False)) as popen, \
             patch('traitmark.inference_server.wait_for_backend',
                   side_effect=inference_server.click.ClickException('exited')), ExitStack() as stack, \
             self.assertRaisesRegex(inference_server.click.ClickException, 'exited'):
            start_backend('Paraphrase', lambda seqs: ['vllm'], {}, 8002, 5, 512, stack)
        self.assertEqual(popen.call_count, 1)

    def test_gives_up_below_one_sequence(self):
        with patch('traitmark.inference_server.subprocess.Popen',
                   side_effect=lambda *a, **k: self.backend(b'CUDA out of memory\n', ready=False)), \
             patch('traitmark.inference_server.wait_for_backend',
                   side_effect=lambda *a: (a[4].thread.join(), (_ for _ in ()).throw(
                       inference_server.click.ClickException('exited')))), ExitStack() as stack, \
             self.assertRaisesRegex(inference_server.click.ClickException, 'even with --max-num-seqs 1'):
            start_backend('Paraphrase', lambda seqs: ['vllm'], {}, 8002, 5, 4, stack)


if __name__ == '__main__':
    unittest.main()
