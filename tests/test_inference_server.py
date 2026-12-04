import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from click.testing import CliRunner

from posthoc_watermarking.cli import main
from posthoc_watermarking.inference_server import ProxyHandler


class InferenceServerTests(unittest.TestCase):
    def test_lists_both_backend_models(self):
        """Check that lists both backend models."""

        handler = ProxyHandler.__new__(ProxyHandler)
        handler.server = SimpleNamespace(embedding_port=8001, paraphrase_port=8002)
        handler.path, handler.wfile = '/v1/models', io.BytesIO()
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        with patch('posthoc_watermarking.inference_server.urlopen',
                   side_effect=[io.BytesIO(b'{"data":[{"id":"embed"}]}'),
                                io.BytesIO(b'{"data":[{"id":"generate"}]}')]):
            handler.do_GET()
        self.assertEqual(json.loads(handler.wfile.getvalue()),
                         {'object': 'list', 'data': [{'id': 'embed'}, {'id': 'generate'}]})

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
                with patch('posthoc_watermarking.inference_server.http.client.HTTPConnection', return_value=connection) as factory:
                    handler.forward()
                factory.assert_called_once_with('127.0.0.1', port, timeout=3600)
                connection.request.assert_called_once_with('POST', path, body=b'{}', headers=handler.headers)
                self.assertEqual(handler.wfile.getvalue(), b'{"ok":true}')
                connection.close.assert_called_once()

    def test_backend_startup_failure_stops_started_process(self):
        """Check that backend startup failure stops started process."""

        process = Mock()
        process.poll.return_value = None
        with patch('posthoc_watermarking.inference_server.ProxyServer'), \
             patch('posthoc_watermarking.inference_server.subprocess.Popen', side_effect=[process, FileNotFoundError]), \
             patch('posthoc_watermarking.inference_server.wait_for_servers'):
            result = CliRunner().invoke(main, ['serve', 'generate', 'embed'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('vLLM executable not found', result.output)
        process.terminate.assert_called_once()
        process.wait.assert_called_once()

    def test_serve_arguments_are_forwarded(self):
        with patch('posthoc_watermarking.inference_server.serve') as serve:
            result = CliRunner().invoke(main, ['serve', 'generate', 'embed', '-p', '2',
                                              '--vllm-arg=--max-model-len', '-a', '4096'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(serve.call_args.kwargs['paraphrase_model'], 'generate')
        self.assertEqual(serve.call_args.kwargs['embedding_model'], 'embed')
        self.assertEqual(serve.call_args.kwargs['tensor_parallel_size'], 2)
        self.assertEqual(serve.call_args.kwargs['vllm_arg'], ('--max-model-len', '4096'))


if __name__ == '__main__':
    unittest.main()
