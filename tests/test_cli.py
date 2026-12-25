import json
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import click
from click.testing import CliRunner
from openai import BadRequestError, DefaultHttpxClient, OpenAI, OpenAIError

try:
    import httpx2 as httpx
except ImportError:
    import httpx

from traitmark import watermarking
from traitmark import cli as c
from traitmark import provider
from traitmark import rewrites


class CliTests(unittest.TestCase):
    def setUp(self):
        """Set up the test fixture."""

        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'input.txt'
        self.source.write_text('The cat sleeps. The dog runs. A bird flies.')
        self.output = self.root / 'output.txt'
        self.runner = CliRunner()

    def invoke(self, operation, *options, input=None, output=None):
        """Provide invoke for the test."""

        args = [operation, str(self.source), '-d', '2']
        if operation == 'embed':
            args.append(str(self.output if output is None else output))
        return self.runner.invoke(c.main, [*args, *options], input=input)

    def test_overlapping_pairing_embed_detect_roundtrip(self):
        """Check that overlapping pairing embed detect roundtrip."""

        def embeddings(client, texts, *args, **kwargs):
            """Provide embeddings for the test."""

            return [(1., 0.) if 'cat' in text else (0., 1.) if 'dog' in text else (-1., 0.)
                    for text in texts]

        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'generate_paraphrases',
                             side_effect=lambda client, texts, *a, **kw: [[x] for x in texts]), \
                patch.object(watermarking, 'embed_vectors', side_effect=embeddings):
            embedded = self.invoke('embed', '--seeding', 'positional', '--pairing', 'overlapping', '-c', '1')
            self.assertEqual(embedded.exit_code, 0, embedded.output)
            detected = self.runner.invoke(
                c.main, ['detect', str(self.output), '-d', '2', '--seeding', 'positional', '--pairing', 'overlapping'])
        self.assertEqual(detected.exit_code, 0, detected.output)
        self.assertIn('Scored adjacent pair count = 2', detected.output)
        self.assertIn('dependent overlapping pair scores', embedded.output)
        for prefix in ('Z-score =', 'Two-sided p-value'):
            line = next(line for line in detected.output.splitlines() if line.startswith(prefix))
            self.assertIn(line, embedded.output)

    def test_lsh_rejects_non_overlapping_pairing(self):
        """Check that LSH seeding rejects non-overlapping pairing."""

        for command in ('embed', 'detect'):
            result = self.invoke(command, '--seeding', 'lsh', '--pairing', 'non-overlapping')
            self.assertIn('--seeding lsh/fourier requires overlapping contrastive pairs', result.output)

    def test_pairing_requires_contrastive_method(self):
        """Check that pairing requires contrastive scoring."""

        for command in ('embed', 'detect'):
            for scoring in ('ordinary', 'semstamp'):
                result = self.invoke(command, '--scoring', scoring, '--pairing', 'overlapping')
                self.assertIn('--pairing requires --scoring contrastive', result.output)

    def test_reading_sentence_and_key_files(self):
        """Check that reading sentence and key files."""

        self.source.write_bytes(b'\xef\xbb\xbfFirst.\r\nSecond.')
        text, spans = rewrites.read_sentences(self.source, 'en')
        self.assertEqual(text, 'First.\r\nSecond.')
        self.assertEqual(len(spans), 2)
        with self.assertRaises(click.BadParameter):
            rewrites.read_sentences(self.source, 'not-a-language')
        for data in (b'', b'  \r\n', b'\xff'):
            self.source.write_bytes(data)
            with self.subTest(data=data), self.assertRaises(click.ClickException):
                rewrites.read_sentences(self.source, 'en')
        self.source.unlink()
        with self.assertRaisesRegex(click.ClickException, 'Could not read'):
            rewrites.read_sentences(self.source, 'en')
        self.assertIsNone(watermarking.read_api_key(None))
        key = self.root / 'test.key'
        key.write_bytes(b'\xef\xbb\xbf test-key \n')
        self.assertEqual(watermarking.read_api_key(key), 'test-key')
        for data in (b'', b' \n', b'\xff'):
            key.write_bytes(data)
            with self.subTest(data=data), self.assertRaises(click.BadParameter):
                watermarking.read_api_key(key)
        key.unlink()
        with self.assertRaises(click.BadParameter):
            watermarking.read_api_key(key)

    def test_authentication_headers_and_key_precedence(self):
        """Check that authentication headers and key precedence."""

        seen = []

        def transport(request):
            """Provide transport for the test."""

            seen.append((str(request.url), request.headers.get('Authorization')))
            return httpx.Response(200, json={'data': [], 'object': 'list'})

        factory = lambda **options: DefaultHttpxClient(transport=httpx.MockTransport(transport), **options)
        with patch.dict(os.environ, {}, clear=True), patch.object(provider, 'DefaultHttpxClient', side_effect=factory):
            with watermarking.api_client(None, 'http://example.test/v1') as client:
                client.models.list()
        self.assertEqual(seen, [('http://example.test/v1/models', None)])
        for environment, supplied, expected in (({}, 'file-key', 'file-key'),
                                                ({'OPENAI_API_KEY': 'env-key'}, None, 'env-key'),
                                                ({'OPENAI_API_KEY': 'env-key'}, 'file-key', 'file-key')):
            with self.subTest(environment=environment, supplied=supplied), \
                    patch.dict(os.environ, environment, clear=True):
                with watermarking.api_client(supplied, 'http://example.test/v1') as client:
                    self.assertEqual(client.auth_headers['Authorization'], 'Bearer ' + expected)
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(OpenAIError):
            watermarking.api_client(None, None)
        # Busy servers drop connections now and then, which must not end a long run after the SDK's default two retries.
        for supplied in (None, 'file-key'):
            with self.subTest(supplied=supplied), watermarking.api_client(supplied, 'http://example.test/v1') as client:
                self.assertEqual(client.max_retries, provider.API_MAX_RETRIES)

    def test_embedding_requests_chunk_reorder_and_normalize(self):
        """Check that embedding requests chunk reorder and normalize."""

        client = MagicMock()

        def create(**body):
            """Provide create for the test."""

            return NS(model_dump=lambda: {'data': [
                {'index': i, 'embedding': [3, 4]} for i in reversed(range(len(body['input'])))]})

        client.embeddings.create.side_effect = create
        result = watermarking.embed_vectors(client, ['text'] * 33, 'model', 2, batch=False)
        self.assertEqual(result, [(.6, .8)] * 33)
        self.assertEqual([len(call.kwargs['input']) for call in client.embeddings.create.call_args_list], [32, 1])
        self.assertEqual(client.embeddings.create.call_args.kwargs['encoding_format'], 'float')
        self.assertEqual(watermarking.embed_vectors(client, [], 'model', 2, batch=False), [])

    def test_embedding_longer_than_context_is_truncated(self):
        """Check that a segment longer than the embedding model's context is embedded truncated."""

        bodies = []

        def transport(request):
            """Reject inputs over the context unless asked to truncate them, as vLLM does."""

            body = json.loads(request.content)
            bodies.append(body)
            if any(len(text) > 100 for text in body['input']) and body.get('truncate_prompt_tokens') != -1:
                return httpx.Response(400, json={'error': {
                    'message': "This model's maximum context length is 2048 tokens. However, your prompt contains "
                               'at least 2049 input tokens.', 'type': 'BadRequestError', 'code': 400}})
            return httpx.Response(200, json={'object': 'list', 'model': 'model', 'data': [
                {'object': 'embedding', 'index': index, 'embedding': [3, 4]} for index in range(len(body['input']))]})

        client = OpenAI(api_key='key', base_url='http://example.test/v1', max_retries=0,
                        http_client=DefaultHttpxClient(transport=httpx.MockTransport(transport)))
        result = watermarking.embed_vectors(client, ['short', 'long ' * 100], 'model', 2, batch=False)
        self.assertEqual(result, [(.6, .8)] * 2)
        # Truncation is requested only after the server has refused the request as too long.
        self.assertEqual([body.get('truncate_prompt_tokens') for body in bodies], [None, -1])

    def test_embedding_response_and_provider_errors(self):
        """Check that embedding response and provider errors."""

        for body in ({}, {'data': []}, {'data': [{'index': 1, 'embedding': [1, 0]}]},
                     {'data': [{'index': 0, 'embedding': [1]}]},
                     {'data': [{'index': 0, 'embedding': [0, 0]}]}):
            client = MagicMock()
            client.embeddings.create.return_value = NS(model_dump=lambda: body)
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'Embedding request embeddings-1'):
                watermarking.embed_vectors(client, ['text'], 'model', 2, batch=False)
        client.embeddings.create.side_effect = OpenAIError('unavailable')
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            watermarking.embed_vectors(client, ['text'], 'model', 2, batch=False)

    def test_embedding_provider_batch_parses_and_flattens(self):
        """Check that embedding provider batch parses and flattens."""

        def run(client, endpoint, stage, requests, parse, *, recover):
            """Provide run for the test."""

            requests = list(requests)
            self.assertEqual(endpoint, '/v1/embeddings')
            self.assertEqual(requests[0].input_count, 2)
            return [parse({'data': [{'index': 1, 'embedding': [0, 5]},
                                    {'index': 0, 'embedding': [3, 0]}]}, 2)]

        with patch.object(provider, 'run_batches', side_effect=run):
            self.assertEqual(watermarking.embed_vectors(None, ['a', 'b'], 'model', 2, batch=True), [(1, 0), (0, 1)])

    def test_embedding_content_rejection_leaves_a_placeholder_in_input_order(self):
        """Check that embedding content rejection leaves a placeholder in input order."""

        client = MagicMock()
        error = BadRequestError('Filtered', response=httpx.Response(400, request=httpx.Request('POST', 'https://example.com/v1/embeddings')),
                                body={'code': 'content_filter'})

        def create(**body):
            """Provide create for the test."""

            if 'filtered' in body['input']:
                raise error
            return NS(model_dump=lambda: {'data': [{'index': 0, 'embedding': [1, 0]}]})

        client.embeddings.create.side_effect = create
        result = watermarking.embed_vectors(client, ['first', 'filtered', 'last'], 'model', 2, batch=False)
        self.assertEqual(result, [(1, 0), None, (1, 0)])
        calls = [list(call.kwargs['input']) for call in client.embeddings.create.call_args_list]
        self.assertEqual(calls, [['first', 'filtered', 'last'], ['first'], ['filtered'], ['filtered'], ['last']])

    def test_embed_and_detect_skip_the_same_unavailable_pair(self):
        """Check that embed and detect skip the same unavailable pair."""

        self.source.write_text('The cat sleeps. The dog runs. A bird flies. A fox stops.')
        originals = ['The cat sleeps.', 'The dog runs.', 'A bird flies.', 'A fox stops.']
        candidates = ['A cat rests.', 'The dog races.', 'A bird soars.', 'A fox pauses.']
        table = dict(zip([*originals, *candidates], [None, (1, 0), (0, 1), (0, -1),
                                                     (1, 0), (0, -1), (-1, 0), (0, 1)], strict=True))

        def embeddings(client, texts, *args, **kwargs):
            """Provide embeddings for the test."""

            return [table[text] for text in texts]

        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'generate_paraphrases', return_value=[[text] for text in candidates]), \
                patch.object(watermarking, 'embed_vectors', side_effect=embeddings):
            embedded = self.invoke('embed', '-m', 'contrastive', '--seeding', 'positional', '--one-sided', '-c', '1')
            detected = self.runner.invoke(c.main,
                                          ['detect', str(self.output), '-m', 'contrastive', '--seeding', 'positional',
                                           '-d', '2',
                                           '--one-sided'])
        self.assertEqual(embedded.exit_code, 0, embedded.output)
        self.assertEqual(detected.exit_code, 0, detected.output)
        self.assertEqual(self.output.read_text(), ' '.join(originals[:2] + candidates[2:]))
        for result in (embedded, detected):
            self.assertIn('Scored pair count = 1', result.output)
            self.assertIn('Unavailable embeddings left 1 pair', result.output)
        embed_z = next(line for line in embedded.output.splitlines() if line.startswith('Z-score ='))
        self.assertIn(embed_z, detected.output)

    def test_cli_option_validation(self):
        """Check that cli option validation."""

        for option, value in (('--alpha', '0'), ('--alpha', '1'), ('--alpha', 'nan'),
                              ('--dimensions', '0'), ('--n-jobs', '0'), ('--candidates', '0')):
            with self.subTest(option=option), patch.object(watermarking, 'api_client') as client:
                result = self.invoke('embed', option, value)
                self.assertEqual(result.exit_code, 2, result.output)
                client.assert_not_called()
        for command in ('embed', 'detect', 'embed-many', 'detect-many'):
            result = self.runner.invoke(c.main, [command, '--help'])
            self.assertEqual(result.exit_code, 0, result.output)

    def test_single_unpaired_sentence_needs_no_api(self):
        """Check that single unpaired sentence needs no api."""

        self.source.write_text('Only one sentence.')
        with patch.object(watermarking, 'api_client') as client:
            embedded = self.invoke('embed', '--seeding', 'positional')
            detected = self.invoke('detect', '--seeding', 'positional')
        self.assertEqual(embedded.exit_code, 0, embedded.output)
        self.assertEqual(detected.exit_code, 0, detected.output)
        self.assertEqual(self.output.read_text(), 'Only one sentence.')
        self.assertIn('copied unchanged', embedded.output)
        self.assertIn('No complete sentence pairs', detected.output)
        client.assert_not_called()

    def test_detection_methods_unpaired_and_api_errors(self):
        """Check that detection methods unpaired and api errors."""

        for scoring, count in (('ordinary', 3), ('contrastive', 2)):
            with self.subTest(scoring=scoring), patch.object(watermarking, 'api_client',
                                                             return_value=nullcontext(None)) as factory, \
                    patch.object(watermarking, 'embed_vectors',
                                 side_effect=lambda client, texts, *args, **kw: [(1, 0)] * len(texts)) as vectors:
                result = self.invoke('detect', '--scoring', scoring, '--seeding', 'positional', '--endpoint',
                                     'http://example.test/v1')
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(len(vectors.call_args.args[1]), count)
                factory.assert_called_once_with(None, 'http://example.test/v1')
                if scoring == 'contrastive':
                    self.assertIn('excluded from detection', result.output)
                    self.assertIn('zero null variance', result.output)
        for command in ('embed', 'detect'):
            with patch.object(watermarking, 'api_client', side_effect=OpenAIError('provider down')):
                result = self.invoke(command)
            self.assertEqual(result.exit_code, 1)
            self.assertIn('provider down', result.output)

    def test_output_protection_and_filesystem_errors(self):
        """Check that output protection and filesystem errors."""

        key = self.root / 'key'
        key.write_text('credential')
        for output, extra in ((self.source, []), (key, ['-k', str(key)])):
            with self.subTest(output=output):
                result = self.invoke('embed', *extra, output=output)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn('distinct from the input', result.output)
        self.output.write_text('existing')
        with patch.object(Path, 'samefile', side_effect=OSError('check failed')), \
                patch.object(watermarking, 'api_client') as client:
            result = self.invoke('embed')
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(self.output.read_text(), 'existing')
        client.assert_not_called()
        self.source.write_text('Only one sentence.')
        with patch.object(watermarking.click, 'open_file', side_effect=OSError('disk full')):
            result = self.invoke('embed', '-y', '--seeding', 'positional')
        self.assertEqual(result.exit_code, 1)
        self.assertIn('Could not write', result.output)
        self.assertEqual(self.output.read_text(), 'existing')

    def test_overwrite_prompt_declines_before_api_and_preserves_output(self):
        """Check that overwrite prompt declines before api and preserves output."""

        self.output.write_text('keep')
        for reply in ('n\n', '\n', None):
            with self.subTest(reply=reply), patch.object(watermarking, 'api_client') as client:
                result = self.invoke('embed', input=reply)
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn('Overwrite', result.output)
                self.assertEqual(self.output.read_text(), 'keep')
                client.assert_not_called()

    def test_overwrite_confirmation_and_yes_flag(self):
        """Check that overwrite confirmation and yes flag."""

        self.source.write_text('Only one sentence.')
        for flag, reply in (([], 'y\n'), (['-y'], None), (['--yes'], None)):
            self.output.write_text('old')
            with self.subTest(flag=flag):
                result = self.invoke('embed', '--seeding', 'positional', *flag, input=reply)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(self.output.read_text(), 'Only one sentence.')
                if flag:
                    self.assertNotIn('Overwrite', result.output)

    def test_yes_does_not_override_input_and_key_protection(self):
        """Check that yes does not override input and key protection."""

        result = self.invoke('embed', '-y', output=self.source)
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn('distinct from the input', result.output)
        self.source.write_text('Only one sentence.')
        result = self.invoke('detect', '--yes', '--seeding', 'positional')
        self.assertEqual(result.exit_code, 0, result.output)

    def test_paraphrasing_fallback_preserves_embedding_alignment(self):
        """Check that paraphrasing fallback preserves embedding alignment."""

        self.source.write_text('The cat sleeps. The dog runs.')
        client = MagicMock()

        def create(**body):
            """Provide create for the test."""

            candidates = [] if body['input'] == 'The cat sleeps.' else ['The dog naps.'] * 10
            return NS(model_dump=lambda: {
                'status': 'completed', 'output': [{'type': 'message', 'content': [
                    {'type': 'output_text', 'text': json.dumps({'paraphrases': candidates})},
                ]}],
            })

        client.responses.create.side_effect = create
        # Two vectors for the fallback sentence, eleven for the successful sentence.
        vectors = [(0, 1), (0, 1), (0, 1), (1, 0), *[(-1, 0)] * 9]
        with patch.object(watermarking, 'api_client', return_value=nullcontext(client)), \
                patch.object(watermarking, 'embed_vectors', return_value=vectors) as embeddings, \
                patch.object(watermarking, 'random_key_vector', return_value=(1, 0)):
            result = self.invoke('embed', '--scoring', 'ordinary', '-c', '10', '-j', '1')
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.output.read_text(), 'The cat sleeps. The dog naps.')
        self.assertEqual(len(embeddings.call_args.args[1]), 13)
        self.assertEqual(embeddings.call_args.args[1][:3],
                         ['The cat sleeps.', 'The cat sleeps.', 'The dog runs.'])
        self.assertEqual(client.responses.create.call_count, 4)
        self.assertIn('original sentences retained after failed attempts = 1', result.output)

    def test_thinking_effort_option_is_forwarded_and_validated(self):
        """Check that thinking effort option is forwarded and validated."""

        for command in ('embed', 'embed-many'):
            help_result = self.runner.invoke(c.main, [command, '--help'])
            self.assertEqual(help_result.exit_code, 0)
            self.assertIn('--thinking-effort', help_result.output)
        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'generate_paraphrases',
                             side_effect=lambda client, texts, *args, **kw: [[text] for text in texts]) as generate, \
                patch.object(watermarking, 'embed_vectors',
                             side_effect=lambda client, texts, *args, **kw: [(1., 0.)] * len(texts)):
            result = self.invoke('embed', '-c', '1', '--thinking-effort', 'none')
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(generate.call_args.kwargs['thinking_effort'], 'none')
        with patch.object(watermarking, 'api_client') as client:
            result = self.invoke('embed', '--thinking-effort', 'invalid')
        self.assertEqual(result.exit_code, 2)
        client.assert_not_called()
