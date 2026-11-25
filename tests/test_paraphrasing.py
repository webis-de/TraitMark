import json
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from openai import BadRequestError, OpenAIError
import httpx2
from posthoc_watermarking import paraphrasing as p


def response(candidates, status='completed'):
    """Provide response for the test."""

    return {'status': status, 'output': [
        {'type': 'reasoning'},
        {'type': 'message', 'content': [
            {'type': 'output_text', 'text': json.dumps({'paraphrases': candidates})}]}]}


class ParaphrasingTests(unittest.TestCase):
    def test_parser_validates_status_count_and_nonempty_strings(self):
        """Check that parser validates status count and nonempty strings."""

        self.assertEqual(p.parse_paraphrases(response([' a ', 'b']), 2), ['a', 'b'])
        for body in ({}, response(['a'], 'incomplete'), response(None), response(['a']),
                     response(['a', ' ']), response(['a', 1])):
            with self.subTest(body=body), self.assertRaises(ValueError):
                p.parse_paraphrases(body, 2)
        with self.assertRaises(ValueError):
            p.parse_paraphrases({'status': 'completed', 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': '{broken'}]}]}, 1)

    def test_parallel_requests_are_bounded_and_results_stay_in_input_order(self):
        """Check that parallel requests are bounded and results stay in input order."""

        client = MagicMock()
        barrier = threading.Barrier(3, timeout=5)
        condition = threading.Condition()
        finished = set()
        active = peak = 0
        def create(**body):
            """Provide create for the test."""

            nonlocal active, peak
            index = int(body['input'])
            with condition:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait()
                # Complete each wave in reverse order without relying on timing.
                with condition:
                    condition.wait_for(lambda: index % 3 == 2 or index + 1 in finished, timeout=5)
                    if index % 3 != 2 and index + 1 not in finished:
                        raise AssertionError('Workers failed to overlap')
                    finished.add(index)
                    condition.notify_all()
                return NS(model_dump=lambda: response([f'rewrite-{index}']))
            finally:
                with condition:
                    active -= 1
        client.responses.create.side_effect = create
        result = p.generate_paraphrases(client, [str(i) for i in range(9)], 'model', 1, batch=False, n_jobs=3)
        self.assertEqual(result, [[f'rewrite-{i}'] for i in range(9)])
        self.assertEqual(peak, 3)
        self.assertEqual(client.responses.create.call_count, 9)
        for call in client.responses.create.call_args_list:
            self.assertEqual(call.kwargs['reasoning'], {'effort': 'low'})

    def test_empty_sequential_and_invalid_jobs(self):
        """Check that empty sequential and invalid jobs."""

        self.assertEqual(p.generate_paraphrases(None, [], 'model', 1, batch=False), [])
        with self.assertRaisesRegex(ValueError, 'at least 1'):
            p.generate_paraphrases(None, [], 'model', 1, n_jobs=0)
        client = MagicMock()
        client.responses.create.return_value = NS(model_dump=lambda: response(['rewrite']))
        self.assertEqual(p.generate_paraphrases(client, ['one', 'two'], 'model', 1, batch=False, n_jobs=1),
                         [['rewrite'], ['rewrite']])

    def test_failures_include_sentence_number_and_do_not_queue_all_inputs(self):
        """Check that failures include sentence number and do not queue all inputs."""

        for error in (OpenAIError('provider failed'), KeyError('missing'), TypeError('invalid'), ValueError('invalid')):
            client = MagicMock()
            client.responses.create.side_effect = error
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, 'Paraphrasing sentence 1'):
                p.generate_paraphrases(client, ['one'] * 100, 'model', 1, batch=False, n_jobs=1)
            self.assertEqual(client.responses.create.call_count, 1)

    def test_provider_batch_schema_requests_and_parser(self):
        """Check that provider batch schema requests and parser."""

        def run(client, endpoint, stage, requests, parse, *, recover):
            """Provide run for the test."""

            requests = list(requests)
            self.assertEqual(endpoint, '/v1/responses')
            self.assertEqual([r.custom_id for r in requests], ['sentence-1', 'sentence-2'])
            schema = requests[0].body['text']['format']
            self.assertTrue(schema['strict'])
            self.assertEqual(schema['schema']['properties']['paraphrases']['minItems'], 2)
            self.assertEqual(schema['schema']['properties']['paraphrases']['maxItems'], 2)
            self.assertEqual(requests[1].body['input'], 'two')
            for request in requests:
                self.assertEqual(request.body['reasoning'], {'effort': 'low'})
            return [parse(response(['a', 'b']), 1) for _ in requests]
        with patch.object(p, 'run_batches', side_effect=run):
            self.assertEqual(p.generate_paraphrases(None, ['one', 'two'], 'model', 2, batch=True), [['a', 'b'], ['a', 'b']])

    def test_invalid_output_retries_then_recovers(self):
        """Check that invalid output retries then recovers."""

        client = MagicMock()
        bodies = [response(['too few']), response(['', 'invalid']), response([' a ', 'b'])]
        client.responses.create.side_effect = [NS(model_dump=lambda body=body: body) for body in bodies]
        with patch.object(p.click, 'echo') as log:
            result = p.generate_paraphrases(client, ['Original.'], 'model', 2, batch=False, n_jobs=1)
        self.assertEqual(result, [['a', 'b']])
        self.assertEqual(client.responses.create.call_count, 3)
        self.assertIn('Paraphrasing retries = 2', log.call_args.args[0])
        self.assertIn('retained after failed attempts = 0', log.call_args.args[0])
        self.assertIn('previous response was invalid', client.responses.create.call_args.kwargs['instructions'])

    def test_retry_exhaustion_uses_original_and_processes_next_sentence(self):
        """Check that retry exhaustion uses original and processes next sentence."""

        client = MagicMock()
        def create(**body):
            """Provide create for the test."""

            return NS(model_dump=lambda: response([] if body['input'] == 'First.' else ['New.', 'Other.']))
        client.responses.create.side_effect = create
        with patch.object(p.click, 'echo') as log:
            result = p.generate_paraphrases(client, ['First.', 'Second.'], 'model', 2, batch=False, n_jobs=1)
        self.assertEqual(result, [['First.'], ['New.', 'Other.']])
        self.assertEqual(client.responses.create.call_count, 4)
        self.assertIn('Paraphrasing retries = 2', log.call_args.args[0])
        self.assertIn('retained after failed attempts = 1', log.call_args.args[0])

    def test_batch_recovery_reports_aggregate_retries(self):
        """Check that batch recovery reports aggregate retries."""

        client = MagicMock()
        client.responses.create.return_value = NS(model_dump=lambda: response(['Valid.']))
        def run(client, endpoint, stage, requests, parse, *, recover):
            """Provide run for the test."""

            request = next(iter(requests))
            return [recover(request, p.ContentRejected())]
        with patch.object(p, 'run_batches', side_effect=run), patch.object(p.click, 'echo') as log:
            result = p.generate_paraphrases(client, ['Original.'], 'model', 1, batch=True)
        self.assertEqual(result, [['Valid.']])
        self.assertIn('Paraphrasing retries = 1', log.call_args.args[0])

    def test_transient_batch_failure_retries_original_payload(self):
        """An infrastructure failure leaves the original paraphrase prompt intact."""

        client = MagicMock()
        client.responses.create.return_value = NS(model_dump=lambda: response(['Valid.']))
        request = p.paraphrase_body('Original.', 'model', 1, thinking_effort='low')

        def run(client, endpoint, stage, requests, parse, *, recover):
            return [recover(next(iter(requests)), p.RetryableBatchError('status 503'))]

        with patch.object(p, 'run_batches', side_effect=run):
            result = p.generate_paraphrases(client, ['Original.'], 'model', 1, batch=True)
        self.assertEqual(result, [['Valid.']])
        client.responses.create.assert_called_once_with(**request)

    def test_validation_errors_describe_the_invalid_output(self):
        """Check that validation errors describe the invalid output."""

        for body, message in ((response(None), 'not an array'), (response(['one']), 'received 1 entries'),
                              (response(['one', ' ']), 'positions \\[2\\]')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                p.parse_paraphrases(body, 2)
        body = response([])
        body['output'][1]['content'][0]['text'] = '[]'
        with self.assertRaisesRegex(ValueError, 'Expected a JSON object'):
            p.parse_paraphrases(body, 2)

    def test_malformed_response_shapes_are_retried(self):
        """Check that malformed response shapes are retried."""

        client = MagicMock()
        bodies = [{'status': 'completed', 'output': [{'type': 'message'}]},
                  {'status': 'completed', 'output': [{'type': 'message', 'content': None}]},
                  response(['Valid.'])]
        client.responses.create.side_effect = [NS(model_dump=lambda body=body: body) for body in bodies]
        with patch.object(p.tqdm, 'write'):
            result = p.generate_paraphrases(client, ['Original.'], 'model', 1, batch=False)
        self.assertEqual(result, [['Valid.']])
        self.assertEqual(client.responses.create.call_count, 3)

    def test_thinking_effort_overrides_default_in_both_api_modes_and_retries(self):
        """Check that thinking effort overrides default in both api modes and retries."""

        for effort in ('none', 'high'):
            with self.subTest(effort=effort):
                client = MagicMock()
                bodies = [response([]), response(['Valid.'])]
                client.responses.create.side_effect = [NS(model_dump=lambda body=body: body) for body in bodies]
                with patch.object(p.tqdm, 'write'):
                    result = p.generate_paraphrases(client, ['Original.'], 'model', 1,
                                                   batch=False, thinking_effort=effort)
                self.assertEqual(result, [['Valid.']])
                self.assertEqual(client.responses.create.call_count, 2)
                for call in client.responses.create.call_args_list:
                    self.assertEqual(call.kwargs['reasoning'], {'effort': effort})
                def run(client, endpoint, stage, requests, parse, *, recover):
                    """Provide run for the test."""

                    requests = list(requests)
                    self.assertEqual(requests[0].body['reasoning'], {'effort': effort})
                    return [parse(response(['Valid.']), 1)]
                with patch.object(p, 'run_batches', side_effect=run):
                    result = p.generate_paraphrases(None, ['Original.'], 'model', 1, batch=True, thinking_effort=effort)
                self.assertEqual(result, [['Valid.']])

    def test_content_rejections_retry_without_prompt_changes_and_continue(self):
        """Check that content rejections retry without prompt changes and continue."""

        client = MagicMock()
        error = BadRequestError('Blocked', response=httpx2.Response(400, request=httpx2.Request('POST', 'https://example.com/v1/chat/completions')),
                                body={'code': 'content_policy_violation'})
        refusal = {'status': 'completed', 'output': [{'type': 'message', 'content': [
            {'type': 'refusal', 'refusal': 'Refused'},
        ]}]}
        filtered = {'status': 'incomplete', 'incomplete_details': {'reason': 'content_filter'}, 'output': None}
        good = NS(model_dump=lambda: response(['Valid.']))
        client.responses.create.side_effect = [
            NS(model_dump=lambda: refusal), good,
            error, NS(model_dump=lambda: filtered), error,
            good,
        ]
        result = p.generate_paraphrases(client, ['First.', 'Second.', 'Third.'], 'model', 1,
                                        batch=False, n_jobs=1)
        self.assertEqual(result, [['Valid.'], ['Second.'], ['Valid.']])
        calls = client.responses.create.call_args_list
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[2], calls[3])
        self.assertEqual(calls[3], calls[4])
