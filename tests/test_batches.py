import json
import unittest
from contextlib import nullcontext, redirect_stderr
from io import BytesIO, StringIO
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from posthoc_watermarking import batches as b


def batch(**overrides):
    """Provide batch for the test."""

    values = dict(id='batch-1', status='completed', request_counts=NS(completed=1, failed=0),
                  error_file_id=None, output_file_id='output-1', errors=None)
    return NS(**(values | overrides))


def record(key='one', body=None, status=200):
    """Provide record for the test."""

    return {'custom_id': key, 'response': {'status_code': status, 'body': body or {'value': 1}}}


class BatchTests(unittest.TestCase):
    def test_submission_uploads_jsonl_and_creates_job(self):
        """Check that submission uploads jsonl and creates job."""

        client = MagicMock()
        client.files.create.return_value = NS(id='input-1')
        client.batches.create.return_value = batch()
        stream = BytesIO(b'{}\n')
        stream.seek(3)
        def upload(**kwargs):
            """Provide upload for the test."""

            self.assertEqual(kwargs['purpose'], 'batch')
            self.assertEqual(kwargs['file'][0], 'embedding.jsonl')
            self.assertEqual(kwargs['file'][1].read(), b'{}\n')
            return NS(id='input-1')
        client.files.create.side_effect = upload
        self.assertEqual(b.submit_batch(client, stream, '/v1/embeddings', 'Embedding', 1).id, 'batch-1')
        client.batches.create.assert_called_once_with(input_file_id='input-1', endpoint='/v1/embeddings', completion_window='24h')

    def test_polling_keeps_terminal_jobs_and_refreshes_pending_jobs(self):
        """Check that polling keeps terminal jobs and refreshes pending jobs."""

        client = MagicMock()
        finished = batch(id='done')
        running = batch(id='pending', status='in_progress', request_counts=None)
        client.batches.retrieve.return_value = batch(id='pending')
        with patch.object(b, 'sleep') as sleep:
            result = b.wait_for_batches(client, [finished, running], 'Stage', 2)
        self.assertIs(result[0], finished)
        self.assertEqual(result[1].status, 'completed')
        sleep.assert_called_once_with(b.POLL_SECONDS)
        client.batches.retrieve.assert_called_once_with('pending')

    def test_output_file_validation(self):
        """Check that output file validation."""

        self.assertEqual(b.output_file_id(batch(request_counts=None), 'Stage'), 'output-1')
        for overrides, message in (
            ({'status': 'failed'}, 'status failed'),
            ({'request_counts': NS(completed=0, failed=1)}, '1 failed requests'),
            ({'error_file_id': 'errors', 'errors': NS(data=[NS(message='bad input')])}, 'bad input'),
            ({'error_file_id': 'errors', 'output_file_id': None}, 'Error file ID is errors'),
            ({'output_file_id': None}, 'without an output file'),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                b.output_file_id(batch(**overrides), 'Stage')

    def run_records(self, records, requests=None, parse=None):
        """Provide run records for the test."""

        client = MagicMock()
        client.files.with_streaming_response.content.return_value = nullcontext(
            NS(iter_lines=lambda: iter(['', *[json.dumps(row) for row in records]])))
        with patch.object(b, 'submit_batch', return_value=batch()), \
             patch.object(b, 'wait_for_batches', side_effect=lambda client, jobs, *args: jobs):
            return b.run_batches(client, '/v1/embeddings', 'Embedding',
                                 requests if requests is not None else [b.BatchRequest('one', {})],
                                 parse or (lambda body, count: (body['value'], count)))

    def test_outputs_are_reordered_and_input_counts_reach_parser(self):
        """Check that outputs are reordered and input counts reach parser."""

        result = self.run_records([record('two', {'value': 2}), record('one')],
                                  [b.BatchRequest('one', {}, 2), b.BatchRequest('two', {})])
        self.assertEqual(result, [(1, 2), (2, 1)])
        self.assertEqual(self.run_records([], requests=[]), [])

    def test_partial_batch_keeps_successes_and_recovers_rejected_items(self):
        """Check that partial batch keeps successes and recovers rejected items."""

        client = MagicMock()
        records = {
            'output-1': [record('three', {'value': 3}), record('one')],
            'errors-1': [
                {'custom_id': 'two', 'response': None, 'error': {'code': 'content_policy_violation'}},
            ],
        }
        client.files.with_streaming_response.content.side_effect = lambda file_id: nullcontext(
            NS(iter_lines=lambda: (json.dumps(row) for row in records[file_id])))
        job = batch(error_file_id='errors-1', request_counts=NS(completed=2, failed=1))
        requests = [b.BatchRequest(key, {}) for key in ('one', 'two', 'three')]
        recover = MagicMock(return_value=2)
        with patch.object(b, 'submit_batch', return_value=job), \
             patch.object(b, 'wait_for_batches', return_value=[job]):
            result = b.run_batches(client, '/v1/responses', 'Paraphrasing', requests,
                                   lambda body, count: body['value'], recover=recover)
        self.assertEqual(result, [1, 2, 3])
        request, failure = recover.call_args.args
        self.assertEqual(request.custom_id, 'two')
        self.assertIsInstance(failure, b.ContentRejected)
        self.assertEqual(recover.call_count, 1)

    def test_bad_output_records_fail_with_context(self):
        """Check that bad output records fail with context."""

        for records, message in (
            ([record('unknown')], 'unexpected or duplicate ID unknown'),
            ([record(), record()], 'unexpected or duplicate ID one'),
            ([record(status=500)], 'unsuccessful response'),
            ([{'custom_id': 'one'}], 'unsuccessful response'),
            ([{'custom_id': 'one', 'response': {'status_code': 200, 'body': []}}], 'unsuccessful response'),
            ([], 'no result for one'),
        ):
            with self.subTest(records=records), self.assertRaisesRegex(ValueError, message):
                self.run_records(records)
        for error in (KeyError('missing'), TypeError('bad type'), ValueError('bad value')):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, 'batch-1, request one'):
                self.run_records([record()], parse=MagicMock(side_effect=error))

    def test_resume_completed_batch_retries_only_transient_request_failures(self):
        """Reuse successes when completed batches contain provider-side failures."""

        client = MagicMock()
        job = batch(error_file_id='errors-1', request_counts=NS(completed=1, failed=2))
        client.batches.retrieve.return_value = job
        records = {
            'output-1': [record('one')],
            'errors-1': [
                record('two', {'error': {'code': 'server_is_overloaded'}}, status=503),
                {'custom_id': 'three', 'response': {'status_code': 0, 'body': {}}, 'error': None},
            ],
        }
        client.files.with_streaming_response.content.side_effect = lambda file_id: nullcontext(
            NS(iter_lines=lambda: (json.dumps(row) for row in records[file_id])))
        requests = [b.BatchRequest(key, {}) for key in ('one', 'two', 'three')]
        log = StringIO()

        def retry(request, failure):
            self.assertIn('Retrying paraphrasing requests', log.getvalue())
            return {'two': 2, 'three': 3}[request.custom_id]

        recover = MagicMock(side_effect=retry)
        with redirect_stderr(log), patch.object(b, 'find_batch', return_value=job.id), \
                patch.object(b, 'submit_batch') as submit:
            result = b.run_batches(client, '/v1/responses', 'Paraphrasing', requests,
                                   lambda body, count: body['value'], recover=recover)
        submit.assert_not_called()
        self.assertEqual(result, [1, 2, 3])
        two, three = (call.args for call in recover.call_args_list)
        self.assertEqual([two[0].custom_id, three[0].custom_id], ['two', 'three'])
        self.assertIsInstance(two[1], b.RetryableBatchError)
        self.assertIsInstance(three[1], b.RetryableBatchError)
        self.assertIn('server_is_overloaded', str(two[1]))
        self.assertIn('status 0', str(three[1]))

    def test_request_limits_and_split_files(self):
        """Check that request limits and split files."""

        for limit, request in (({'MAX_BATCH_BYTES': 1}, b.BatchRequest('one', {})),
                               ({'MAX_BATCH_INPUTS': 1}, b.BatchRequest('one', {}, 2))):
            with patch.multiple(b, **limit), self.assertRaisesRegex(ValueError, 'exceeds'):
                self.run_records([], requests=[request])
        for limits in ({'MAX_BATCH_INPUTS': 1}, {'MAX_BATCH_BYTES': 110}):
            uploaded = []
            def submit(client, stream, endpoint, stage, size):
                """Provide submit for the test."""

                stream.seek(0)
                uploaded.append([json.loads(line) for line in stream])
                return batch(id=f'batch-{len(uploaded)}', output_file_id=str(len(uploaded)))
            client = MagicMock()
            client.files.with_streaming_response.content.side_effect = lambda file_id: nullcontext(
                NS(iter_lines=lambda: iter([json.dumps(record('one' if file_id == '1' else 'two'))])))
            with self.subTest(limits=limits), patch.multiple(b, **limits), \
                 patch.object(b, 'submit_batch', side_effect=submit), \
                 patch.object(b, 'wait_for_batches', side_effect=lambda client, jobs, *args: jobs):
                result = b.run_batches(client, '/v1/embeddings', 'Embedding',
                                       [b.BatchRequest('one', {}), b.BatchRequest('two', {})],
                                       lambda body, count: body['value'])
            self.assertEqual(result, [1, 1])
            self.assertEqual([[row['custom_id'] for row in rows] for rows in uploaded], [['one'], ['two']])
