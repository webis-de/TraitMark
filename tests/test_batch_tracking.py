import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from posthoc_watermarking import batches, cli, collection_batch, provider


def job(batch_id, status):
    return NS(id=batch_id, status=status, request_counts=NS(completed=1, failed=0),
              error_file_id=None, output_file_id='output', errors=None)


def client_with_results():
    client = MagicMock()
    response = {'custom_id': 'embeddings-1', 'response': {'status_code': 200, 'body': {
        'data': [{'index': 0, 'embedding': [1., 0.]}, {'index': 1, 'embedding': [0., 1.]}]}}}
    client.files.with_streaming_response.content.return_value = nullcontext(
        NS(iter_lines=lambda: iter([json.dumps(response)])))
    return client


class BatchTrackingTests(unittest.TestCase):
    def test_collection_reconnects_to_running_batch(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('input').write_text('{"id":"one","text":"First. Second."}\n')
            client = client_with_results()
            args = ['detect-many', 'input', 'output', '--batch', '--method', 'ordinary', '-d', '2']
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            with patch.object(collection_batch, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')) as submit:
                with patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                with patch.object(batches, 'wait_for_batches', return_value=[job('batch-1', 'completed')]):
                    result = runner.invoke(cli.main, args, input='y\n')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(submit.call_count, 1)
            client.batches.retrieve.assert_called_once_with('batch-1')
            self.assertIn('Reconnected to embedding batch batch-1', result.output)

    def test_single_command_reconnects_completed_batch(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('input').write_text('First. Second.')
            client = client_with_results()
            args = ['detect', 'input', '--batch', '--method', 'ordinary', '-d', '2']
            with patch.object(cli, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')) as submit:
                with patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                client.batches.retrieve.return_value = job('batch-1', 'completed')
                with patch.object(batches, 'wait_for_batches', side_effect=lambda client, jobs, *args: jobs):
                    result = runner.invoke(cli.main, args)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(submit.call_count, 1)
            client.batches.retrieve.assert_called_once_with('batch-1')
            self.assertIn('Reconnected to embedding batch batch-1', result.output)

    def test_cancel_matches_command_and_requests_cancellation(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('input').write_text('First. Second.')
            client = client_with_results()
            args = ['detect', 'input', '--batch', '--method', 'ordinary', '-d', '2']
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            client.batches.cancel.return_value = job('batch-1', 'cancelling')
            with patch.object(cli, 'api_client', return_value=nullcontext(client)), \
                    patch.object(provider, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')), \
                    patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                different = runner.invoke(cli.main, args + ['--seed', '99', '--cancel'])
                self.assertIn('No submitted batches found', different.output)
                result = runner.invoke(cli.main, args + ['--cancel'])
            self.assertEqual(result.exit_code, 0, result.output)
            client.batches.cancel.assert_called_once_with('batch-1')
            self.assertIn('cancelling', result.output)

    def test_changed_checkpoint_cancels_old_batch_only_after_restart_confirmed(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('input').write_text('{"id":"one","text":"First. Second."}\n')
            client = client_with_results()
            args = ['detect-many', 'input', 'output', '--batch', '--method', 'ordinary', '-d', '2']
            client.batches.retrieve.return_value = job('batch-old', 'in_progress')
            client.batches.cancel.return_value = job('batch-old', 'cancelling')
            with patch.object(collection_batch, 'api_client', return_value=nullcontext(client)), \
                    patch.object(provider, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', side_effect=[job('batch-old', 'in_progress'),
                                                                       job('batch-new', 'completed')]) as submit:
                with patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                declined = runner.invoke(cli.main, args + ['--seed', '99'], input='n\n')
                self.assertNotEqual(declined.exit_code, 0)
                client.batches.cancel.assert_not_called()
                with patch.object(batches, 'wait_for_batches', side_effect=lambda client, jobs, *args: jobs):
                    result = runner.invoke(cli.main, args + ['--seed', '99'], input='y\n')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(submit.call_count, 2)
            client.batches.cancel.assert_called_once_with('batch-old')
