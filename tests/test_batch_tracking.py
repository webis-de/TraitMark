import json
import sqlite3
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
from openai import OpenAIError

from posthoc_watermarking import watermarking
from posthoc_watermarking import batch_tracking, batches, checkpoints, cli, collection, collection_batch, provider
from tests import temporary_working_directory


def job(batch_id, status):
    """Provide job for the test."""

    return NS(id=batch_id, status=status, request_counts=NS(completed=1, failed=0),
              error_file_id=None, output_file_id='output', errors=None)


def client_with_results():
    """Provide client with results for the test."""

    client = MagicMock()
    response = {'custom_id': 'embeddings-1', 'response': {'status_code': 200, 'body': {
        'data': [{'index': 0, 'embedding': [1., 0.]}, {'index': 1, 'embedding': [0., 1.]}]}}}
    client.files.with_streaming_response.content.return_value = nullcontext(
        NS(iter_lines=lambda: iter([json.dumps(response)])))
    return client


class BatchTrackingTests(unittest.TestCase):
    def test_embed_many_cancel_ignores_report_option(self):
        """Report export settings do not prevent cancellation of an embedding batch."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input.jsonl').write_text('{"id":"one","text":"First. Second."}\n')
            args = ['embed-many', 'input.jsonl', 'output.jsonl', '--batch']
            with patch.object(collection_batch, 'prepare_collection', side_effect=KeyboardInterrupt()):
                self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
            state = Path('.~output.jsonl.embed-batch.sqlite3')
            with batch_tracking.connect(state, create=True) as db:
                db.execute('INSERT INTO api_batches (id, request_hash) VALUES (?, ?)', ('batch-1', 'hash'))
                db.commit()
            client = client_with_results()
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            client.batches.cancel.return_value = job('batch-1', 'cancelling')
            with patch.object(provider, 'api_client', return_value=nullcontext(client)):
                result = runner.invoke(cli.main, args + ['--no-report', '--cancel'])
            self.assertEqual(result.exit_code, 0, result.output)
            client.batches.cancel.assert_called_once_with('batch-1')
            self.assertFalse(state.exists())

    def test_collection_reconnects_to_running_batch(self):
        """Check that collection reconnects to running batch."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('{"id":"one","text":"First. Second."}\n')
            client = client_with_results()
            args = ['detect-many', 'input', 'output', '--batch', '--scoring', 'ordinary', '-d', '2']
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            with patch.object(collection_batch, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')) as submit:
                with patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                state = Path('.~output.detect-batch.sqlite3')
                with sqlite3.connect(state) as db:
                    self.assertEqual(db.execute('SELECT id FROM api_batches').fetchall(), [('batch-1',)])
                with patch.object(batches, 'wait_for_batches', return_value=[job('batch-1', 'completed')]):
                    equivalent = ['detect-many', str(Path('input').resolve()), str(Path('output').resolve()),
                                  '--batch', '--scoring', 'ordinary', '-d', '2', '--lsh-bits', '9']
                    result = runner.invoke(cli.main, equivalent, input='y\n')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(submit.call_count, 1)
            client.batches.retrieve.assert_called_once_with('batch-1')
            self.assertIn('Reconnected to embedding batch batch-1', result.output)
            self.assertFalse(state.exists())

    def test_single_command_reconnects_completed_batch(self):
        """Check that single command reconnects completed batch."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('First. Second.')
            client = client_with_results()
            args = ['detect', 'input', 'output', '--batch', '--scoring', 'ordinary', '-d', '2']
            with patch.object(watermarking, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')) as submit:
                with patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                state = Path('.~output.detect-batch.sqlite3')
                self.assertTrue(state.exists())
                client.batches.retrieve.return_value = job('batch-1', 'completed')
                with patch.object(batches, 'wait_for_batches', side_effect=lambda client, jobs, *args: jobs):
                    result = runner.invoke(cli.main, args, input='y\n')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(submit.call_count, 1)
            client.batches.retrieve.assert_called_once_with('batch-1')
            self.assertIn('Reconnected to embedding batch batch-1', result.output)
            self.assertFalse(state.exists())

    def test_batch_detection_requires_output(self):
        """Check that batch detection requires output."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('First. Second.')
            for command in ('detect', 'detect-many'):
                result = runner.invoke(cli.main, [command, 'input', '--batch'])
                self.assertIn('--batch requires an output file', result.output)
            Path('output-dir').mkdir()
            result = runner.invoke(cli.main, ['detect-many', 'input', 'output-dir', '--batch'])
            self.assertIn('--batch requires an output file', result.output)

    def test_batch_directory_input_uses_file_output(self):
        """Check that batch directory input uses file output."""

        runner = CliRunner()
        with temporary_working_directory():
            source = Path('inputs').resolve()
            source.mkdir()
            (source / 'one.txt').write_text('First. Second.')
            output = Path('output').resolve()
            documents, targets = collection.collection_inputs(source, output, None, batch=True)
            self.assertEqual(documents, [('one.txt', 'First. Second.')])
            self.assertEqual(targets, [output])

    def test_cancel_removes_matching_checkpoint_before_submission(self):
        """Check that cancel removes matching checkpoint before submission."""

        runner = CliRunner()
        with temporary_working_directory():
            for command in ('detect', 'detect-many'):
                source = Path(f'input-{command}')
                source.write_text('First. Second.' if command == 'detect' else
                                  '{"id":"one","text":"First. Second."}\n')
                output = f'output-{command}'
                args = [command, str(source), output, '--batch']
                target, attribute = ((watermarking, 'read_sentences') if command == 'detect'
                                     else (collection_batch, 'prepare_collection'))
                with patch.object(target, attribute, side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                state = Path(f'.~{output}.detect-batch.sqlite3')
                self.assertTrue(state.exists())
                different = runner.invoke(cli.main, args + ['--seed', '99', '--cancel'])
                self.assertEqual(different.exit_code, 0, different.output)
                self.assertTrue(state.exists())
                result = runner.invoke(cli.main, args + ['--cancel'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn('Removed empty checkpoint', result.output)
                self.assertFalse(state.exists())

    def test_cancel_can_access_sidecar_while_checkpoint_is_locked(self):
        """Check that cancel can access sidecar while checkpoint is locked."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('{"id":"one","text":"First. Second."}\n')
            state = Path('.~output.detect-batch.sqlite3').resolve()
            client = client_with_results()
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            client.batches.cancel.return_value = job('batch-1', 'cancelling')
            with checkpoints.lock_checkpoint(state), batch_tracking.connect(state, create=True) as db:
                db.execute('INSERT INTO api_batches (id, request_hash) VALUES (?, ?)', ('batch-1', 'hash'))
                db.commit()
                with patch.object(batch_tracking, 'matches_checkpoint', return_value=True), \
                        patch.object(provider, 'api_client', return_value=nullcontext(client)):
                    result = runner.invoke(cli.main, ['detect-many', 'input', 'output', '--batch', '--cancel'])
            self.assertEqual(result.exit_code, 0, result.output)
            client.batches.cancel.assert_called_once_with('batch-1')
            self.assertFalse(state.exists())
            self.assertIn('active process will remove its checkpoint', result.output)

    def test_cancel_matches_command_and_requests_cancellation(self):
        """Check that cancel matches command and requests cancellation."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('First. Second.')
            client = client_with_results()
            Path('embedding.key').write_text('embedding-token')
            endpoint = 'https://embedding.invalid/v1'
            args = ['detect', 'input', 'output', '--batch', '--scoring', 'ordinary', '-d', '2',
                    '--endpoint', 'https://paraphrase.invalid/v1',
                    '--endpoint-embed', endpoint, '--api-key-embed', 'embedding.key']
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            client.batches.cancel.return_value = job('batch-1', 'cancelling')
            with patch.object(watermarking, 'api_client', return_value=nullcontext(client)) as create, \
                    patch.object(provider, 'api_client', return_value=nullcontext(client)) as cancel_client, \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')), \
                    patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                state = Path('.~output.detect-batch.sqlite3')
                self.assertTrue(state.exists())
                different = runner.invoke(cli.main, args + ['--seed', '99', '--cancel'])
                self.assertIn('No submitted batches found', different.output)
                result = runner.invoke(cli.main, args + ['--cancel'])
            self.assertEqual(result.exit_code, 0, result.output)
            create.assert_called_once_with('embedding-token', endpoint)
            cancel_client.assert_called_once_with('embedding-token', endpoint)
            client.batches.cancel.assert_called_once_with('batch-1')
            self.assertIn('cancelling', result.output)
            self.assertFalse(state.exists())
            self.assertIn('Removed cancelled batch checkpoint', result.output)

    def test_changed_checkpoint_cancels_old_batch_only_after_restart_confirmed(self):
        """Check that changed checkpoint cancels old batch only after restart confirmed."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('{"id":"one","text":"First. Second."}\n')
            client = client_with_results()
            args = ['detect-many', 'input', 'output', '--batch', '--scoring', 'ordinary', '-d', '2']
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

    def test_failed_cancellation_retains_checkpoint(self):
        """Check that failed cancellation retains checkpoint."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('First. Second.')
            client = client_with_results()
            args = ['detect', 'input', 'output', '--batch', '--scoring', 'ordinary', '-d', '2']
            client.batches.retrieve.return_value = job('batch-1', 'in_progress')
            client.batches.cancel.side_effect = OpenAIError('Cancellation failed')
            with patch.object(watermarking, 'api_client', return_value=nullcontext(client)), \
                    patch.object(provider, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', return_value=job('batch-1', 'in_progress')), \
                    patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                result = runner.invoke(cli.main, args + ['--cancel'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Cancellation failed', result.output)
            self.assertTrue(Path('.~output.detect-batch.sqlite3').exists())

    def test_single_changed_signature_cancels_old_batch(self):
        """Check that single changed signature cancels old batch."""

        runner = CliRunner()
        with temporary_working_directory():
            Path('input').write_text('First. Second.')
            client = client_with_results()
            args = ['detect', 'input', 'output', '--batch', '--scoring', 'ordinary', '-d', '2']
            client.batches.retrieve.return_value = job('batch-old', 'in_progress')
            client.batches.cancel.return_value = job('batch-old', 'cancelling')
            with patch.object(watermarking, 'api_client', return_value=nullcontext(client)), \
                    patch.object(provider, 'api_client', return_value=nullcontext(client)), \
                    patch.object(batches, 'submit_batch', side_effect=[job('batch-old', 'in_progress'),
                                                                       job('batch-new', 'completed')]):
                with patch.object(batches, 'wait_for_batches', side_effect=KeyboardInterrupt()):
                    self.assertNotEqual(runner.invoke(cli.main, args).exit_code, 0)
                declined = runner.invoke(cli.main, args + ['--seed', '99'], input='n\n')
                self.assertNotEqual(declined.exit_code, 0)
                client.batches.cancel.assert_not_called()
                with patch.object(batches, 'wait_for_batches', side_effect=lambda client, jobs, *args: jobs):
                    result = runner.invoke(cli.main, args + ['--seed', '99'], input='y\n')
            self.assertEqual(result.exit_code, 0, result.output)
            client.batches.cancel.assert_called_once_with('batch-old')
            self.assertTrue(Path('output').is_file())
            self.assertFalse(Path('.~output.detect-batch.sqlite3').exists())
