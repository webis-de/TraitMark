import json
import csv
import os
import sqlite3
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click
from click.testing import CliRunner

from posthoc_watermarking import watermarking
from posthoc_watermarking.cli import main
from posthoc_watermarking.detection import detection_statistics, render_detection
from posthoc_watermarking.collection import scored_documents


def detection_result():
    """Provide detection result for the test."""

    return detection_statistics([.5, .5], 1., 'contrastive', 42, .01)


def embedding_result():
    """Provide embedding result for the test."""

    return {'blind_detection': detection_result(), 'paired_comparison': None,
            'original_mean': None, 'rewritten_mean': None, 'unpaired_sentence_copied': False}


class DocumentBatchTests(unittest.TestCase):
    def test_collection_summary_uses_resolved_relative_paths(self):
        source = self.write_jsonl([{'id': 'one', 'text': 'First.'}])
        output = self.root / 'subdir' / '..' / 'output.jsonl'
        (self.root / 'subdir').mkdir()

        def rewrite(input_file, output_file, **options):
            output_file.write_text(input_file.read_text())
            return embedding_result()

        with patch.object(watermarking, 'embed_text', side_effect=rewrite):
            result = self.invoke('embed-many', source, output, '-j', '1')
        self.assertEqual(result.exit_code, 0, result.output)
        resolved = output.resolve()
        self.assertIn(f'Output: {os.path.relpath(resolved)}', result.output)
        self.assertIn(f'Detection report: {os.path.relpath(resolved.with_suffix(".csv"))}', result.output)
        self.assertIn(f'Checkpoint: {os.path.relpath(resolved.with_name(".~output.jsonl.embed-batch.sqlite3"))}',
                      result.output)

    def test_parallel_detection_keeps_workers_busy_behind_slow_first_document(self):
        release = threading.Event()
        third_started = threading.Event()
        output = []

        def run_document(key, text, options, pool):
            if key == 'first':
                release.wait(5)
            if key == 'third':
                third_started.set()
            return detection_result()

        documents = list(enumerate([('first', 'a'), ('second', 'b'), ('third', 'c')]))
        with patch('posthoc_watermarking.collection.detect_document_thread', side_effect=run_document), \
                patch('posthoc_watermarking.collection.complete_detection_statistics', side_effect=lambda s, _: s):
            results = scored_documents('detect', documents, None, None, {'batch': False}, {}, None, 2, 1)
            thread = threading.Thread(target=lambda: output.extend(results))
            thread.start()
            try:
                self.assertTrue(third_started.wait(3), 'A finished worker was not given another document')
                self.assertEqual(output, [])
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual([item[0] for item in output], ['first', 'second', 'third'])

    def setUp(self):
        """Set up the test fixture."""

        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runner = CliRunner()

    def records(self, path):
        """Provide records for the test."""

        text = path.read_text()
        if not text.startswith('id,'):
            return [json.loads(line) for line in text.splitlines()]
        rows = list(csv.DictReader(text.splitlines()))
        for row in rows:
            for key, value in row.items():
                if not value:
                    row[key] = None
                elif value in ('True', 'False'):
                    row[key] = value == 'True'
                else:
                    try:
                        row[key] = json.loads(value)
                    except (ValueError, TypeError):
                        pass
        return rows

    def write_jsonl(self, records):
        """Provide write jsonl for the test."""

        source = self.root / 'input.jsonl'
        source.write_text(''.join(json.dumps(row) + '\n' for row in records))
        return source

    def invoke(self, operation, source, output, *extra, input='y\n'):
        """Provide invoke for the test."""

        return self.runner.invoke(main, [operation, str(source), str(output), *extra], input=input)

    def test_embed_many_detection_report_and_overwrite(self):
        source = self.write_jsonl([{'id': 'one', 'text': 'First.'}, {'id': 'two', 'text': 'Second.'}])
        output = self.root / 'watermarked.jsonl'
        report = output.with_suffix('.csv')

        def rewrite(input_file, output_file, **options):
            output_file.write_text(input_file.read_text())
            return embedding_result()

        with patch.object(watermarking, 'embed_text', side_effect=rewrite) as callback:
            result = self.invoke('embed-many', source, output)
            self.assertEqual(result.exit_code, 0, result.output)
            with report.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['id'] for row in rows], ['one', 'two'])
            self.assertEqual(rows[0]['scoring'], 'contrastive')
            self.assertEqual(rows[0]['embedding_model'], 'text-embedding-3-small')
            self.assertEqual(rows[0]['p_value'], str(detection_result()['p_value']))
            previous = report.read_text()
            callback.reset_mock()
            result = self.invoke('embed-many', source, output, input='n\n')
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(report.read_text(), previous)
            callback.assert_not_called()
            result = self.invoke('embed-many', source, output, '--no-report', '-y')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(report.read_text(), previous)
            report.write_text('existing report')
            result = self.invoke('embed-many', source, output, '--no-cache', input='y\n')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertNotIn('Overwrite detection report', result.output)
            self.assertEqual(report.read_text(), 'existing report')
            report.unlink()
            result = self.invoke('embed-many', source, output, '--no-cache', '-y')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertFalse(report.exists())

    def test_jsonl_resume_and_recover_export(self):
        """Check that jsonl resume and recover export."""

        source = self.write_jsonl([{'id': 1, 'text': 'first\ntext'}, {'id': '1', 'text': 'second café'}])
        output = self.root / 'output.jsonl'
        calls = []

        def rewrite(input_file, output_file, **options):
            """Provide rewrite for the test."""

            text = input_file.read_text()
            calls.append(text)
            if text.startswith('second') and len(calls) == 2:
                raise KeyboardInterrupt()
            output_file.write_text('rewritten ' + text)
            click.echo('Stats')
            return embedding_result()

        with patch.object(watermarking, 'embed_text', rewrite):
            result = self.invoke('embed-many', source, output)
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(self.records(output), [{'id': 1, 'text': 'rewritten first\ntext'}])
            # Simulate a torn export; the checkpoint remains authoritative.
            output.write_text('broken JSON')
            # Simulate interruption just before successful-run cleanup.
            with patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
                result = self.invoke('embed-many', source, output, '-j', '2')
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(calls, ['first\ntext', 'second café', 'second café'])
            self.assertEqual(self.records(output)[1], {'id': '1', 'text': 'rewritten second café'})
            output.unlink()
            result = self.invoke('embed-many', source, output, input='y\ny\n')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(self.records(output)), 2)

    def test_directory_relative_ids_and_reports(self):
        """Check that directory relative ids and reports."""

        source = self.root / 'input'
        (source / 'nested').mkdir(parents=True)
        (source / 'nested' / 'one.txt').write_text('One.')
        (source / 'two.TXT').write_text('Two.')
        (source / 'ignored.md').write_text('Ignored')
        output = self.root / 'reports'
        output.mkdir()
        with patch.object(watermarking, 'detect_text',
                          lambda **options: (click.echo('p-value = 0.01') or detection_result())) as callback:
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        report = (output / 'nested' / 'one.txt').read_text()
        self.assertTrue(report.startswith('ID = "nested/one.txt"\n'))
        self.assertNotIn(str(source), report)
        self.assertTrue((output / 'two.TXT').exists())
        self.assertFalse((output / 'ignored.md').exists())

    def test_detect_jsonl_preserves_input_id(self):
        """Check that detect jsonl preserves input id."""

        source = self.write_jsonl([{'id': 'my-document', 'text': 'Some text.'}])
        output = self.root / 'report.jsonl'
        with patch.object(watermarking, 'detect_text', lambda **options: (click.echo('Detection report') or detection_result())):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        row = self.records(output)[0]
        self.assertEqual(row['id'], 'my-document')
        self.assertNotIn('report', row)
        self.assertEqual(row['mean_score'], .5)
        self.assertIn('ID = "my-document"', result.output)

    def test_detect_many_without_output_prints_results_and_summary(self):
        """Check that detect many without output prints results and summary."""

        source = self.write_jsonl([{'id': 'first', 'text': 'One.'}, {'id': 'second', 'text': 'Two.'}])
        with patch.object(watermarking, 'detect_text', return_value=detection_result()):
            result = self.runner.invoke(main, ['detect-many', str(source)])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('ID = "first"', result.output)
        self.assertIn('ID = "second"', result.output)
        self.assertIn('Documents processed = 2', result.output)
        self.assertEqual(list(self.root.iterdir()), [source])

    def test_extensionless_files_and_dev_null_outputs(self):
        """Check that extensionless files and dev null outputs."""

        source = self.root / 'input'
        source.write_text('{"id":"first","text":"Only one sentence."}\n')
        output = self.root / 'output'
        with patch.object(watermarking, 'detect_text', return_value=detection_result()):
            result = self.runner.invoke(main, ['detect-many', str(source), str(output)])
            self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.records(output)[0]['id'], 'first')
        text = self.root / 'text'
        text.write_text('Only one sentence.')
        result = self.runner.invoke(main, ['embed', str(text), '/dev/null', '--seeding', 'positional'])
        self.assertEqual(result.exit_code, 0, result.output)

    def test_directory_detection_to_csv(self):
        """Check that directory detection to csv."""

        source = self.root / 'texts'
        source.mkdir()
        (source / 'a.txt').write_text('First.')
        output = self.root / 'scores'
        with patch.object(watermarking, 'detect_text', return_value=detection_result()):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.records(output)[0]['id'], 'a.txt')
        self.assertNotIn(b'\r\n', output.read_bytes())

    def test_csv_adds_fields_from_later_records_and_recovers_on_resume(self):
        """Check that csv adds fields from later records and recovers on resume."""

        source = self.write_jsonl([{'id': 'first', 'text': 'first'}, {'id': 'second', 'text': 'second'}])
        output = self.root / 'scores'

        def callback(input_file, **options):
            """Provide callback for the test."""

            statistics = detection_result()
            if input_file.read_text() == 'second':
                statistics['extra_detail'] = 'later'
            return statistics

        with patch.object(watermarking, 'detect_text', side_effect=callback), \
                patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
            result = self.invoke('detect-many', source, output)
        self.assertNotEqual(result.exit_code, 0)
        before = self.records(output)
        self.assertIsNone(before[0]['extra_detail'])
        self.assertEqual(before[1]['extra_detail'], 'later')
        with patch.object(watermarking, 'detect_text') as callback:
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        callback.assert_not_called()
        self.assertEqual(self.records(output), before)

    def test_embed_many_still_requires_output(self):
        """Check that embed many still requires output."""

        source = self.write_jsonl([{'id': 1, 'text': 'One.'}])
        result = self.runner.invoke(main, ['embed-many', str(source)])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Missing argument 'OUTPUT'", result.output)

    def test_invalid_jsonl_rejected_before_processing(self):
        """Check that invalid jsonl rejected before processing."""

        for records in ([{'id': 'x', 'text': 'a'}, {'id': 'x', 'text': 'b'}],
                        [{'id': True, 'text': 'a'}], [{'id': 'x', 'text': 12}]):
            source = self.write_jsonl(records)
            with patch.object(watermarking, 'detect_text') as callback:
                result = self.invoke('detect-many', source, self.root / 'results.jsonl')
                self.assertNotEqual(result.exit_code, 0)
                callback.assert_not_called()

    def test_changed_input_and_settings_rejected(self):
        """Check that changed input and settings rejected."""

        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        with patch.object(watermarking, 'detect_text', lambda **options: (click.echo('Report') or detection_result())):
            with patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
                self.assertNotEqual(self.invoke('detect-many', source, output).exit_code, 0)
            result = self.invoke('detect-many', source, output, '--seed', '99', input='n\n')
            self.assertIn('Input or settings changed', result.output)
            source.write_text('{"id":"x","text":"Changed."}\n')
            result = self.invoke('detect-many', source, output, input='n\n')
            self.assertIn('Input or settings changed', result.output)

    def test_existing_outputs_and_nested_output_rejected(self):
        """Check that existing outputs and nested output rejected."""

        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        output.write_text('keep this')
        result = self.invoke('detect-many', source, output, input='n\n')
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(output.read_text(), 'keep this')
        source = self.root / 'directory'
        source.mkdir()
        (source / 'a.txt').write_text('Text.')
        result = self.invoke('embed-many', source, source / 'output')
        self.assertNotEqual(result.exit_code, 0)

    def test_checkpoint_locked_during_processing(self):
        """Check that checkpoint locked during processing."""

        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        state = output.with_name('.~' + output.name + '.detect-batch.sqlite3')

        def callback(**options):
            """Provide callback for the test."""

            with sqlite3.connect(state, timeout=0) as db:
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute('SELECT * FROM metadata').fetchall()
            click.echo('Report')

        with patch.object(watermarking, 'detect_text', callback):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)

    def test_real_embed_and_detect_callbacks(self):
        """Check that real embed and detect callbacks."""

        source = self.root / 'texts'
        source.mkdir()
        text = 'The cat sleeps. The dog runs.'
        for name in ('one.txt', 'two.txt'):
            (source / name).write_text(text)
        output = self.root / 'watermarked'
        reports = self.root / 'reports'
        reports.mkdir()

        def vectors(client, texts, model, dimensions, **options):
            """Provide vectors for the test."""

            return [(1., 0.) if i % 2 == 0 else (0., 1.) for i in range(len(texts))]

        with patch('posthoc_watermarking.watermarking.api_client', side_effect=lambda *args: nullcontext(None)), \
                patch('posthoc_watermarking.watermarking.generate_paraphrases',
                      side_effect=lambda client, texts, model, count, **kw: [[text] for text in texts]) as generate, \
                patch('posthoc_watermarking.watermarking.embed_vectors', side_effect=vectors):
            result = self.invoke('embed-many', source, output, '-d', '2', '-c', '1', '-j', '2',
                                 '--seeding', 'positional')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('Processing:', result.output)
            self.assertEqual((output / 'one.txt').read_text(), text)
            self.assertEqual(generate.call_args.kwargs,
                             {'batch': False, 'n_jobs': 2, 'thinking_effort': 'low', 'progress': True,
                              'many_mode': True})
            result = self.invoke('detect-many', output, reports, '-d', '2', '--seeding', 'positional')
            self.assertEqual(result.exit_code, 0, result.output)
        first = (reports / 'one.txt').read_text().split('\n', 1)[1]
        second = (reports / 'two.txt').read_text().split('\n', 1)[1]
        self.assertEqual(first, second)  # The random seed resets for each document.
        self.assertIn('Scored pair count = 1', first)

    def test_input_validation_errors(self):
        """Check that input validation errors."""

        cases = [
            ('unsupported.txt', 'text', 'JSONL line 1'),
            ('malformed.jsonl', '{broken}\n', 'JSONL line 1'),
            ('empty.jsonl', ' \n\n', 'No input documents'),
            ('array.jsonl', '[]\n', 'must contain id'),
            ('missing.jsonl', '{"id":"x"}\n', 'must contain id'),
            ('extra.jsonl', '{"id":"x","text":"x","extra":1}\n', 'must contain id'),
            ('null.jsonl', '{"id":null,"text":"x"}\n', 'must contain id'),
        ]
        for filename, contents, message in cases:
            with self.subTest(filename=filename):
                source = self.root / filename
                source.write_text(contents)
                with patch.object(watermarking, 'detect_text') as callback:
                    result = self.invoke('detect-many', source, self.root / 'out.jsonl')
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(message, result.output)
                callback.assert_not_called()
        empty_directory = self.root / 'empty'
        empty_directory.mkdir()
        result = self.invoke('detect-many', empty_directory, self.root / 'reports')
        self.assertIn('No input documents', result.output)

    def test_bom_blank_lines_unicode_and_integer_ids(self):
        """Check that bom blank lines unicode and integer ids."""

        source = self.root / 'input.jsonl'
        source.write_text('\ufeff\n' + json.dumps({'id': -4, 'text': 'café\ntext'}) + '\n\n')
        output = self.root / 'report.jsonl'
        seen = []

        def callback(input_file, **options):
            """Provide callback for the test."""

            seen.append(input_file.read_text())
            click.echo('résultat')

        with patch.object(watermarking, 'detect_text', callback):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(seen, ['café\ntext'])
        self.assertEqual(self.records(output)[0]['id'], -4)
        self.assertNotIn('report', self.records(output)[0])

    def test_output_type_mismatches_and_same_input(self):
        """Check that output type mismatches and same input."""

        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        directory = self.root / 'directory'
        directory.mkdir()
        (directory / 'one.txt').write_text('One.')
        file_output = self.root / 'file.txt'
        file_output.write_text('keep')
        for source_path, output, message in (
                (source, source, 'Output must be separate'),
                (source, directory, 'must be a file'),
        ):
            with self.subTest(source=source_path, output=output):
                result = self.invoke('detect-many', source_path, output)
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(message, result.output)
        self.assertEqual(file_output.read_text(), 'keep')

    def test_directory_resume_restores_missing_exports(self):
        """Check that directory resume restores missing exports."""

        source = self.root / 'input'
        (source / 'nested').mkdir(parents=True)
        (source / 'nested' / 'one.txt').write_bytes(b'\xef\xbb\xbfFirst.\r\nSecond.')
        for operation, command in (('embed', 'embed_text'), ('detect', 'detect_text')):
            with self.subTest(operation=operation):
                output = self.root / operation
                if operation == 'detect':
                    output.mkdir()
                seen = []

                def callback(input_file, output_file=None, **options):
                    """Provide callback for the test."""

                    seen.append(input_file.read_bytes())
                    if output_file:
                        output_file.write_bytes(input_file.read_bytes())
                    click.echo('Report')
                    return embedding_result() if output_file else detection_result()

                with patch.object(watermarking, command, callback):
                    with patch('posthoc_watermarking.collection.remove_checkpoint',
                               side_effect=KeyboardInterrupt):
                        result = self.invoke(operation + '-many', source, output)
                    self.assertNotEqual(result.exit_code, 0)
                    target = output / 'nested' / 'one.txt'
                    expected = target.read_bytes()
                    target.unlink()
                    result = self.invoke(operation + '-many', source, output, input='y\ny\n')
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertEqual(target.read_bytes(), expected)
                    self.assertEqual(seen, [b'First.\r\nSecond.'])

    def test_document_error_keeps_completed_progress(self):
        """Check that document error keeps completed progress."""

        source = self.write_jsonl([{'id': 'good', 'text': 'Good.'}, {'id': 'bad', 'text': 'Bad.'}])
        output = self.root / 'results.jsonl'

        def callback(input_file, **options):
            """Provide callback for the test."""

            if input_file.read_text() == 'Bad.':
                raise click.ClickException('provider rejected input')
            click.echo('Report')

        with patch.object(watermarking, 'detect_text', callback):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 1)
        self.assertIn('Document bad: provider rejected input', result.output)
        self.assertEqual([row['id'] for row in self.records(output)], ['good'])
        with patch.object(watermarking, 'detect_text',
                          side_effect=lambda **kw: (click.echo('Recovered') or detection_result())) as callback:
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        callback.assert_called_once()
        self.assertEqual([row['id'] for row in self.records(output)], ['good', 'bad'])

    def test_failed_export_is_restored_without_reprocessing(self):
        """Check that failed export is restored without reprocessing."""

        source = self.root / 'input'
        source.mkdir()
        (source / 'one.txt').write_text('Text.')
        output = self.root / 'reports'
        output.mkdir()
        with patch.object(watermarking, 'detect_text',
                          side_effect=lambda **kw: (click.echo('Report') or detection_result())) as callback:
            with patch('posthoc_watermarking.documents.atomic_text', side_effect=OSError('disk full')):
                result = self.invoke('detect-many', source, output)
            self.assertIn('disk full', result.output)
            self.assertEqual(result.exit_code, 1)
            result = self.invoke('detect-many', source, output)
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_called_once()
        self.assertIn('Mean score = 0.500000', (output / 'one.txt').read_text())

    def test_unreadable_input_and_corrupt_checkpoint(self):
        """Check that unreadable input and corrupt checkpoint."""

        source = self.root / 'bad.jsonl'
        source.write_bytes(b'\xff')
        output = self.root / 'results.jsonl'
        result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 1)
        self.assertNotIn('Traceback', result.output)
        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        state = output.with_name('.~' + output.name + '.detect-batch.sqlite3')
        state.write_bytes(b'not a database')
        result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 1)
        self.assertIn('not a database', result.output)

    def test_resume_rejects_symlink_escape(self):
        """Check that resume rejects symlink escape."""

        source = self.root / 'input'
        (source / 'nested').mkdir(parents=True)
        (source / 'nested' / 'one.txt').write_text('Text.')
        output = self.root / 'reports'
        output.mkdir()
        with patch.object(watermarking, 'detect_text',
                          side_effect=lambda **kw: (click.echo('Report') or detection_result())) as callback:
            with patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
                result = self.invoke('detect-many', source, output)
            self.assertNotEqual(result.exit_code, 0)
            (output / 'nested' / 'one.txt').unlink()
            (output / 'nested').rmdir()
            outside = self.root / 'outside'
            outside.mkdir()
            (output / 'nested').symlink_to(outside, target_is_directory=True)
            result = self.invoke('detect-many', source, output)
            self.assertEqual(result.exit_code, 1)
            self.assertIn('escapes the output directory', result.output)
            callback.assert_called_once()
            self.assertEqual(list(outside.iterdir()), [])

    def test_success_removes_checkpoints_for_both_commands_and_input_types(self):
        """Check that success removes checkpoints for both commands and input types."""

        directory = self.root / 'texts'
        directory.mkdir()
        (directory / 'one.txt').write_text('Text.')
        jsonl = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        for operation, command in (('embed', 'embed_text'), ('detect', 'detect_text')):
            for source in (directory, jsonl):
                with self.subTest(operation=operation, source=source):
                    output = self.root / (operation + ('-files' if source.is_dir() else '.jsonl'))
                    if operation == 'detect' and source.is_dir():
                        output.mkdir()
                    state = (output / f'.~{operation}-batch.sqlite3' if source.is_dir()
                             else output.with_name(f'.~{output.name}.{operation}-batch.sqlite3'))

                    def callback(input_file, output_file=None, **options):
                        """Provide callback for the test."""

                        self.assertTrue(state.exists())
                        if output_file:
                            output_file.write_text('Rewritten.')
                        click.echo('Report')
                        return embedding_result() if output_file else detection_result()

                    with patch.object(watermarking, command, callback):
                        result = self.invoke(operation + '-many', source, output)
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertFalse(state.exists())
                    self.assertEqual(list(state.parent.glob(state.name + '*')), [])
                    self.assertTrue(output.exists())

    def test_interruption_keeps_prefixed_checkpoint_and_resume_removes_it(self):
        """Check that interruption keeps prefixed checkpoint and resume removes it."""

        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        state = output.with_name('.~results.jsonl.detect-batch.sqlite3')
        with patch.object(watermarking, 'detect_text', side_effect=KeyboardInterrupt):
            result = self.invoke('detect-many', source, output)
        self.assertNotEqual(result.exit_code, 0)
        self.assertTrue(state.exists())
        with patch.object(watermarking, 'detect_text', side_effect=lambda **kw: (click.echo('Report') or detection_result())):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertFalse(state.exists())

    def test_checkpoint_cleanup_removes_sqlite_auxiliary_files(self):
        """Check that checkpoint cleanup removes sqlite auxiliary files."""

        from posthoc_watermarking.checkpoints import remove_checkpoint
        state = self.root / '.~checkpoint.sqlite3'
        files = [Path(str(state) + suffix) for suffix in ('', '-journal', '-wal', '-shm')]
        for path in files:
            path.write_text('temporary')
        remove_checkpoint(state)
        remove_checkpoint(state)  # Missing auxiliary files are harmless.
        self.assertTrue(all(not path.exists() for path in files))

    def test_existing_batch_outputs_prompt_or_accept_yes(self):
        """Check that existing batch outputs prompt or accept yes."""

        source_directory = self.root / 'input'
        source_directory.mkdir()
        (source_directory / 'one.txt').write_text('Text.')
        source_jsonl = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        for operation, command in (('embed', 'embed_text'), ('detect', 'detect_text')):
            for source in (source_directory, source_jsonl):
                for flag, reply in (([], 'y\ny\n'), (['-y'], None), (['--yes'], None)):
                    with self.subTest(operation=operation, source=source, flag=flag):
                        name = f'{operation}-{source.stem}-{len(flag)}-{flag[-1] if flag else 'prompt'}'
                        output = self.root / (name if source.is_dir() else name + '.jsonl')
                        if source.is_dir():
                            output.mkdir()
                            target = output / 'one.txt'
                            unrelated = output / 'unrelated.txt'
                            unrelated.write_text('keep')
                        else:
                            target = output
                        target.write_text('old')

                        def callback(input_file, output_file=None, **options):
                            """Provide callback for the test."""

                            if output_file:
                                output_file.write_text('New.')
                            click.echo('New report')
                            return embedding_result() if output_file else detection_result()

                        with patch.object(watermarking, command, callback) as callback:
                            result = self.invoke(operation + '-many', source, output, *flag, input=reply)
                        self.assertEqual(result.exit_code, 0, result.output)
                        self.assertNotEqual(target.read_text(), 'old')
                        if flag:
                            self.assertNotIn('Overwrite', result.output)
                        if source.is_dir():
                            self.assertEqual(unrelated.read_text(), 'keep')

    def test_declining_batch_overwrite_leaves_outputs_and_skips_api(self):
        """Check that declining batch overwrite leaves outputs and skips api."""

        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'output.jsonl'
        output.write_text('old')
        with patch.object(watermarking, 'detect_text') as callback:
            result = self.invoke('detect-many', source, output, input='n\n')
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(output.read_text(), 'old')
        callback.assert_not_called()

    def test_yes_restarts_changed_checkpoint_but_resumes_matching_checkpoint(self):
        """Check that yes restarts changed checkpoint but resumes matching checkpoint."""

        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        for extra, reply in ((['-y'], None), ([], 'y\n')):
            with patch.object(watermarking, 'detect_text',
                              side_effect=lambda **kw: (click.echo('Old report') or detection_result())):
                with patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
                    result = self.invoke('detect-many', source, output, '-y')
                self.assertNotEqual(result.exit_code, 0)
            with patch.object(watermarking, 'detect_text',
                              side_effect=lambda **kw: (click.echo('New report') or detection_result())) as callback:
                result = self.invoke('detect-many', source, output, '--seed', '99', *extra, input=reply)
                self.assertEqual(result.exit_code, 0, result.output)
                callback.assert_called_once()
                self.assertEqual(self.records(output)[0]['mean_score'], .5)
        with patch.object(watermarking, 'detect_text',
                          side_effect=lambda **kw: (click.echo('Finished report') or detection_result())):
            with patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
                self.invoke('detect-many', source, output, '-y')
        with patch.object(watermarking, 'detect_text') as callback:
            result = self.invoke('detect-many', source, output, '-y')
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_not_called()

    def test_batch_yes_protects_key_file(self):
        """Check that batch yes protects key file."""

        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'key.jsonl'
        output.write_text('credential')
        result = self.invoke('detect-many', source, output, '-k', str(output), '-y')
        self.assertEqual(result.exit_code, 1)
        self.assertIn('distinct from input and API key', result.output)
        self.assertEqual(output.read_text(), 'credential')

    def test_detection_summary_counts_rejections_and_unavailable_tests(self):
        """Check that detection summary counts rejections and unavailable tests."""

        from posthoc_watermarking.reporting import report_detection
        source = self.write_jsonl([{'id': key, 'text': key} for key in ('positive', 'negative', 'zero', 'unscored')])
        output = self.root / 'results.jsonl'

        def callback(input_file, scoring, seed, alpha, **options):
            """Provide callback for the test."""

            text = input_file.read_text()
            if text == 'unscored':
                click.echo('No complete sentence pairs to score.')
                return None
            scores, null_sd = {'positive': ([1, 1], .1), 'negative': ([-1, -1], .1),
                               'zero': ([0, 0], 0)}[text]
            return report_detection(scores, null_sd, scoring, seed, alpha)

        with patch.object(watermarking, 'detect_text', callback):
            result = self.invoke('detect-many', source, output, '--seeding', 'positional')
        self.assertEqual(result.exit_code, 0, result.output)
        summary = result.output.split('Detection summary')[1]
        for line in ('Documents processed = 4', 'Documents with scores = 3',
                     'Documents with estimable tests = 2', 'Documents without an estimable test = 2',
                     'Total scored pair count = 6', 'Null hypotheses rejected = 2/2 (100.0%)',
                     'Null hypotheses not rejected = 0'):
            self.assertIn(line, summary)
        # These are per-document means [-1, 0, 1], rather than concatenated scores.
        score_row = next(line for line in summary.splitlines() if line.startswith('Mean score'))
        self.assertEqual([float(value) for value in score_row.split()[2:]], [0, 1, 0, -1, 1])
        absolute_row = next(line for line in summary.splitlines() if line.startswith('Absolute z-score'))
        values = [float(value) for value in absolute_row.split()[2:]]
        self.assertAlmostEqual(values[0], 2 ** .5 / .1, places=4)
        self.assertAlmostEqual(values[2], values[0])
        self.assertEqual(len(self.records(output)), 4)
        self.assertTrue(all('report' not in row and 'p_value' in row for row in self.records(output)))

    def test_resumed_detection_summary_includes_previously_completed_documents(self):
        """Check that resumed detection summary includes previously completed documents."""

        from posthoc_watermarking.reporting import report_detection
        source = self.write_jsonl([{'id': 'first', 'text': 'first'}, {'id': 'second', 'text': 'second'}])
        output = self.root / 'results.jsonl'

        def first_run(input_file, scoring, seed, alpha, **options):
            """Provide first run for the test."""

            if input_file.read_text() == 'second':
                raise KeyboardInterrupt()
            return report_detection([1, 1], .1, scoring, seed, alpha)

        with patch.object(watermarking, 'detect_text', first_run):
            result = self.invoke('detect-many', source, output)
        self.assertNotEqual(result.exit_code, 0)

        def second_run(scoring, seed, alpha, **options):
            """Provide second run for the test."""

            return report_detection([-1, -1], .1, scoring, seed, alpha)

        with patch.object(watermarking, 'detect_text', side_effect=second_run) as callback:
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        callback.assert_called_once()
        self.assertIn('Null hypotheses rejected = 2/2 (100.0%)', result.output)
        self.assertIn('Documents processed = 2', result.output)

    def test_summary_without_estimable_tests(self):
        """Check that summary without estimable tests."""

        import io
        from contextlib import redirect_stdout
        from posthoc_watermarking.summaries import report_detection_summary
        stream = io.StringIO()
        with redirect_stdout(stream):
            report_detection_summary([None, None], 'ordinary', .05)
        self.assertIn('Null hypotheses rejected = 0/0 (n/a)', stream.getvalue())
        self.assertIn('Documents without an estimable test = 2', stream.getvalue())
        self.assertNotIn('Per-document statistics', stream.getvalue())

    def test_summary_rejection_uses_unrounded_p_values(self):
        """Check that summary rejection uses unrounded p values."""

        source = self.write_jsonl([{'id': key, 'text': key} for key in ('below', 'above')])
        output = self.root / 'results.jsonl'

        def callback(input_file, alpha, **options):
            """Provide callback for the test."""

            p_value = alpha - 1e-10 if input_file.read_text() == 'below' else alpha + 1e-10
            click.echo('A deliberately incomplete human-readable report')
            return {'count': 1, 'mean_score': .1, 'z_score': 2.326347874,
                    'p_value': p_value, 'rejected': p_value <= alpha}

        with patch.object(watermarking, 'detect_text', callback):
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('Null hypotheses rejected = 1/2 (50.0%)', result.output)

    def test_jsonl_is_structured_and_written_before_rendering(self):
        """Check that jsonl is structured and written before rendering."""

        source = self.write_jsonl([{'id': 'document-é', 'text': 'Text.'}])
        output = self.root / 'result.jsonl'
        statistics = detection_statistics([.123456789012345, .3], .5, 'contrastive', 42, .01, True)

        def render_after_write(result):
            """Provide render after write for the test."""

            saved = self.records(output)[0]
            self.assertEqual(saved['id'], 'document-é')
            self.assertEqual(saved['mean_score'], statistics['mean_score'])
            self.assertEqual(saved['p_value'], statistics['p_value'])
            self.assertIs(saved['rejected'], statistics['rejected'])
            self.assertIs(saved['unpaired_sentence_excluded'], True)
            self.assertNotIn('report', saved)
            return render_detection(result)

        with patch.object(watermarking, 'detect_text', return_value=statistics) as callback, \
                patch('posthoc_watermarking.summaries.render_detection', side_effect=render_after_write):
            result = self.invoke('detect-many', source, output, '--seeding', 'positional')
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIs(callback.call_args.kwargs['render'], False)
        self.assertIn('ID = "document-é"\n' + render_detection(statistics), result.output)

    def test_real_detection_jsonl_handles_no_pairs_and_zero_variance(self):
        """Check that real detection jsonl handles no pairs and zero variance."""

        source = self.write_jsonl([
            {'id': 'short', 'text': 'Only one sentence.'},
            {'id': 'zero', 'text': 'The cat sleeps. The dog runs.'},
        ])
        output = self.root / 'result.jsonl'
        with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                patch.object(watermarking, 'embed_vectors', return_value=[(1., 0.), (1., 0.)]):
            result = self.invoke('detect-many', source, output, '-d', '2', '--scoring', 'contrastive',
                                 '--seeding', 'positional')
        self.assertEqual(result.exit_code, 0, result.output)
        short, zero = self.records(output)
        self.assertEqual(short['count'], 0)
        self.assertIsNone(short['mean_score'])
        self.assertIs(short['unpaired_sentence_excluded'], True)
        self.assertEqual(zero['count'], 1)
        self.assertEqual(zero['null_mean_sd'], 0.)
        self.assertIsNone(zero['p_value'])
        self.assertIsNone(zero['rejected'])
        self.assertEqual(zero['dimensions'], 2)
        self.assertEqual(zero['language'], 'en')
        self.assertIn('zero null variance', result.output)
        self.assertIn('Documents without an estimable test = 2', result.output)

    def test_detection_checkpoint_contains_structured_data_and_restores_jsonl(self):
        """Check that detection checkpoint contains structured data and restores jsonl."""

        source = self.write_jsonl([{'id': 5, 'text': 'Text.'}])
        output = self.root / 'result.jsonl'
        statistics = detection_statistics([.123456789, .4], .5, 'contrastive', 42, .01)
        with patch.object(watermarking, 'detect_text', return_value=statistics), \
                patch('posthoc_watermarking.collection.remove_checkpoint', side_effect=KeyboardInterrupt):
            result = self.invoke('detect-many', source, output)
        self.assertNotEqual(result.exit_code, 0)
        expected = self.records(output)
        state = output.with_name('.~result.jsonl.detect-batch.sqlite3')
        with sqlite3.connect(state) as db:
            report, saved = db.execute('SELECT report, statistics FROM results').fetchone()
            self.assertEqual(report, '')
            self.assertEqual(json.loads(saved)['p_value'], statistics['p_value'])
        output.write_text('broken JSON')
        with patch.object(watermarking, 'detect_text') as callback:
            result = self.invoke('detect-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        callback.assert_not_called()
        self.assertEqual(self.records(output), expected)

    def test_embedding_summary_covers_both_tests_and_unscored_documents(self):
        """Check that embedding summary covers both tests and unscored documents."""

        from posthoc_watermarking.reporting import report_embedding
        from posthoc_watermarking.scoring import Selection
        source = self.write_jsonl([{'id': key, 'text': key} for key in ('strong', 'weak', 'short')])
        output = self.root / 'watermarked.jsonl'

        def callback(input_file, output_file, scoring, seed, alpha, **options):
            """Provide callback for the test."""

            key = input_file.read_text()
            output_file.write_text('Rewritten ' + key)
            original, rewritten = {'strong': ([-.1, -.2, -.3], [1., 1.1, 1.2]),
                                   'weak': ([.1], [.1]), 'short': ([], [])}[key]
            selection = Selection('Contrast pair / contrastive', [], original, rewritten, .1, .1)
            return report_embedding(selection, key == 'short', scoring, seed, alpha)

        with patch.object(watermarking, 'embed_text', callback):
            result = self.invoke('embed-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        summary = result.output.split('Embedding summary')[1]
        paired, blind = summary.split('Blind detection summary')
        self.assertIn('Paired improvement summary', paired)
        self.assertIn('Documents processed = 3', summary)
        self.assertIn('Documents with an unpaired sentence copied = 1', summary)
        self.assertIn('Total scored pair count = 4', blind)
        self.assertIn('Null hypotheses rejected = 1/2 (50.0%)', blind)
        self.assertIn('Null hypotheses rejected = 1/1 (100.0%)', paired)
        self.assertIn('Documents without an estimable test = 2', paired)
        for label in ('Original mean', 'Rewrite mean', 'Mean delta', 'Paired effect', 'Paired p-value'):
            self.assertIn(label, paired)
        self.assertTrue(all(set(row) == {'id', 'text'} for row in self.records(output)))

    def test_embedding_summary_includes_resumed_results(self):
        """Check that embedding summary includes resumed results."""

        from posthoc_watermarking.reporting import report_embedding
        from posthoc_watermarking.scoring import Selection
        source = self.write_jsonl([{'id': key, 'text': key} for key in ('first', 'second')])
        output = self.root / 'watermarked.jsonl'
        fail = True

        def callback(input_file, output_file, scoring, seed, alpha, **options):
            """Provide callback for the test."""

            if fail and input_file.read_text() == 'second':
                raise KeyboardInterrupt()
            output_file.write_text('Rewritten.')
            selection = Selection('Contrast pair / contrastive', [], [-.1, -.2, -.3], [1., 1.1, 1.2], .1, .1)
            return report_embedding(selection, False, scoring, seed, alpha)

        with patch.object(watermarking, 'embed_text', callback):
            result = self.invoke('embed-many', source, output)
        self.assertNotEqual(result.exit_code, 0)
        fail = False
        with patch.object(watermarking, 'embed_text', side_effect=callback) as processor:
            result = self.invoke('embed-many', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        processor.assert_called_once()
        summary = result.output.split('Embedding summary')[1]
        self.assertEqual(summary.count('Null hypotheses rejected = 2/2 (100.0%)'), 2)
        self.assertIn('Total scored pair count = 6', summary)

    def test_embedding_summary_with_no_complete_pairs(self):
        """Check that embedding summary with no complete pairs."""

        source = self.root / 'texts'
        source.mkdir()
        (source / 'one.txt').write_text('Only one sentence.')
        output = self.root / 'watermarked'
        result = self.invoke('embed-many', source, output, '--seeding', 'positional')
        self.assertEqual(result.exit_code, 0, result.output)
        summary = result.output.split('Embedding summary')[1]
        self.assertIn('Documents with an unpaired sentence copied = 1', summary)
        self.assertEqual(summary.count('Null hypotheses rejected = 0/0 (n/a)'), 2)
        self.assertEqual((output / 'one.txt').read_text(), 'Only one sentence.')

    def test_resume_or_restart_existing_batch(self):
        """Check that resume or restart existing batch."""

        for operation, command in (('embed', 'embed_text'), ('detect', 'detect_text')):
            for directory in (False, True):
                for reply, expected in (('\n', ['second']), ('y\n', ['second']),
                                        ('n\n', ['first', 'second'])):
                    with self.subTest(operation=operation, directory=directory, reply=reply):
                        root = self.root / f'{operation}-{directory}-{ord(reply[0])}'
                        root.mkdir()
                        if directory:
                            source = root / 'input'
                            source.mkdir()
                            (source / 'first.txt').write_text('first')
                            (source / 'second.txt').write_text('second')
                            output = root / 'output'
                            if operation == 'detect':
                                output.mkdir()
                        else:
                            source = root / 'input.jsonl'
                            source.write_text(''.join(json.dumps({'id': key, 'text': key}) + '\n'
                                                      for key in ('first', 'second')))
                            output = root / 'output.jsonl'

                        def first_run(input_file, output_file=None, **options):
                            """Provide first run for the test."""

                            if input_file.read_text() == 'second':
                                raise KeyboardInterrupt()
                            if output_file:
                                output_file.write_text('Rewritten first')
                            return detection_result() if operation == 'detect' else embedding_result()

                        with patch.object(watermarking, command, first_run):
                            self.assertNotEqual(self.invoke(operation + '-many', source, output, '-j', '1').exit_code, 0)

                        processed = []

                        def complete(input_file, output_file=None, **options):
                            """Provide complete for the test."""

                            processed.append(input_file.read_text())
                            if output_file:
                                output_file.write_text('Rewritten ' + processed[-1])
                            return detection_result() if operation == 'detect' else embedding_result()

                        with patch.object(watermarking, command, side_effect=complete), \
                                patch('posthoc_watermarking.collection.tqdm',
                                      side_effect=lambda items, **kwargs: items) as progress:
                            result = self.invoke(operation + '-many', source, output, '-j', '1', input=reply)
                        self.assertEqual(result.exit_code, 0, result.output)
                        self.assertEqual(processed, expected)
                        self.assertEqual(progress.call_args.kwargs['total'], 2)
                        self.assertEqual(progress.call_args.kwargs['initial'], 2 - len(expected))
                        self.assertEqual(result.output.count('Resume interrupted batch?'), 1)
                        self.assertNotIn('Overwrite', result.output)


if __name__ == '__main__':
    unittest.main()
