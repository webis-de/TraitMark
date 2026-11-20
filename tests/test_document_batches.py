import json
import sqlite3
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click
from click.testing import CliRunner

from posthoc_watermarking.cli import detect, embed, main


class DocumentBatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runner = CliRunner()

    def records(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def write_jsonl(self, records):
        source = self.root / 'input.jsonl'
        source.write_text(''.join(json.dumps(row) + '\n' for row in records))
        return source

    def invoke(self, operation, source, output, *extra, input=None):
        return self.runner.invoke(main, [operation, str(source), '-o', str(output), '--no-batch', *extra], input=input)

    def test_jsonl_resume_and_recover_export(self):
        source = self.write_jsonl([{'id': 1, 'text': 'first\ntext'}, {'id': '1', 'text': 'second café'}])
        output = self.root / 'output.jsonl'
        calls = []

        def rewrite(text_file, output_file, **options):
            text = text_file.read_text()
            calls.append(text)
            if text.startswith('second') and len(calls) == 2:
                raise KeyboardInterrupt()
            output_file.write_text('rewritten ' + text)
            click.echo('Stats')

        with patch.object(embed, 'callback', rewrite):
            result = self.invoke('embed-batch', source, output)
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(self.records(output), [{'id': 1, 'text': 'rewritten first\ntext'}])
            # Simulate a torn export; the checkpoint remains authoritative.
            output.write_text('broken JSON')
            # Simulate interruption just before successful-run cleanup.
            with patch('posthoc_watermarking.document_batches.remove_checkpoint', side_effect=KeyboardInterrupt):
                result = self.invoke('embed-batch', source, output, '-j', '2')
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(calls, ['first\ntext', 'second café', 'second café'])
            self.assertEqual(self.records(output)[1], {'id': '1', 'text': 'rewritten second café'})
            output.unlink()
            result = self.invoke('embed-batch', source, output)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(self.records(output)), 2)

    def test_directory_relative_ids_and_reports(self):
        source = self.root / 'input'
        (source / 'nested').mkdir(parents=True)
        (source / 'nested' / 'one.txt').write_text('One.')
        (source / 'two.TXT').write_text('Two.')
        (source / 'ignored.md').write_text('Ignored')
        output = self.root / 'reports'
        with patch.object(detect, 'callback', lambda **options: click.echo('p-value = 0.01')) as callback:
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        report = (output / 'nested' / 'one.txt').read_text()
        self.assertTrue(report.startswith('ID = "nested/one.txt"\n'))
        self.assertNotIn(str(source), report)
        self.assertTrue((output / 'two.TXT').exists())
        self.assertFalse((output / 'ignored.md').exists())

    def test_detect_jsonl_preserves_input_id(self):
        source = self.write_jsonl([{'id': 'my-document', 'text': 'Some text.'}])
        output = self.root / 'report.jsonl'
        with patch.object(detect, 'callback', lambda **options: click.echo('Detection report')):
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        row = self.records(output)[0]
        self.assertEqual(row['id'], 'my-document')
        self.assertIn('ID = "my-document"', row['report'])

    def test_invalid_jsonl_rejected_before_processing(self):
        for records in ([{'id':'x','text':'a'}, {'id':'x','text':'b'}],
                        [{'id':True,'text':'a'}], [{'id':'x','text':12}]):
            source = self.write_jsonl(records)
            with patch.object(detect, 'callback') as callback:
                result = self.invoke('detect-batch', source, self.root / 'results.jsonl')
                self.assertNotEqual(result.exit_code, 0)
                callback.assert_not_called()

    def test_changed_input_and_settings_rejected(self):
        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        with patch.object(detect, 'callback', lambda **options: click.echo('Report')):
            with patch('posthoc_watermarking.document_batches.remove_checkpoint', side_effect=KeyboardInterrupt):
                self.assertNotEqual(self.invoke('detect-batch', source, output).exit_code, 0)
            result = self.invoke('detect-batch', source, output, '--seed', '99')
            self.assertIn('Input or settings changed', result.output)
            source.write_text('{"id":"x","text":"Changed."}\n')
            result = self.invoke('detect-batch', source, output)
            self.assertIn('Input or settings changed', result.output)

    def test_existing_outputs_and_nested_output_rejected(self):
        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        output.write_text('keep this')
        result = self.invoke('detect-batch', source, output)
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(output.read_text(), 'keep this')
        source = self.root / 'directory'
        source.mkdir()
        (source / 'a.txt').write_text('Text.')
        result = self.invoke('embed-batch', source, source / 'output')
        self.assertNotEqual(result.exit_code, 0)

    def test_checkpoint_locked_during_processing(self):
        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        state = output.with_name('.~' + output.name + '.detect-batch.sqlite3')
        def callback(**options):
            with sqlite3.connect(state, timeout=0) as db:
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute('SELECT * FROM metadata').fetchall()
            click.echo('Report')
        with patch.object(detect, 'callback', callback):
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 0, result.output)

    def test_real_embed_and_detect_callbacks(self):
        source = self.root / 'texts'
        source.mkdir()
        text = 'The cat sleeps. The dog runs.'
        for name in ('one.txt', 'two.txt'):
            (source / name).write_text(text)
        output = self.root / 'watermarked'
        reports = self.root / 'reports'
        def vectors(client, texts, model, dimensions, **options):
            return [(1., 0.) if i % 2 == 0 else (0., 1.) for i in range(len(texts))]
        with patch('posthoc_watermarking.cli.api_client', side_effect=lambda *args: nullcontext(None)), \
             patch('posthoc_watermarking.cli.generate_paraphrases',
                   side_effect=lambda client, texts, model, count, **kw: [[text] for text in texts]) as generate, \
             patch('posthoc_watermarking.cli.embed_vectors', side_effect=vectors):
            result = self.invoke('embed-batch', source, output, '-d', '2', '-c', '1', '-j', '2')
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual((output / 'one.txt').read_text(), text)
            self.assertEqual(generate.call_args.kwargs, {'no_batch': True, 'n_jobs': 2})
            result = self.invoke('detect-batch', output, reports, '-d', '2')
            self.assertEqual(result.exit_code, 0, result.output)
        first = (reports / 'one.txt').read_text().split('\n', 1)[1]
        second = (reports / 'two.txt').read_text().split('\n', 1)[1]
        self.assertEqual(first, second)  # The random seed resets for each document.
        self.assertIn('Scored pair count = 1', first)

    def test_input_validation_errors(self):
        cases = [
            ('unsupported.txt', 'text', 'Input must be a directory'),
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
                with patch.object(detect, 'callback') as callback:
                    result = self.invoke('detect-batch', source, self.root / 'out.jsonl')
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(message, result.output)
                callback.assert_not_called()
        empty_directory = self.root / 'empty'
        empty_directory.mkdir()
        result = self.invoke('detect-batch', empty_directory, self.root / 'reports')
        self.assertIn('No input documents', result.output)

    def test_bom_blank_lines_unicode_and_integer_ids(self):
        source = self.root / 'input.jsonl'
        source.write_text('\ufeff\n' + json.dumps({'id': -4, 'text': 'café\ntext'}) + '\n\n')
        output = self.root / 'report.jsonl'
        seen = []
        def callback(text_file, **options):
            seen.append(text_file.read_text())
            click.echo('résultat')
        with patch.object(detect, 'callback', callback):
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(seen, ['café\ntext'])
        self.assertEqual(self.records(output)[0]['id'], -4)
        self.assertIn('résultat', self.records(output)[0]['report'])

    def test_output_type_mismatches_and_same_input(self):
        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        directory = self.root / 'directory'
        directory.mkdir()
        (directory / 'one.txt').write_text('One.')
        file_output = self.root / 'file.txt'
        file_output.write_text('keep')
        for source_path, output, message in (
            (source, source, 'Output must be separate'),
            (source, self.root / 'out.txt', 'requires an output JSONL'),
            (source, directory, 'requires an output JSONL'),
            (directory, file_output, 'requires an output directory'),
        ):
            with self.subTest(source=source_path, output=output):
                result = self.invoke('detect-batch', source_path, output)
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(message, result.output)
        self.assertEqual(file_output.read_text(), 'keep')

    def test_directory_resume_restores_missing_exports(self):
        source = self.root / 'input'
        (source / 'nested').mkdir(parents=True)
        (source / 'nested' / 'one.txt').write_bytes(b'\xef\xbb\xbfFirst.\r\nSecond.')
        for operation, command in (('embed', embed), ('detect', detect)):
            with self.subTest(operation=operation):
                output = self.root / operation
                seen = []
                def callback(text_file, output_file=None, **options):
                    seen.append(text_file.read_bytes())
                    if output_file:
                        output_file.write_bytes(text_file.read_bytes())
                    click.echo('Report')
                with patch.object(command, 'callback', callback):
                    with patch('posthoc_watermarking.document_batches.remove_checkpoint', side_effect=KeyboardInterrupt):
                        result = self.invoke(operation + '-batch', source, output)
                    self.assertNotEqual(result.exit_code, 0)
                    target = output / 'nested' / 'one.txt'
                    expected = target.read_bytes()
                    target.unlink()
                    result = self.invoke(operation + '-batch', source, output)
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertEqual(target.read_bytes(), expected)
                    self.assertEqual(seen, [b'First.\r\nSecond.'])

    def test_document_error_keeps_completed_progress(self):
        source = self.write_jsonl([{'id': 'good', 'text': 'Good.'}, {'id': 'bad', 'text': 'Bad.'}])
        output = self.root / 'results.jsonl'
        def callback(text_file, **options):
            if text_file.read_text() == 'Bad.':
                raise click.ClickException('provider rejected input')
            click.echo('Report')
        with patch.object(detect, 'callback', callback):
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 1)
        self.assertIn('Document bad: provider rejected input', result.output)
        self.assertEqual([row['id'] for row in self.records(output)], ['good'])
        with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('Recovered')) as callback:
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        callback.assert_called_once()
        self.assertEqual([row['id'] for row in self.records(output)], ['good', 'bad'])

    def test_failed_export_is_restored_without_reprocessing(self):
        source = self.root / 'input'
        source.mkdir()
        (source / 'one.txt').write_text('Text.')
        output = self.root / 'reports'
        with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('Report')) as callback:
            with patch('posthoc_watermarking.document_batches.atomic_text', side_effect=OSError('disk full')):
                result = self.invoke('detect-batch', source, output)
            self.assertIn('disk full', result.output)
            self.assertEqual(result.exit_code, 1)
            result = self.invoke('detect-batch', source, output)
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_called_once()
        self.assertIn('Report', (output / 'one.txt').read_text())

    def test_unreadable_input_and_corrupt_checkpoint(self):
        source = self.root / 'bad.jsonl'
        source.write_bytes(b'\xff')
        output = self.root / 'results.jsonl'
        result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 1)
        self.assertNotIn('Traceback', result.output)
        source = self.write_jsonl([{'id': 'x', 'text': 'Text.'}])
        state = output.with_name('.~' + output.name + '.detect-batch.sqlite3')
        state.write_bytes(b'not a database')
        result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 1)
        self.assertIn('not a database', result.output)

    def test_resume_rejects_symlink_escape(self):
        source = self.root / 'input'
        (source / 'nested').mkdir(parents=True)
        (source / 'nested' / 'one.txt').write_text('Text.')
        output = self.root / 'reports'
        with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('Report')) as callback:
            with patch('posthoc_watermarking.document_batches.remove_checkpoint', side_effect=KeyboardInterrupt):
                result = self.invoke('detect-batch', source, output)
            self.assertNotEqual(result.exit_code, 0)
            (output / 'nested' / 'one.txt').unlink()
            (output / 'nested').rmdir()
            outside = self.root / 'outside'
            outside.mkdir()
            (output / 'nested').symlink_to(outside, target_is_directory=True)
            result = self.invoke('detect-batch', source, output)
            self.assertEqual(result.exit_code, 1)
            self.assertIn('escapes the output directory', result.output)
            callback.assert_called_once()
            self.assertEqual(list(outside.iterdir()), [])

    def test_success_removes_checkpoints_for_both_commands_and_input_types(self):
        directory = self.root / 'texts'
        directory.mkdir()
        (directory / 'one.txt').write_text('Text.')
        jsonl = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        for operation, command in (('embed', embed), ('detect', detect)):
            for source in (directory, jsonl):
                with self.subTest(operation=operation, source=source):
                    output = self.root / (operation + ('-files' if source.is_dir() else '.jsonl'))
                    state = (output / f'.~{operation}-batch.sqlite3' if source.is_dir()
                             else output.with_name(f'.~{output.name}.{operation}-batch.sqlite3'))
                    def callback(text_file, output_file=None, **options):
                        self.assertTrue(state.exists())
                        if output_file:
                            output_file.write_text('Rewritten.')
                        click.echo('Report')
                    with patch.object(command, 'callback', callback):
                        result = self.invoke(operation + '-batch', source, output)
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertFalse(state.exists())
                    self.assertEqual(list(state.parent.glob(state.name + '*')), [])
                    self.assertTrue(output.exists())

    def test_interruption_keeps_prefixed_checkpoint_and_resume_removes_it(self):
        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        state = output.with_name('.~results.jsonl.detect-batch.sqlite3')
        with patch.object(detect, 'callback', side_effect=KeyboardInterrupt):
            result = self.invoke('detect-batch', source, output)
        self.assertNotEqual(result.exit_code, 0)
        self.assertTrue(state.exists())
        with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('Report')):
            result = self.invoke('detect-batch', source, output)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertFalse(state.exists())

    def test_checkpoint_cleanup_removes_sqlite_auxiliary_files(self):
        from posthoc_watermarking.document_batches import remove_checkpoint
        state = self.root / '.~checkpoint.sqlite3'
        files = [Path(str(state) + suffix) for suffix in ('', '-journal', '-wal', '-shm')]
        for path in files:
            path.write_text('temporary')
        remove_checkpoint(state)
        remove_checkpoint(state)  # Missing auxiliary files are harmless.
        self.assertTrue(all(not path.exists() for path in files))

    def test_existing_batch_outputs_prompt_or_accept_yes(self):
        source_directory = self.root / 'input'
        source_directory.mkdir()
        (source_directory / 'one.txt').write_text('Text.')
        source_jsonl = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        for operation, command in (('embed', embed), ('detect', detect)):
            for source in (source_directory, source_jsonl):
                for flag, reply in (([], 'y\n'), (['-y'], None), (['--yes'], None)):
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
                        def callback(text_file, output_file=None, **options):
                            if output_file:
                                output_file.write_text('New.')
                            click.echo('New report')
                        with patch.object(command, 'callback', callback) as callback:
                            result = self.invoke(operation + '-batch', source, output, *flag, input=reply)
                        self.assertEqual(result.exit_code, 0, result.output)
                        self.assertNotEqual(target.read_text(), 'old')
                        if flag:
                            self.assertNotIn('Overwrite', result.output)
                        if source.is_dir():
                            self.assertEqual(unrelated.read_text(), 'keep')

    def test_declining_batch_overwrite_leaves_outputs_and_skips_api(self):
        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'output.jsonl'
        output.write_text('old')
        with patch.object(detect, 'callback') as callback:
            result = self.invoke('detect-batch', source, output, input='n\n')
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(output.read_text(), 'old')
        callback.assert_not_called()

    def test_yes_restarts_changed_checkpoint_but_resumes_matching_checkpoint(self):
        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'results.jsonl'
        for extra, reply in ((['-y'], None), ([], 'y\n')):
            with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('Old report')):
                with patch('posthoc_watermarking.document_batches.remove_checkpoint', side_effect=KeyboardInterrupt):
                    result = self.invoke('detect-batch', source, output, '-y')
                self.assertNotEqual(result.exit_code, 0)
            with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('New report')) as callback:
                result = self.invoke('detect-batch', source, output, '--seed', '99', *extra, input=reply)
                self.assertEqual(result.exit_code, 0, result.output)
                callback.assert_called_once()
                self.assertIn('New report', self.records(output)[0]['report'])
        with patch.object(detect, 'callback', side_effect=lambda **kw: click.echo('Finished report')):
            with patch('posthoc_watermarking.document_batches.remove_checkpoint', side_effect=KeyboardInterrupt):
                self.invoke('detect-batch', source, output, '-y')
        with patch.object(detect, 'callback') as callback:
            result = self.invoke('detect-batch', source, output, '-y')
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_not_called()

    def test_batch_yes_protects_key_file(self):
        source = self.write_jsonl([{'id': 'one', 'text': 'Text.'}])
        output = self.root / 'key.jsonl'
        output.write_text('credential')
        result = self.invoke('detect-batch', source, output, '-k', str(output), '-y')
        self.assertEqual(result.exit_code, 1)
        self.assertIn('distinct from input and API key', result.output)
        self.assertEqual(output.read_text(), 'credential')


if __name__ == '__main__':
    unittest.main()
