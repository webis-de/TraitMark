import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click
from click.testing import CliRunner

from posthoc_watermarking.checkpoints import checkpoint_signature, result_settings, run_with_batch_checkpoint
from posthoc_watermarking.summaries import read_detection_csv, report_collection_summary


class ResultSettingsTests(unittest.TestCase):
    def test_execution_options_do_not_affect_the_signature(self):
        """Parallelism, credentials and caching do not change results, so they must not force a restart."""

        base = {'scoring': 'contrastive', 'seeding': 'fourier', 'seed': 1, 'fourier_bandwidth': .5}
        noisy = {**base, 'n_jobs': 8, 'api_key_file': Path('key'), 'embedding_batch_size': 3, 'no_cache': True,
                 'batch': True, 'cancel': False}
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(result_settings(base), result_settings(noisy))

    def test_unused_method_settings_are_dropped(self):
        """Settings of an unused scoring or seeding method must not split equivalent runs."""

        settings = result_settings({
            'scoring': 'semfield', 'seeding': 'lsh', 'semstamp_bits': 3, 'semstamp_margin': .1, 'lsh_bits': 2,
            'lsh_margin': .1, 'fourier_bandwidth': .5, 'fourier_resamples': 1, 'fourier_mc_method': 'key',
            'max_candidate_sets': 1, 'endpoint_embed': None, 'endpoint': None,
        })
        for key in ('seeding', 'semstamp_bits', 'semstamp_margin', 'lsh_bits', 'lsh_margin', 'fourier_bandwidth',
                    'fourier_resamples', 'fourier_mc_method', 'max_candidate_sets', 'endpoint_embed'):
            self.assertNotIn(key, settings)

    def test_alignment_settings_are_tagged_with_their_calibration(self):
        """Alignment settings are kept, and a narrower drift than the edit budget is recorded."""

        settings = result_settings({'align': True, 'alignment_edits': 6, 'alignment_drift': 2,
                                    'alignment_resamples': 99})
        self.assertEqual(settings['alignment_calibration'], 'edit-search-random-key-v1')
        self.assertEqual(settings['alignment_drift'], 2)
        unaligned = result_settings({'align': False, 'alignment_edits': 6, 'alignment_drift': 2})
        self.assertFalse({'align', 'alignment_edits', 'alignment_drift'} & unaligned.keys())

    def test_endpoint_falls_back_to_the_environment(self):
        """Runs against different default endpoints must not share a checkpoint."""

        with patch.dict(os.environ, {'OPENAI_BASE_URL': 'http://local/v1'}):
            self.assertEqual(result_settings({'endpoint': None})['endpoint'], 'http://local/v1')
            self.assertEqual(result_settings({'endpoint': 'http://other/v1'})['endpoint'], 'http://other/v1')

    def test_signature_changes_with_document_content(self):
        """Changing a document invalidates the checkpoint, but the signature never stores the text itself."""

        first = checkpoint_signature('detect', Path('in'), Path('out'), {}, [('a', 'secret text')])
        second = checkpoint_signature('detect', Path('in'), Path('out'), {}, [('a', 'other text')])
        self.assertNotEqual(first, second)
        self.assertNotIn('secret text', first)
        self.assertEqual(first, checkpoint_signature('detect', Path('in'), Path('out'), {}, [('a', 'secret text')]))

    def test_batch_checkpoint_requires_an_output(self):
        """Check that a single-document batch run without output is rejected."""

        with self.assertRaises(click.UsageError):
            run_with_batch_checkpoint('detect', lambda **_: None, {'input_file': Path('x'), 'output_file': None})


class DetectionCsvTests(unittest.TestCase):
    header = 'id,scoring,alpha,two_sided,count,mean_score,z_score,p_value,rejected\n'

    def read(self, text):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            path.write_text(text)
            return read_detection_csv(path)

    def assert_invalid(self, text, message):
        with self.assertRaises(click.ClickException) as context:
            self.read(text)
        self.assertIn(message, context.exception.format_message())

    def test_valid_rows_and_missing_tests(self):
        """Rows without a p-value have no rejection decision."""

        rows, settings = self.read(self.header + 'a,ordinary,0.01,True,3,0.2,2.5,0.01,True\n'
                                                  'b,ordinary,0.01,True,0,,,,False\n')
        self.assertEqual(settings, ('ordinary', .01, True))
        self.assertEqual(rows[0], {'count': 3, 'score_unit': 'sentence', 'mean_score': .2, 'z_score': 2.5,
                                   'p_value': .01, 'rejected': True})
        self.assertIsNone(rows[1]['p_value'])
        self.assertIsNone(rows[1]['rejected'])

    def test_invalid_files(self):
        """Check that unsupported, empty, mixed and malformed CSVs are rejected."""

        self.assert_invalid('id,count\n1,2\n', 'required columns are missing')
        self.assert_invalid(self.header, 'contains no detection results')
        self.assert_invalid(self.header + 'a,ordinary,0.01,True,3,0.2,2.5,0.01,True\n'
                                          'b,ordinary,0.05,True,3,0.2,2.5,0.01,True\n', 'mixed scoring')
        self.assert_invalid(self.header + 'a,ordinary,0.01,maybe,3,0.2,2.5,0.01,True\n', 'expected True or False')
        self.assert_invalid(self.header + 'a,ordinary,0.01,True,x,0.2,2.5,0.01,True\n', 'Invalid CSV row 2')


class CollectionSummaryTests(unittest.TestCase):
    def summarize(self, statistics, operation, **options):
        runner = CliRunner()
        command = click.Command('summary', callback=lambda: report_collection_summary(statistics, operation, options))
        return runner.invoke(command, []).output

    def test_semstamp_embedding_reports_missing_green_candidates(self):
        """Check the share of positions without a green candidate, and documents without counts."""

        blind = {'count': 2, 'p_value': .5, 'rejected': False, 'mean_score': .5, 'z_score': 0.}
        output = self.summarize([
            {'no_green_candidate_count': 1, 'candidate_position_count': 4, 'blind_detection': blind},
            {'blind_detection': blind},
        ], 'embed', scoring='semstamp', alpha=.01)
        self.assertIn('Positions without a green paraphrase = 1/4 (25.0%)', output)
        self.assertIn('Documents without candidate availability counts = 1', output)
        self.assertIn('Test alternative = one-sided', output)

    def test_lsh_embedding_reports_margin_fallbacks(self):
        """Check the LSH-specific counters of an embedding summary."""

        blind = {'count': 2, 'p_value': .001, 'rejected': True, 'mean_score': .5, 'z_score': 3.,
                 'seeding': 'lsh', 'score_unit': 'adjacent pair'}
        output = self.summarize([{'unpaired_sentence_copied': False, 'paired_comparison': None,
                                  'blind_detection': blind, 'boundary_skipped': 2, 'lsh_margin_fallbacks': 3}],
                                'embed', scoring='contrastive', seeding='lsh', alpha=.01)
        self.assertIn('Candidates skipped to preserve sentence boundaries = 2', output)
        self.assertIn('Original sentences retained because of the LSH margin = 3', output)
        # Seeded scores are dependent, so no paired t-test summary is printed.
        self.assertNotIn('Paired improvement summary', output)
        self.assertIn('Total scored adjacent pair count = 2', output)


if __name__ == '__main__':
    unittest.main()
