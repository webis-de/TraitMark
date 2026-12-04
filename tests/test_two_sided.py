import io
import csv
import json
import math
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pysbd
from click.testing import CliRunner
from scipy.stats import norm

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli as c
from posthoc_watermarking import reporting
from posthoc_watermarking import rewrites
from posthoc_watermarking import scoring
from posthoc_watermarking.detection import detection_statistics, render_detection


class TwoSidedTests(unittest.TestCase):
    def spans(self, text):
        """Provide spans for the test."""

        return rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)

    def test_two_sided_p_values_are_symmetric_and_match_normal_reference(self):
        """Check that two sided p values are symmetric and match normal reference."""

        for z in (-8., -2.576, -1., 0., 1., 2.576, 8.):
            result = detection_statistics([z], 1., 'ordinary', 42, .01, one_sided=False)
            self.assertAlmostEqual(result['p_value'], 2 * norm.sf(abs(z)))
            self.assertEqual(result['z_score'], z)
            self.assertEqual(result['rejected'], 2 * norm.sf(abs(z)) <= .01)
            self.assertIn('Two-sided p-value', render_detection(result))
        self.assertEqual(detection_statistics([0], 1., 'ordinary', 42, .01, one_sided=False)['p_value'], 1.)
        missing = detection_statistics([], 0., 'contrastive', 42, .01, one_sided=False)
        self.assertTrue(missing['two_sided'])
        self.assertIsNone(missing['p_value'])

    def test_two_sided_statistics_are_default_and_one_sided_remains_explicit(self):
        """Check that two sided statistics are default and one sided remains explicit."""

        for sign in (1, -1):
            scores = [sign * .3, sign * .5]
            default = detection_statistics(scores, .2, 'ordinary', 42, .01)
            self.assertTrue(default['two_sided'])
            self.assertAlmostEqual(default['p_value'], 2 * norm.sf(abs(default['z_score'])))
            one_sided = detection_statistics(scores, .2, 'ordinary', 42, .01, one_sided=True)
            self.assertFalse(one_sided['two_sided'])
            self.assertAlmostEqual(one_sided['p_value'], norm.sf(one_sided['z_score']))
            self.assertEqual(one_sided['rejected'], sign > 0)

    def test_one_sided_power_uses_full_alpha(self):
        """Check that one sided power uses full alpha."""

        with patch.object(reporting, 'normal_sample_size_one_tail', return_value=10.) as estimate, \
             redirect_stdout(io.StringIO()) as output:
            reporting.report_detection_power([.1, .2, .3], .5, 2, .01, one_sided=True)
        self.assertIn('one-sided z-test', output.getvalue())
        self.assertEqual(estimate.call_count, 4)
        self.assertAlmostEqual(estimate.call_args.kwargs['alpha'], .01)

    def test_negative_selection_and_boundary_filtering_preserve_input_candidates(self):
        """Check that negative selection and boundary filtering preserve input candidates."""

        text = 'Original.'
        candidates = [['Bad. Extra.', 'Negative.', 'Positive.']]
        vectors = [(1., 0.), (-.9, math.sqrt(.19)), (.1, math.sqrt(.99))]
        embedded = [scoring.Sentence((0., 1.), vectors.copy(), (1., 0.))]
        rendered, selection = watermarking.choose_rewrites(text, self.spans(text), embedded, candidates,
                                                 'ordinary', 2, 'en', one_sided=False)
        self.assertEqual(rendered, 'Negative.')
        self.assertAlmostEqual(selection.rewritten_scores[0], -.9)
        self.assertEqual(selection.original_scores, [0.])
        self.assertEqual(candidates, [['Bad. Extra.', 'Negative.', 'Positive.']])
        self.assertEqual(embedded[0].candidates, vectors)

    def test_sign_is_document_wide_not_independently_selected_per_pair(self):
        """Check that sign is document wide not independently selected per pair."""

        text = 'First. Second. Third. Fourth.'
        embedded = [
            scoring.Sentence((0., 1.), [(1., 0.), (-.1, math.sqrt(.99))], (1., 0.)),
            scoring.Sentence((0., 1.), [(0., 1.)], (-1., 0.)),
            scoring.Sentence((0., 1.), [(.1, math.sqrt(.99)), (-1., 0.)], (1., 0.)),
            scoring.Sentence((0., 1.), [(0., 1.)], (-1., 0.)),
        ]
        candidates = [['First positive.', 'First negative.'], ['Second.'],
                      ['Third positive.', 'Third negative.'], ['Fourth.']]
        _, selection = watermarking.choose_rewrites(text, self.spans(text), embedded, candidates,
                                         'contrastive', 2, 'en', one_sided=False)
        self.assertIn(selection.indexes, ([0, 0, 0, 0], [1, 0, 1, 0]))
        self.assertNotEqual(selection.indexes, [0, 0, 1, 0])
        self.assertAlmostEqual(abs(sum(selection.rewritten_scores)), 2.2)

    def test_embed_detect_agree_for_both_methods_and_single_or_many_input(self):
        """Check that embed detect agree for both methods and single or many input."""

        for scoring in ('ordinary', 'contrastive'):
            for many in (False, True):
                for one_sided in (False, True):
                    with self.subTest(scoring=scoring, many=many, one_sided=one_sided), TemporaryDirectory() as temporary:
                        root = Path(temporary)
                        source = root / ('input.jsonl' if many else 'input.txt')
                        output = root / ('output.jsonl' if many else 'output.txt')
                        text = 'First. Second.'
                        source.write_text(json.dumps({'id': 'doc', 'text': text}) + '\n' if many else text)
                        vectors = {
                            'First.': (0., 1.), 'Second.': (0., -1.),
                            'First plus.': (.2, math.sqrt(.96)), 'First minus.': (-.9, math.sqrt(.19)),
                            'Second plus.': (0., -1.), 'Second minus.': (.9, math.sqrt(.19)),
                        }
                        def embeddings(client, texts, *args, **kwargs):
                            """Provide embeddings for the test."""

                            return [vectors[item] for item in texts]
                        arguments = ['--scoring', scoring, '--seeding', 'positional', '-d', '2'] + (['--one-sided'] if one_sided else [])
                        embed_args = (['embed-many', str(source), str(output)] if many
                                      else ['embed', str(source), str(output)])
                        with patch.object(watermarking, 'api_client', side_effect=lambda *args: nullcontext(None)), \
                             patch.object(watermarking, 'generate_paraphrases', return_value=[
                                 ['First plus.', 'First minus.'], ['Second plus.', 'Second minus.']]) as generate, \
                             patch.object(watermarking, 'embed_vectors', side_effect=embeddings):
                            with patch.object(watermarking, 'random_key_vector', side_effect=[(1., 0.), (-1., 0.)]):
                                embedded = CliRunner().invoke(c.main, embed_args + arguments + ['-c', '2'])
                            self.assertEqual(embedded.exit_code, 0, embedded.output)
                            generate.assert_called_once()
                            rewritten = json.loads(output.read_text())['text'] if many else output.read_text()
                            self.assertEqual(rewritten, 'First plus. Second plus.' if one_sided else 'First minus. Second minus.')
                            if many:
                                reports = root / 'reports.jsonl'
                                detect_args = ['detect-many', str(output), str(reports)]
                            else:
                                detect_args = ['detect', str(output)]
                            with patch.object(watermarking, 'random_key_vector', side_effect=[(1., 0.), (-1., 0.)]):
                                detected = CliRunner().invoke(c.main, detect_args + arguments)
                            self.assertEqual(detected.exit_code, 0, detected.output)
                            alternative = 'One-sided' if one_sided else 'Two-sided'
                            self.assertIn(f'{alternative} p-value', detected.output)
                            z_line = next(line for line in detected.output.splitlines() if line.startswith('Z-score ='))
                            p_line = next(line for line in detected.output.splitlines() if line.startswith(f'{alternative} p-value'))
                            self.assertIn(z_line, embedded.output)
                            self.assertIn(p_line, embedded.output)
                            self.assertEqual(float(z_line.split(' = ')[1]) > 0, one_sided)
                            if many:
                                with reports.open() as stream:
                                    record = next(csv.DictReader(stream))
                                self.assertEqual(record['two_sided'], str(not one_sided))
                                self.assertEqual(record['id'], 'doc')
                                if one_sided:
                                    self.assertIn('Test alternative = one-sided', detected.output)

    def test_two_sided_power_accepts_negative_effect_and_uses_half_alpha(self):
        """Check that two sided power accepts negative effect and uses half alpha."""

        with patch.object(reporting, 'normal_sample_size_one_tail', return_value=10.) as estimate, \
             redirect_stdout(io.StringIO()) as output:
            reporting.report_detection_power([-.1, -.2, -.3], .5, 2, .01)
        self.assertIn('two-sided z-test', output.getvalue())
        self.assertEqual(estimate.call_count, 4)
        self.assertAlmostEqual(estimate.call_args.kwargs['diff'], .2)
        self.assertEqual(estimate.call_args.kwargs['alpha'], .005)

    def test_one_sided_override_is_inherited_by_all_commands(self):
        """Check that one sided override is inherited by all commands."""

        for command in ('embed', 'detect', 'embed-many', 'detect-many'):
            result = CliRunner().invoke(c.main, [command, '--help'])
            self.assertEqual(result.exit_code, 0)
            self.assertIn('--one-sided', result.output)
            self.assertNotIn('--two-sided', result.output)

    def test_resume_preserves_mode_and_rejects_mixing_test_alternatives(self):
        """Check that resume preserves mode and rejects mixing test alternatives."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / 'input.jsonl', root / 'output.jsonl'
            source.write_text(''.join(json.dumps({'id': key, 'text': key}) + '\n'
                                      for key in ('first', 'second')))
            args = ['detect-many', str(source), str(output)]
            def interrupted(input_file, scoring, seed, alpha, one_sided, **options):
                """Provide interrupted for the test."""

                if input_file.read_text() == 'second':
                    raise KeyboardInterrupt()
                return detection_statistics([-1.], .1, scoring, seed, alpha, one_sided=one_sided)
            with patch.object(watermarking, 'detect_text', side_effect=interrupted):
                result = CliRunner().invoke(c.main, args)
            self.assertNotEqual(result.exit_code, 0)
            saved = output.read_bytes()
            with patch.object(watermarking, 'detect_text') as callback:
                result = CliRunner().invoke(c.main, args + ['--one-sided'], input='n\n')
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Input or settings changed', result.output)
            callback.assert_not_called()
            self.assertEqual(output.read_bytes(), saved)
            def complete(scoring, seed, alpha, one_sided, **options):
                """Provide complete for the test."""

                return detection_statistics([-1.], .1, scoring, seed, alpha, one_sided=one_sided)
            with patch.object(watermarking, 'detect_text', side_effect=complete) as callback:
                result = CliRunner().invoke(c.main, args + ['-y'])
            self.assertEqual(result.exit_code, 0, result.output)
            callback.assert_called_once()
            with output.open() as stream:
                self.assertTrue(all(row['two_sided'] == 'True' for row in csv.DictReader(stream)))
            self.assertIn('Null hypotheses rejected = 2/2 (100.0%)', result.output)

