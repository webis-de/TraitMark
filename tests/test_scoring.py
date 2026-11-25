import io
import itertools
import math
import random
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import patch

import pysbd
from scipy.stats import norm, ttest_1samp
from statsmodels.stats.power import TTestPower

from pysbd.utils import TextSpan
from posthoc_watermarking import reporting
from posthoc_watermarking import rewrites
from posthoc_watermarking import scoring


def capture(function, *args):
    """Provide capture for the test."""

    stream = io.StringIO()
    with redirect_stdout(stream):
        function(*args)
    return stream.getvalue()


class ScoringTests(unittest.TestCase):
    def test_overlapping_scores_group_shared_key_vectors(self):
        """Check that overlapping scores group shared key vectors."""

        vectors = [(1., 0.), (0., 1.), (-1., 0.)]
        key_vectors = [(1., 0.), (0., 1.), (1., 0.)]
        scores, sd = scoring.grouped_scores(vectors, key_vectors, [0, 1, 2], 'contrastive', 2)
        self.assertEqual(scores, [2., 0.])
        self.assertAlmostEqual(sd, math.sqrt(2))
        scores, sd = scoring.grouped_scores([vectors[0], None, vectors[2]], key_vectors, [0, 1, 2],
                                            'contrastive', 2)
        self.assertEqual((scores, sd), ([], 0.))

    def test_vector_math_and_invalid_vectors(self):
        """Check that vector math and invalid vectors."""

        self.assertEqual(scoring.unit([3, 4]), (.6, .8))
        for vector in ([0, 0], [float('nan'), 1], [float('inf'), 0]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                scoring.unit(vector)
        self.assertEqual(scoring.difference([3, 2], [1, 4]), (2, -2))
        with self.assertRaises(ValueError):
            scoring.difference([1], [1, 2])
        key_vector = scoring.random_key_vector(random.Random(42), 128)
        self.assertAlmostEqual(math.hypot(*key_vector), 1)
        self.assertEqual(key_vector, scoring.random_key_vector(random.Random(42), 128))
        self.assertNotEqual(key_vector, scoring.random_key_vector(random.Random(43), 128))
        self.assertEqual(scoring.contrast_null_variance([3, 4], 10), 5)

    def test_ordinary_selection(self):
        """Check that ordinary selection."""

        sentence = scoring.Sentence((0, 1), [(1, 0), (-1, 0), (0, 1)], (1, 0))
        selection = scoring.select_ordinary([sentence], 2)
        self.assertEqual(selection.indexes, [0])
        self.assertEqual(selection.original_scores, [0])
        self.assertEqual(selection.rewritten_scores, [1])
        self.assertAlmostEqual(selection.null_sd, 1 / math.sqrt(2))

    def test_semfield_selection_preserves_polarity_and_first_tie(self):
        """Check greedy selection and the shared-key null SD."""

        key = (1., 0.)
        sentence = scoring.Sentence((0., 1.), [(-1., 0.), (1., 0.)], key)
        for one_sided, index, projection in ((True, 1, 1.), (False, 0, -1.)):
            with self.subTest(one_sided=one_sided):
                selection = scoring.select_semfield([sentence, sentence], key, one_sided)
                self.assertEqual(selection.indexes, [index, index])
                self.assertEqual(selection.rewritten_scores, [projection, projection])
                self.assertAlmostEqual(selection.rewrite_null_sd, math.sqrt(2))

        scores, null_sd = scoring.semfield_scores([(1., 0.), None, (-1., 0.)], key)
        self.assertEqual(scores, [1., -1.])
        self.assertEqual(null_sd, 0.)
        _, residual_sd = scoring.semfield_scores([(1., 0.), (1e-17, 1.), (-1., 0.), (0., -1.)], key)
        self.assertAlmostEqual(residual_sd / 5e-18, 1.)

    def test_contrast_selection_matches_exhaustive_search(self):
        """Check that contrast selection matches exhaustive search."""

        first = scoring.Sentence((0, 1), [(1, 0), (0, 1), (-1, 0)], (.6, .8))
        second = scoring.Sentence((1, 0), [(0, -1), (1, 0), (0, 1)], (-.8, .6))
        result = scoring.select_contrastive([first, second], 2)
        # Independent exhaustive oracle for the pair objective.
        def score(pair):
            """Provide score for the test."""

            a, b = pair
            return sum((x-y)*(r-s) for x,y,r,s in zip(
                first.candidates[a], second.candidates[b], first.key_vector, second.key_vector))
        expected = max(itertools.product(range(3), repeat=2), key=score)
        self.assertEqual(result.indexes, list(expected))
        self.assertAlmostEqual(result.rewritten_scores[0], score(expected))
        self.assertAlmostEqual(result.null_sd, math.sqrt(2))
        self.assertEqual(scoring.select_contrastive([], 2).null_sd, 0)

    def test_render_preserves_whitespace_and_boundary_fallback(self):
        """Check that render preserves whitespace and boundary fallback."""

        text = '  Original.\r\n\tAnother.  '
        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        rendered, bounds = rewrites.render_rewrites(text, spans, ['Changed.', 'Different.'])
        self.assertEqual(rendered, '  Changed.\r\n\tDifferent.  ')
        self.assertEqual([rendered[start:end] for start, end in bounds], ['Changed.', 'Different.'])
        text = 'Original.'
        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        for candidates, vectors, expected in (
            (['First. Second.', 'Valid.'], [(1, 0), (0, 1)], 'Valid.'),
            (['First. Second.'], [(1, 0)], 'Original.'),
        ):
            with self.subTest(candidates=candidates):
                embedded = [scoring.Sentence((0, 1), vectors, (1, 0))]
                rendered, selection = rewrites.choose_rewrites(text, spans, embedded, [candidates.copy()],
                                                               'ordinary', 2, 'en', one_sided=True)
                self.assertEqual(rendered, expected)
                self.assertEqual(selection.boundary_skipped, 1)
        with patch.object(rewrites, 'sentence_spans', return_value=[]):
            rendered, _ = rewrites.choose_rewrites(text, spans, [scoring.Sentence((1, 0), [(1, 0)], (1, 0))],
                                            [['Original.']], 'ordinary', 2, 'en')
        self.assertEqual(rendered, text)

    def test_neighboring_rewrite_can_change_an_untouched_boundary(self):
        """Check that neighboring rewrite can change an untouched boundary."""

        text = 'Original. Another here.'
        spans = rewrites.sentence_spans(pysbd.Segmenter(language='en', char_span=True), text)
        embedded = [scoring.Sentence((0, 1), [(1, 0), (.5, .5)], (1, 0)),
                    scoring.Sentence((0, 1), [(0, 1)], (1, 0))]
        real_spans = rewrites.sentence_spans

        def contextual_split(segmenter, rendered):
            """Provide contextual split for the test."""

            if rendered == 'Replacement. Another here.':
                return [TextSpan('Replacement. ', 0, 13), TextSpan('Another ', 13, 21),
                        TextSpan('here.', 21, 26)]
            return real_spans(segmenter, rendered)

        with patch.object(rewrites, 'sentence_spans', side_effect=contextual_split):
            rendered, result = rewrites.choose_rewrites(
                text, spans, embedded, [['Replacement.', 'Recovery.'], ['Another here.']],
                'ordinary', 2, 'en', one_sided=True,
            )
        self.assertEqual(rendered, 'Recovery. Another here.')
        self.assertEqual(result.rewritten_scores, [.5, 0])

    def test_detection_and_paired_tests_match_reference_statistics(self):
        """Check that detection and paired tests match reference statistics."""

        scores = [.1, .4, .7]
        output = capture(reporting.report_detection, scores, .5, 'ordinary', 42, .05)
        z = .4 / (.5 / math.sqrt(3))
        self.assertIn(f'Z-score = {z:+.6f}', output)
        self.assertIn(f'= {2 * norm.sf(z):.6g}', output)
        self.assertIn('Reject the null hypothesis = no', output)
        self.assertIn('= yes', capture(reporting.report_detection, [10, 11], .1, 'contrastive', 42, .05))
        self.assertIn('zero null variance', capture(reporting.report_detection, [0], 0, 'ordinary', 42, .05))
        reference = ttest_1samp(scores, 0)
        output = capture(reporting.report_paired_test, scores, .4, .05)
        self.assertIn(f'{reference.statistic:+.6f}', output)
        self.assertIn(f'{reference.pvalue:.6g}', output)
        self.assertIn('at least two', capture(reporting.report_paired_test, [.1], .1, .05))
        self.assertIn('zero variance', capture(reporting.report_paired_test, [1, 1], 1, .05))

    def test_power_search_is_minimal_and_handles_numerical_fallback(self):
        """Check that power search is minimal and handles numerical fallback."""

        analysis = TTestPower()
        result = reporting.required_observations(analysis, .5, .05, .8)
        self.assertGreaterEqual(analysis.power(.5, result, .05), .8)
        self.assertLess(analysis.power(.5, result-1, .05), .8)
        with patch.object(reporting.ncf, 'sf', return_value=.9) as fallback:
            self.assertEqual(reporting.required_observations(NS(power=lambda *args: float('nan')), .5, .05, .8), 2)
            self.assertTrue(fallback.called)
        self.assertIsNone(reporting.required_observations(NS(power=lambda *args: 0), .5, .05, .8))

    def test_power_reporting_edge_cases_and_valid_estimates(self):
        """Check that power reporting edge cases and valid estimates."""

        for deltas, mean, message in (([1], 1, 'fewer than two'), ([1, 1], 1, 'zero variance'),
                                     ([-1, 1], 0, 'zero mean difference')):
            self.assertIn(message, capture(reporting.report_paired_power, deltas, mean, 1, .05))
        output = capture(reporting.report_paired_power, [.1, .3, .5], .3, 2, .05)
        self.assertIn('Required pairs', output)
        for scores, null_sd in (([1], 1), ([1, 2], 0), ([-1, -2], 1), ([1, 1], 1)):
            self.assertIn('Required sentence counts need', capture(reporting.report_detection_power, scores, null_sd, 1, .05, True))
        with patch.object(reporting, 'normal_sample_size_one_tail', side_effect=[1.2, float('inf'), .1, 4.]):
            output = capture(reporting.report_detection_power, [.1, .3, .5], .2, 1, .05)
        self.assertIn('n/a', output)
        self.assertIn('99%', output)
        self.assertIn('n/a', capture(reporting.report_power_table, lambda target: None, 2))
        self.assertIn('n/a', capture(reporting.report_row, 'row', [0], [1], 0, 1))
        selection = scoring.Selection('row', [0, 0, 0], [.1, .2, .3], [.2, .4, .8], .5, .5)
        output = capture(reporting.report_embedding, selection, False, 'ordinary', 42, .05)
        self.assertLess(output.index('Paired comparison'), output.index('Blind detection ('))
        self.assertLess(output.index('Paired improvement power'), output.index('Blind detection ('))
        empty = scoring.Selection('empty', [], [], [], 0, 0)
        self.assertIn('copied unchanged', capture(reporting.report_embedding, empty, True, 'contrastive', 42, .05))
