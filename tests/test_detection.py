import json
import math
import unittest

from posthoc_watermarking.detection import detection_statistics, render_detection
from posthoc_watermarking.document_batches import load_checkpoint_statistics


class DetectionTests(unittest.TestCase):
    def test_legacy_checkpoint_statistics_use_scoring_field(self):
        saved = json.dumps({'method': 'contrastive', 'blind_detection': {'method': 'ordinary'}})
        self.assertEqual(load_checkpoint_statistics(saved),
                         {'scoring': 'contrastive', 'blind_detection': {'scoring': 'ordinary'}})

    def test_structured_statistics_render_in_existing_console_format(self):
        """Check that structured statistics render in existing console format."""

        result = detection_statistics([.1, .3], .5, 'ordinary', 42, .01, True)
        self.assertIs(result['two_sided'], True)
        self.assertEqual(result['score_unit'], 'sentence')
        self.assertEqual(result['count'], 2)
        self.assertAlmostEqual(result['mean_score'], .2)
        self.assertAlmostEqual(result['score_sd'], math.sqrt(.02))
        self.assertAlmostEqual(result['null_mean_sd'], .5 / math.sqrt(2))
        self.assertIs(result['rejected'], False)
        self.assertIs(result['unpaired_sentence_excluded'], True)
        expected = (
            'Scoring = ordinary, seed = 42\n'
            'Scored sentence count = 2\n'
            'Mean score = 0.200000\n'
            'Sample score SD = 0.141421\n'
            'Null mean score = 0\n'
            'Null SD of the mean = 0.353553\n'
            'Alpha = 0.01\n'
            'Z-score = +0.565685\n'
            'Two-sided p-value (normal approximation) = 0.571608\n'
            'Reject the null hypothesis = no\n'
            'The final unpaired sentence was excluded from detection.\n'
        )
        self.assertEqual(render_detection(result), expected)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_missing_tests_have_json_null_values(self):
        """Check that missing tests have json null values."""

        for scores in ([], [0., 0.]):
            result = detection_statistics(scores, 0., 'contrastive', 42, .01)
            self.assertIsNone(result['p_value'])
            self.assertIsNone(result['z_score'])
            self.assertIsNone(result['rejected'])
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(render_detection(detection_statistics([], 0., 'contrastive', 42, .01)),
                         'No complete sentence pairs to score.\n')
        result = detection_statistics([.2], .5, 'ordinary', 42, .01)
        self.assertIsNone(result['score_sd'])
        self.assertIn('Sample score SD = n/a', render_detection(result))
