import unittest
from unittest.mock import patch

from posthoc_watermarking.alignment import detect_aligned


class AlignmentCalibrationTests(unittest.TestCase):
    def test_search_p_value_is_used_without_weighting(self):
        vectors = [(1., 0.), (0., 1.), (-1., 0.), (0., -1.)]
        with patch('posthoc_watermarking.alignment.calibrate_alignment', return_value=3):
            result = detect_aligned(vectors, 'ordinary', None, 2, 42, .01, False, 2, 999)
        self.assertAlmostEqual(result['p_value'], .004)
        self.assertTrue(result['rejected'])
        self.assertNotIn('alignment_fixed_p_value', result)
