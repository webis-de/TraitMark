import csv
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from posthoc_watermarking.cli import main


class DetectionSummaryTests(unittest.TestCase):
    def run_summary(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'detection.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            return CliRunner().invoke(main, ['summary', str(path)])

    def row(self, **changes):
        row = {'id': 'one', 'scoring': 'ordinary', 'alpha': '0.01', 'two_sided': 'True',
               'score_unit': 'sentence', 'count': '10', 'mean_score': '0.1', 'z_score': '-3',
               'p_value': '0.002', 'rejected': 'True'}
        row.update(changes)
        return row

    def test_summary_includes_unestimable_and_two_sided_statistics(self):
        result = self.run_summary([self.row(), self.row(id='two', count='0', mean_score='', z_score='',
                                                        p_value='', rejected='')])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('Documents without an estimable test = 1', result.output)
        self.assertIn('Null hypotheses rejected = 1/1 (100.0%)', result.output)
        self.assertIn('Absolute z-score', result.output)

    def test_one_sided_and_invalid_or_mixed_rows(self):
        result = self.run_summary([self.row(two_sided='False', rejected='False')])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('Test alternative = one-sided', result.output)
        self.assertNotIn('Absolute z-score', result.output)
        for row in (self.row(alpha='0.05'), self.row(rejected='maybe'), self.row(z_score='invalid')):
            result = self.run_summary([self.row(), row])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Invalid CSV row 3', result.output)


if __name__ == '__main__':
    unittest.main()
