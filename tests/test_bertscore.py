import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from click.testing import CliRunner

from posthoc_watermarking.cli import main


class Tensor:
    def __init__(self, values):
        """Provide   init   for the test."""

        self.values = values

    def tolist(self):
        """Provide tolist for the test."""

        return self.values


class Scorer:
    def score(self, candidates, references):
        """Provide score for the test."""

        values = {'rewritten two': .6, 'rewritten one': .7, 'Changed.': .4, 'Rewritten.': .8}
        scores = [values[candidate] for candidate in candidates]
        return Tensor(scores), Tensor(scores), Tensor(scores)


class BertScoreTests(unittest.TestCase):
    def test_many_matches_ids_and_writes_csv(self):
        """Check that many matches ids and writes csv."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference, candidate, output = (root / name for name in ('ref.jsonl', 'candidate.jsonl', 'scores.csv'))
            reference.write_text(''.join(json.dumps({'id': key, 'text': text}) + '\n' for key, text in
                                         [('two', 'original two'), ('one', 'original one')]))
            candidate.write_text(''.join(json.dumps({'id': key, 'text': text}) + '\n' for key, text in
                                         [('one', 'rewritten one'), ('two', 'rewritten two')]))
            with patch('posthoc_watermarking.bertscore.load_scorer', return_value=Scorer()):
                result = CliRunner().invoke(main, ['bertscore-many', str(reference), str(candidate), str(output)])
            self.assertEqual(result.exit_code, 0, result.output)
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['id'] for row in rows], ['two', 'one'])
            self.assertEqual([float(row['f1']) for row in rows], [.6, .7])
            self.assertNotIn(b'\r\n', output.read_bytes())

    def test_mismatched_ids_fail_before_loading_model(self):
        """Check that mismatched ids fail before loading model."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ref, candidate = root / 'a.jsonl', root / 'b.jsonl'
            ref.write_text('{"id": 1, "text": "a"}\n')
            candidate.write_text('{"id": "1", "text": "b"}\n')
            with patch('posthoc_watermarking.bertscore.load_scorer') as loader:
                result = CliRunner().invoke(main, ['bertscore-many', str(ref), str(candidate), str(root / 'out.csv')])
            self.assertIn('no matching document IDs', result.output)
            loader.assert_not_called()

    def test_partial_id_overlap_scores_only_matches(self):
        """Check that partial id overlap scores only matches."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ref, candidate, output = root / 'a.jsonl', root / 'b.jsonl', root / 'out.csv'
            ref.write_text('{"id":"one","text":"original one"}\n{"id":"missing","text":""}\n')
            candidate.write_text('{"id":"extra","text":""}\n{"id":"one","text":"rewritten one"}\n')
            with patch('posthoc_watermarking.bertscore.load_scorer', return_value=Scorer()):
                result = CliRunner().invoke(main, ['bertscore-many', str(ref), str(candidate), str(output)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('Matched 1 documents. Skipped 1 reference and 1 candidate', result.output)
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['id'] for row in rows], ['one'])

    def test_single_prints_scores(self):
        """Check that single prints scores."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ref, candidate = root / 'ref.txt', root / 'candidate.txt'
            ref.write_text('original')
            candidate.write_text('rewritten')
            with patch('posthoc_watermarking.bertscore.load_scorer'), \
                    patch('posthoc_watermarking.bertscore.compare', return_value=(.1, .2, .3)):
                result = CliRunner().invoke(main, ['bertscore', str(ref), str(candidate)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('F1: 0.300000', result.output)

    def test_dev_null_output(self):
        """Check that dev null output."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ref, candidate = root / 'reference', root / 'candidate'
            ref.write_text('{"id":"one","text":"original one"}\n')
            candidate.write_text('{"id":"one","text":"rewritten one"}\n')
            with patch('posthoc_watermarking.bertscore.load_scorer', return_value=Scorer()):
                result = CliRunner().invoke(main, ['bertscore-many', str(ref), str(candidate), '/dev/null'])
            self.assertEqual(result.exit_code, 0, result.output)

    def test_sentence_average_and_batch_size(self):
        """Check that sentence average and batch size."""

        from posthoc_watermarking.bertscore import compare, sentence_pairs
        pairs = sentence_pairs('First. Second.', 'Changed. Rewritten.')
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(compare(Scorer(), pairs, 1)[2], .6)

    def test_different_sentence_counts_fail(self):
        """Check that different sentence counts fail."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ref, candidate = root / 'ref.txt', root / 'candidate.txt'
            ref.write_text('First. Second.')
            candidate.write_text('Only one.')
            with patch('posthoc_watermarking.bertscore.load_scorer') as loader:
                result = CliRunner().invoke(main, ['bertscore', str(ref), str(candidate)])
            self.assertIn('Sentence counts differ', result.output)
            loader.assert_not_called()
