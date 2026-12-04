import csv
import json
import math
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from click.testing import CliRunner

from posthoc_watermarking import watermarking
from posthoc_watermarking import cli, collection_batch
from posthoc_watermarking.embedding_transform import fit_transform
from posthoc_watermarking.seeding import FourierSeeding


class EmbeddingTransformTests(unittest.TestCase):
    def test_whitening_uses_regularized_covariance(self):
        transform = fit_transform([(1., 0.), (0., 1.), None], 'whiten', 'example')
        self.assertEqual(transform['mean'], [.5, .5])
        self.assertEqual(transform['sentences'], 2)
        regularized_covariance = np.array([[.25, -.225], [-.225, .25]])
        matrix = np.array(transform['matrix'])
        np.testing.assert_allclose(matrix @ regularized_covariance @ matrix, np.eye(2), atol=1e-14)

    def test_saved_centering_applies_to_candidates_and_detection(self):
        raw_vectors = {'First.': (1., 0.), 'Second.': (0., 1.),
                       'Third.': (0., -1.), 'Fourth.': (-1., 0.)}

        def vectors(_client, texts, *args, **kwargs):
            return [raw_vectors[text] for text in texts]

        runner = CliRunner()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = root / 'calibration.jsonl'
            calibration.write_text(
                json.dumps({'id': 'first', 'text': 'First.'}) + '\n'
                + json.dumps({'id': 'second', 'text': 'Second.'}) + '\n'
            )
            source = root / 'input.jsonl'
            source.write_text(json.dumps({'id': 'document', 'text': 'Third. Fourth.'}) + '\n')
            artifact = root / 'transform.json'
            options = ['-e', 'example', '-d', '2']
            with patch.object(watermarking, 'api_client', return_value=nullcontext(None)), \
                    patch.object(watermarking, 'embed_vectors', side_effect=vectors) as embed, \
                    patch.object(collection_batch, 'api_client', return_value=nullcontext(None)), \
                    patch.object(collection_batch, 'embed_vectors', side_effect=vectors):
                result = runner.invoke(cli.main, [
                    'fit-embedding-transform', str(calibration), '-o', str(artifact), '--mode', 'center',
                    '-j', '3', '--embedding-batch-size', '2', *options,
                ])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(json.loads(artifact.read_text())['mean'], [.5, .5])
                self.assertEqual(embed.call_args.kwargs['n_jobs'], 3)
                self.assertEqual(embed.call_args.kwargs['embedding_batch_size'], 2)
                options += ['--embedding-transform', str(artifact), '-j', '1']

                def paraphrases(_client, texts, *args, **kwargs):
                    return [['Fourth.'] if text == 'Third.' else ['Third.'] for text in texts]

                for batch in (False, True):
                    with self.subTest(batch=batch), \
                            patch.object(watermarking, 'generate_paraphrases', side_effect=paraphrases), \
                            patch.object(collection_batch, 'generate_paraphrases', side_effect=paraphrases):
                        output = root / f'watermarked-{batch}.jsonl'
                        scores = root / f'scores-{batch}.csv'
                        flags = [*options, '--batch'] if batch else options
                        result = runner.invoke(cli.main, ['embed-many', str(source), str(output), *flags])
                        self.assertEqual(result.exit_code, 0, result.output)
                        result = runner.invoke(cli.main, ['detect-many', str(output), str(scores), *flags])
                        self.assertEqual(result.exit_code, 0, result.output)
                        with scores.open() as stream:
                            detected = next(csv.DictReader(stream))
                        with output.with_suffix('.csv').open() as stream:
                            embedded = next(csv.DictReader(stream))

                        scale = math.sqrt(10)
                        centered = {'Third.': [-1. / scale, -3. / scale],
                                    'Fourth.': [-3. / scale, -1. / scale]}
                        rewritten = json.loads(output.read_text())['text'].split()
                        expected, _ = FourierSeeding(42, 2, .5).score(
                            [centered[sentence] for sentence in rewritten], 'contrastive')
                        self.assertAlmostEqual(float(detected['mean_score']), expected[0])
                        self.assertAlmostEqual(float(embedded['mean_score']), expected[0])
                        self.assertEqual(detected['embedding_transform'], 'center')
                        self.assertEqual(embedded['embedding_transform_sha256'], detected['embedding_transform_sha256'])
